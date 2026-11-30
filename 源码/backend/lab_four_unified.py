"""CPU deployment of the frozen unified-256 experiment; audited artifacts remain unchanged."""
from dataclasses import replace
from pathlib import Path
from functools import lru_cache
from io import BytesIO
import base64,hashlib,json,threading,time
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from experiments.lab04.data import sample_episode,digest_file
from experiments.lab04.inference import load_demo_pool
from experiments.lab04.models import maml_adapt
from experiments.lab04.train_medium_gpu import medium_model
from experiments.lab04.unified256_audit import audit
from experiments.lab04 import unified256_methods as m
from experiments.lab04.unified256_train import INNER_STEPS,INNER_LR
from .service import WebError
from .lab_four import CLASS_NAMES

LABELS={'baseline':'Baseline（普通监督ResNet12）','maml':'MAML（支持集适应）','full':'均值方差校准＋原型更新','no_alignment':'去分布对齐','no_mean':'去均值校准','no_variance':'去方差校准','no_update':'去原型更新','no_balance':'去均衡约束','full_flip':'完整＋双视图','full_local':'完整＋局部匹配','full_flip_local':'完整＋双视图＋局部匹配','maml_no_adapt':'MAML不适应支持集'}
MAIN=['baseline','maml','full'];ABLATIONS=['full','no_alignment','no_mean','no_variance','no_update','no_balance'];EXTENSIONS=['full','full_flip','full_local','full_flip_local']

def details(s,y,q,prior,rule,method,bonus,*,trace=None):
    hot=F.one_hot(y,5).to(q.dtype);counts=hot.sum(1).unsqueeze(-1)
    raw=hot.transpose(1,2)@s/counts
    if method.encoder=='ce' and not any((method.mean,method.variance,method.update,method.balance)):
        logits=q@F.normalize(raw,dim=-1).transpose(1,2)
        return logits.softmax(-1),raw,F.normalize(raw,dim=-1)
    means,vars=prior['means'],prior['variances']
    near=(raw.unsqueeze(2)-means).square().sum(-1).topk(m.NEIGHBORS,largest=False).indices
    selected=means[near];mu=selected.mean(2)
    vprior=(vars[near]+(selected-mu.unsqueeze(2)).square()).mean(2)
    var=vars.mean().clamp_min(1e-6)
    if method.variance:
        assigned=raw.gather(1,y.unsqueeze(-1).expand_as(s))
        ss=hot.transpose(1,2)@((s-assigned).square())
        shrunk=(ss+m.PRIOR_DOF*vprior)/(counts-1+m.PRIOR_DOF)
        floor=(.1*vars.mean(0)).clamp_min(1e-6)
        var=(1-rule['variance_blend'])*var+rule['variance_blend']*torch.maximum(shrunk,floor)
    initial=F.normalize(raw.lerp(mu,rule['mean_weight']) if method.mean else raw,dim=-1);proto=initial
    for step in range((m.UPDATES if method.update else 0)+1):
        d=(q.unsqueeze(2)-proto.unsqueeze(1)).square()
        logits=-(d/(var.unsqueeze(1) if var.ndim else var)).mean(-1)
        if bonus is not None:logits=logits+bonus
        weights=m.probabilities(logits/rule['temperature'],method.balance)
        if method.update and step<m.UPDATES:proto=F.normalize(counts*initial+m.QUERY_WEIGHT*(weights.transpose(1,2)@q),dim=-1)
    # Observers read the exact tensors AFTER the final decision. No labels from q,
    # alternate forward pass, or prototype reconstructed from predicted labels.
    if trace is not None:
        if s.shape[0] != 1 or method != m.METHODS['full'] and method != replace(m.METHODS['full'], balance=False):
            raise ValueError('Trace is specific to a single full-calibration episode')
        gap = (s.mean(1)-q.mean(1)).norm(dim=-1).item()
        var_gap = ((s.var(1,unbiased=False)-q.var(1,unbiased=False)).square().mean().sqrt().item()
                   if q.shape[1] > 1 else None)
        trace.update(dimensions=s.shape[-1], support_count=s.shape[1], query_count=q.shape[1],
                     mean_gap_l2=gap, variance_gap_rms=var_gap, update_steps=m.UPDATES,
                     balanced=method.balance, classes=[{
                         'class_index': i, 'shots': int(counts[0,i,0].item()),
                         'mean_shift_l2': float((F.normalize(raw,dim=-1)-initial)[0,i].norm()),
                         'variance_scale_ratio': float(var[0,i].mean()/vars.mean().clamp_min(1e-6)),
                         'update_shift_l2': float((proto-initial)[0,i].norm()),
                     } for i in range(5)])
    return weights,raw,proto

class UnifiedLabFourService:
    def __init__(self,artifacts):
        self.artifacts=Path(artifacts);self.bundle=self.artifacts.parent/'lab04_unified256'
        self._fingerprint=None;self._snapshot=None;self._models={};self._lock=threading.Lock();self._thumb={}
    def snapshot(self):
        sources=Path(m.__file__).parent
        plan=json.loads((self.bundle/'evaluation_plan.json').read_bytes())
        paths=list(self.bundle.iterdir())+[self.artifacts/n for n in plan['episode_sha256']]+[self.artifacts/'dataset_manifest.json',self.artifacts/'demo_pool.npz']+[sources/n for n in plan['source_sha256']]
        key=tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths if p.is_file())
        if key!=self._fingerprint:
            verification=audit(self.bundle,self.artifacts)
            result=json.loads((self.bundle/'results.json').read_bytes());training=json.loads((self.bundle/'training_plan.json').read_bytes());lock=json.loads((self.bundle/'validation_lock.json').read_bytes())
            reference=json.loads((self.artifacts/'results.json').read_bytes())['demo_pool']['sha256']
            if digest_file(self.artifacts/'demo_pool.npz')!=reference:raise ValueError('Demo pool fingerprint mismatch')
            revision=hashlib.sha256((digest_file(self.bundle/'results.json')+digest_file(self.bundle/'validation_lock.json')).encode()).hexdigest()
            self._snapshot={'available':True,'revision':revision,'labels':LABELS,'main':MAIN,'ablations':ABLATIONS,'extensions':EXTENSIONS,'results':result['methods'],'paired':result['paired'],'rule':lock['rule'],'training':training,'audit':verification,'model':{'channels':[32,64,128,256],'embedding':256,'parameters':2018048,'maml_parameters':2002885},'protocol':{'ways':5,'shots':[1,5],'tasks_per_shot':600,'queries_per_class':15,'classes':[64,16,20]},'historical':{'label':'历史局部匹配方案','accuracy_5shot':.8264222222222223,'scope':'不同训练历程与决策流程，不属于本轮对照'},'limitations':['完整校准利用无标签查询与均衡先验；Baseline和MAML为归纳预测。','各方案只完成一条训练轨迹，区间仅反映任务抽样。','MAML在CE骨干上额外元训练384任务，训练预算与监督分支不同。','公开测试任务曾多轮使用，不能视为完全独立盲测。']}
            self._fingerprint=key;self._models.clear();self._lockdata=lock
        return self._snapshot
    def model(self,name):
        if name not in self._models:
            model=medium_model()
            if name=='maml':model.classifier=nn.Linear(256,5)
            model.load_state_dict(torch.load(self.bundle/(name+'.pt'),map_location='cpu',weights_only=True))
            self._models[name]=model.eval().to(memory_format=torch.channels_last)
        return self._models[name]
    def predict(self,images,labels,method,*,balanced=True):
        self.snapshot();n=len(labels);model_name='maml' if method in m.MAML_NAMES else m.METHODS[method].encoder
        model=self.model(model_name);y=torch.as_tensor(labels,dtype=torch.long)
        trace = {} if method == 'full' else None
        t=time.perf_counter()
        if method in m.MAML_NAMES:
            x=m.normalized_pixels(images,'cpu');s=x[:n];q=x[n:]
            with torch.enable_grad():fast=maml_adapt(model,s,y,steps=INNER_STEPS,learning_rate=INNER_LR,second_order=False) if method=='maml' else None
            with torch.no_grad():
                logits=(torch.func.functional_call(model,fast,(q,)) if fast is not None else model(q))
                probs=logits.softmax(-1);pred=probs.argmax(-1)
            extra={'adaptation_steps':INNER_STEPS if fast is not None else 0,'first_conv_delta_l2':float((fast['encoder.0.convolutions.0.weight']-model.encoder[0].convolutions[0].weight).norm().detach()) if fast is not None else 0}
        else:
            spec=m.METHODS[method]
            if not balanced and spec.balance: spec=replace(spec,balance=False)
            view='flip' if spec.flip else 'single'
            with torch.inference_mode():
                desc=m.descriptors(model,images,'cpu',flip=spec.flip,local=spec.local)
                with np.load(self.bundle/'priors.npz',allow_pickle=False) as z:prior={k:torch.from_numpy(z[f'{spec.encoder}_{view}_{k}'].copy()) for k in ['center','means','variances']}
                raw=m.transform(desc[view],prior);s,q=raw[:n][None],raw[n:][None];y=y[None]
                bonus=None
                if spec.local:
                    patches=desc['flip_patch' if spec.flip else 'patch'];bonus=m.local_bonus(patches[:n][None],y,patches[n:][None])
                expected=m.calibrated(s,y,q,prior,self._lockdata['rule'],spec,bonus)[0]
                probs,pa,pb=details(s,y,q,prior,self._lockdata['rule'],spec,bonus,trace=trace)
                probs,pa,pb=probs[0],pa[0],pb[0];pred=probs.argmax(-1)
                if not torch.equal(pred,expected):raise ValueError('UI scores disagree with frozen predictor')
            extra={'prototype_steps':m.UPDATES if spec.update else 0,'balanced':spec.balance,'mean':spec.mean,'variance':spec.variance,'flip':spec.flip,'local':spec.local}
        elapsed=(time.perf_counter()-t)*1000
        return {**({'calibration_trace':trace} if trace is not None else {}),'predictions':pred.tolist(),'scores':probs.tolist(),'latency_ms':elapsed,'config':extra,'checkpoint_sha256':self._lockdata['files'][model_name+'.pt']}
    def thumbnail(self,index,pool):
        if index not in self._thumb:
            buf=BytesIO();Image.fromarray(pool['images'][index]).save(buf,format='JPEG',quality=85)
            self._thumb[index]='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
        return self._thumb[index]
    def run(self,payload):
        if not self._lock.acquire(blocking=False):raise WebError('busy','已有分类任务运行，请稍后重试',429)
        try:
            snap=self.snapshot();revision=snap['revision'];shots=payload['shots'];seed=payload['seed'];method=payload['method']
            if shots not in (1,5) or method not in LABELS:raise ValueError('Unsupported task')
            pool=load_demo_pool(self.artifacts);task=sample_episode(pool['labels'],np.random.default_rng(seed),shots=shots)
            si,qi=task['support_indices'],task['query_indices'];indices=np.concatenate((si,qi))
            raw=self.predict(pool['images'][indices],task['support_labels'],method)
            truth=task['query_labels'];pred=np.array(raw['predictions']);classes=[{'id':str(pool['class_wnids'][c]),'name':CLASS_NAMES.get(str(pool['class_names'][c]),str(pool['class_names'][c]))} for c in task['classes']]
            if self.snapshot()['revision']!=revision:raise ValueError('Artifacts changed during inference')
            return {**raw,'method':method,'label':LABELS[method],'shots':shots,'seed':seed,'compute':'live','revision':revision,'correct':int((truth==pred).sum()),'total':len(qi),'accuracy':float((truth==pred).mean()),'formal':snap['results'][method][str(shots)],'classes':classes,'support':[{'id':str(pool['ids'][i]),'class_id':classes[int(y)]['id'],'image':self.thumbnail(int(i),pool)} for i,y in zip(si,task['support_labels'])],'queries':[{'id':str(pool['ids'][i]),'target_id':classes[int(t)]['id'],'predicted_id':classes[int(p)]['id'],'correct':bool(t==p),'image':self.thumbnail(int(i),pool)} for i,t,p in zip(qi,truth,pred)]}
        finally:self._lock.release()
