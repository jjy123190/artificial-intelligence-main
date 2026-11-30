"""Inference-only deployment. The research archives are not inputs to these endpoints."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import base64
import hashlib
import io
import json
import threading

import numpy as np
import torch
from PIL import Image
from experiments.lab04 import unified256_methods as methods
from experiments.lab04.data import sample_episode, digest_file
from experiments.lab04.inference import load_demo_pool, _INFERENCE_LOCK
from experiments.lab04.multiscale_study import ViewFeatures
from .lab_four import CLASS_NAMES
from .lab_four_product import ANALYSIS_PAIRS, DEFAULT_COMPARISON, METHODS, MODEL_NAME, REFERENCE_OPTIONS, validate_product_result
from .lab_four_unified import UnifiedLabFourService
from .service import WebError

SOURCES = Path(methods.__file__).parent
CONFIG_IDS = tuple(k for k in methods.METHODS if k != 'baseline')

class MetricRuntime(UnifiedLabFourService):
    """Reuse only the frozen model loader and label-free predictor, not the historical evaluator."""
    def __init__(self, core, files, rule):
        super().__init__(core)
        self._lockdata = {'files': files, 'rule': rule}

    def snapshot(self):
        # The enclosing deployment validates assets before AND after every request.
        return self._lockdata


def catalog(assets, revision):
    files=assets['assets']
    regional={'name':MODEL_NAME,'architecture':'ResNet12','channels':[32,64,128,256], 'embedding_dimensions':256,
              'parameters':2494208,'backbone_parameters':2018048,'spatial_parameters':476160,
              'checkpoint_sha256':files['lab04_gpu_regional/medium.pt'],'external_pretraining':False}
    models=[{**regional,'id':'regional','group':'主模型','description':'结合多视图特征、局部匹配与原型更新，对整组查询图像联合分类。',
             'training_note':'监督与空间特征训练；多视图编码和局部匹配。','runtime_note':'多视图图像分类在CPU上可能需要约一分钟。',
             'transductive':True,'balanced_queries':True,'decision_rule':'balanced_capacity'}]
    for id,name,group,description in REFERENCE_OPTIONS:
        spec=methods.METHODS.get(id);encoder=spec.encoder if spec else 'maml';count=2002885 if not spec else 2018048
        note=('20轮交叉熵监督训练' if encoder=='ce' else '20轮交叉熵与分布对齐训练')+('；原图与水平翻转双视图。' if spec and spec.flip else '；单视图编码。')
        if spec is None:note='监督初始化后进行384个元训练任务；'+('测试时只用支持标签适应。' if id=='maml' else '测试时不作任务适应。')
        models.append({**regional,'id':id,'name':name,'group':group,'description':description,'training_note':note,
                       'parameters':count,'backbone_parameters':count,'spatial_parameters':0,'checkpoint_sha256':files[f'lab04_unified256/{encoder}.pt'],
                       'runtime_note':'本地CPU编码与分类。','transductive':bool(spec and (spec.update or spec.balance)),
                       'balanced_queries':bool(spec and spec.balance),'decision_rule':'score_argmax'})
    configs=[]
    for id in CONFIG_IDS:
        spec=methods.METHODS[id];configs.append({'method':id,'alignment':spec.encoder=='da', **{k:getattr(spec,k) for k in ('mean','variance','update','balance','flip','local')}})
    return {'available':True,'revision':revision,'model':regional,'models':models,'default_method':'regional','default_comparison':list(DEFAULT_COMPARISON),
            'protocol':{'dataset':'mini-ImageNet','train_classes':64,'validation_classes':16,'test_classes':20,'image_size':84,'ways':5,'queries_per_class':15,'device':'CPU'},
            'analysis':{'configurations':configs,'contrasts':[{'id':a+'_vs_'+b,'method':a,'reference_id':b,'group':g,'label':l} for a,b,g,l in ANALYSIS_PAIRS]}}


def trace_ok(trace, shots, total, balanced):
    def valid(x, maximum=None):
        return type(x) in (float,int) and np.isfinite(x) and x>=0 and (maximum is None or x<=maximum)
    return (isinstance(trace,dict) and trace.get('dimensions')==256 and trace.get('support_count')==5*shots and trace.get('query_count')==total
            and trace.get('balanced') is balanced and trace.get('update_steps')==8 and valid(trace.get('mean_gap_l2'),2.00001)
            and (trace.get('variance_gap_rms') is None if total==1 else valid(trace.get('variance_gap_rms')))
            and isinstance(trace.get('classes'),list) and len(trace['classes'])==5 and all(isinstance(c,dict) and c.get('class_index')==i and c.get('shots')==shots
                and valid(c.get('mean_shift_l2'),2.00001) and valid(c.get('update_shift_l2'),2.00001) and valid(c.get('variance_scale_ratio')) and c['variance_scale_ratio']>0 for i,c in enumerate(trace['classes'])))

class LiveLabFourService:
    def __init__(self,core):
        self.artifacts=Path(core).resolve();self._slot=threading.Lock();self._guard=threading.RLock();self._signature=None
        self._manifest_path=SOURCES/'live_assets.json';self._refs=None;self._regional=None;self._thumbs={}

    def snapshot(self):
        try:
            with self._guard:
                raw=self._manifest_path.read_bytes();m=json.loads(raw)
                paths=[(self.artifacts.parent/name,h) for name,h in m['assets'].items()]+[(SOURCES/name,h) for name,h in m['sources'].items()]
                sig=(raw,tuple((p.stat().st_size,p.stat().st_mtime_ns) for p,_ in paths))
                if sig!=self._signature:
                    for p,expected in paths:
                        if digest_file(p)!=expected:raise ValueError('Deployment fingerprint differs: '+p.name)
                    parts=[raw]+[Path(__file__).with_name(name+'.py').read_bytes() for name in ('lab_four_live','lab_four_unified','lab_four_upload','lab_four_product')]+[(SOURCES/'regional_web.py').read_bytes()]
                    revision=hashlib.sha256(b''.join(hashlib.sha256(x).digest() for x in parts)).hexdigest()
                    self._catalog=catalog(m,revision);self._manifest=m;self._regional=None;self._thumbs={};self._refs=MetricRuntime(self.artifacts,{Path(k).name:v for k,v in m['assets'].items() if k.startswith('lab04_unified256/')},m['rule']);self._signature=sig
                return self._catalog  # read-only within this service; FastAPI serializes it for each caller
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise WebError('model_unavailable','本地模型或样例校验失败，请检查推理文件后重新连接。',503) from exc

    def references(self):return self._refs

    def regional_for_inference(self):
        if self._regional is None:
            c=self._manifest['regional'];self._regional=SimpleNamespace(extractor=ViewFeatures(self.artifacts.parent/'lab04_gpu_regional',torch.device('cpu')),views=c['views'],rules=c['selected'],kernel=c['kernel'])
        return self._regional,self._catalog['model']['checkpoint_sha256']

    def thumbnail(self,i,pool):
        if i not in self._thumbs:
            f=io.BytesIO();Image.fromarray(pool['images'][i]).save(f,format='JPEG',quality=88)
            self._thumbs[i]='data:image/jpeg;base64,'+base64.b64encode(f.getvalue()).decode()
        return self._thumbs[i]

    def episode(self,shots,seed):
        pool=load_demo_pool(self.artifacts);task=sample_episode(pool['labels'],np.random.default_rng(seed),shots=shots,queries=15)
        classes=[{'id':str(pool['class_wnids'][i]),'name':CLASS_NAMES.get(str(pool['class_names'][i]),str(pool['class_names'][i]))} for i in task['classes']]
        return pool,task,classes

    def preview(self,shots,seed):
        snap=self.snapshot();pool,t,classes=self.episode(shots,seed)
        ids=t['support_indices'];labels=t['support_labels'];samples=[]
        for j,c in enumerate(classes):
            i=int(ids[np.flatnonzero(labels==j)[0]])
            samples.append({**c,'sample_id':str(pool['ids'][i]),'image':self.thumbnail(i,pool)})
        return {'revision':snap['revision'],'shots':shots,'seed':seed,'classes':samples,'support_count':len(ids),'query_count':len(t['query_indices'])}

    def run(self,payload):
        method,shots,seed=payload['method'],payload['shots'],payload['seed']
        if method not in METHODS or type(shots) is not int or shots not in (1,5) or type(seed) is not int or not 0<=seed<=2**31-1:raise WebError('invalid_task','任务设置无效。',422)
        if not self._slot.acquire(blocking=False):raise WebError('busy','分类正在运行，请稍后重试。',429)
        try:
            from .lab_four_upload import regional_predict
            snap=self.snapshot();selected=next(m for m in snap['models'] if m['id']==method)
            pool,t,classes=self.episode(shots,seed);si,qi=t['support_indices'],t['query_indices'];labels=t['support_labels']
            images=pool['images'][np.concatenate((si,qi))]
            with _INFERENCE_LOCK:
                torch.set_num_threads(2)
                raw=regional_predict(self,images,labels,shots,True) if method=='regional' else self.references().predict(images,labels,method)
            if raw['checkpoint_sha256']!=selected['checkpoint_sha256'] or self.snapshot()['revision']!=snap['revision']:raise ValueError('Model changed')
            support=[{'id':str(pool['ids'][i]),'class_id':classes[int(y)]['id'],'image':self.thumbnail(int(i),pool)} for i,y in zip(si,labels,strict=True)]
            queries=[]
            # The predictor above takes support labels, never the following query labels.
            for i,y,p,ps in zip(qi,t['query_labels'],raw['predictions'],raw['scores'],strict=True):
                if type(p) is not int or not 0<=p<5 or len(ps)!=5 or any(not np.isfinite(x) or not 0<=x<=1 for x in ps) or abs(sum(ps)-1)>1.e-5:raise ValueError('Invalid model scores')
                queries.append({'id':str(pool['ids'][i]),'target_id':classes[int(y)]['id'],'predicted_id':classes[p]['id'],'correct':bool(p==y),'probabilities':ps,'confidence':ps[p],'image':self.thumbnail(int(i),pool)})
            correct=sum(q['correct'] for q in queries);trace={}
            if method=='full':
                if not trace_ok(raw.get('calibration_trace'),shots,len(qi),True):raise ValueError('Invalid calibration trace')
                trace={'calibration_trace':raw['calibration_trace']}
            return validate_product_result({**trace,'method':method,'model':selected['name'],'compute':'live','revision':snap['revision'],'shots':shots,'seed':seed,'ways':5,'total':len(qi),'correct':correct,'accuracy':correct/len(qi),'classes':classes,'support':support,'queries':queries,**{k:raw[k] for k in ('checkpoint_sha256','latency_ms')},**{k:selected[k] for k in ('decision_rule','transductive','balanced_queries')}},selected)
        except (ValueError,KeyError,IndexError,RuntimeError,OSError) as exc:raise WebError('classification_failed','分类结果无法核对，请检查本地模型后重试。',503) from exc
        finally:self._slot.release()