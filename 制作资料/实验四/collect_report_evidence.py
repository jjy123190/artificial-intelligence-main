"""Read-only evidence collection for the course report. No training or artifact writes."""
from pathlib import Path
import json, hashlib, platform, sys, time, statistics
import numpy as np
import torch
sys.path.insert(0,str((Path(__file__).resolve().parents[2]/'源码')))
from experiments.lab04.artifact_audit import audit_publication
from experiments.lab04.regional_web_audit import audit_regional, website_revision, ordered_tasks, checked_predictions, check_stats, check_pair
from backend.lab_four import LabFourService
ROOT=Path(__file__).resolve().parents[2]/'源码'
OUT=ROOT/'.local'/'report-regional-20261127'
OUT.mkdir(parents=True,exist_ok=True)
CORE=ROOT/'outputs'/'lab04'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
core=audit_publication(CORE); reg=audit_regional(CORE)
snapshot=LabFourService(CORE).snapshot()
tasks_all=read(CORE/'continued_episodes.json')['episodes']
tasks={str(s):ordered_tasks(tasks_all,s,'test') for s in (1,5)}
truth={s:np.array([x['query_labels'] for x in rows]) for s,rows in tasks.items()}
tracks={}
for name in ('regional','image_augmentation','rotation_views'):
    directory=ROOT/'outputs'/('lab04_gpu_'+name)
    result=read(directory/'results.json')
    raw=read(directory/'test_predictions.json')
    for name_,digest in result['files'].items():
        if sha(directory/name_)!=digest:raise ValueError('Track file identity mismatch '+name+'/'+name_)
    values={s:checked_predictions(raw[s],tasks[s]) for s in ('1','5')}
    for s in ('1','5'):check_stats(result['test'][s],values[s])
    tracks[name]={'result':result,'predictions':raw,'scores':values}
for s in ('1','5'):
    check_pair(tracks['regional']['result']['test'][s]['paired_vs_augmented'],tracks['regional']['scores'][s],tracks['image_augmentation']['scores'][s])
    check_pair(tracks['regional']['result']['test'][s]['paired_vs_rotation_views'],tracks['regional']['scores'][s],tracks['rotation_views']['scores'][s])
# Diagnostics are post-test summaries of frozen decisions, not selection criteria.
classes=sorted({q.split('/')[1] for t in tasks_all for q in t['query_ids']})
matrices={s:np.zeros((20,20),dtype=int) for s in ('1','5')}
index={c:i for i,c in enumerate(classes)}
for s in ('1','5'):
    for task,pred in zip(tasks[s],tracks['regional']['predictions'][s],strict=True):
        local=list(dict.fromkeys(x.split('/')[1] for x in task['support_ids']))
        for q,y in zip(task['query_ids'],pred,strict=True):matrices[s][index[q.split('/')[1]],index[local[y]]]+=1
with np.load(CORE/'demo_pool.npz',allow_pickle=False) as pool:
    names=dict(zip(pool['class_wnids'].astype(str).tolist(),pool['class_names'].astype(str).tolist()))
diag={}
for s in ('1','5'):
    a=np.array(tracks['regional']['scores'][s]);cm=matrices[s]
    off=cm.copy();np.fill_diagonal(off,0)
    pairs=[]
    for flat in np.argsort(off.ravel())[::-1][:5]:
        i,j=np.unravel_index(flat,off.shape);pairs.append({'true':classes[i],'predicted':classes[j],'count':int(off[i,j])})
    diag[s]={'quantiles':dict(zip(('p05','p25','p50','p75','p95'),np.quantile(a,[.05,.25,.5,.75,.95]).tolist())),
        'min':float(a.min()),'max':float(a.max()),'under_80':int((a<.8).sum()),'perfect':int((a==1).sum()),
        'confusion':cm.tolist(),'top_confusions':pairs,'classes':[{'wnid':c,'name':names.get(c,c),'recall':float(cm[i,i]/cm[i].sum()),'query_occurrences':int(cm[i].sum())} for i,c in enumerate(classes)]}
# Confirmation is descriptive and uses the same validation categories. Verify its identity.
rd=ROOT/'outputs'/'lab04_gpu_regional'
confirmation=read(rd/'confirmation.json')
for name,digest in confirmation['files'].items():
    if sha(rd/name)!=digest:raise ValueError('Confirmation checksum mismatch '+name)
if sha(rd/'confirmation_plan.json')!=confirmation['plan_sha256']:raise ValueError('Confirmation plan mismatch')
if sha(rd/'validation_lock.json')!=confirmation['validation_lock_sha256']:raise ValueError('Confirmation lock mismatch')
with np.load(rd/'confirmation_predictions.npz',allow_pickle=False) as z:
    for s in ('1','5'):
        winner=z['winner_'+s];control=z['augmented_'+s];truth_=z['query_labels_'+s]
        if winner.shape!=(600,75) or control.shape!=winner.shape or truth_.shape!=winner.shape:raise ValueError('Confirmation shape')
        for a,b in zip(z['support_indices_'+s],z['query_indices_'+s],strict=True):
            if set(a)&set(b):raise ValueError('Confirmation support/query overlap')
        values=(winner==truth_).mean(1).tolist();ref=(control==truth_).mean(1).tolist()
        check_stats(confirmation['scores'][s]['winner'],values)
        check_pair(confirmation['scores'][s]['winner']['paired_vs_augmented'],values,ref)
        if int((control==truth_).sum())!=confirmation['scores'][s]['augmented_correct']:raise ValueError('Confirmation control count')

# Export report inputs, without rewriting any formal record.
paths=[CORE/'results.json',CORE/'episodes.json',CORE/'continued_episodes.json',CORE/'calibration_config.json',CORE/'edge_benchmark.json',
       CORE/'maml_training.json',rd/'results.json',rd/'plan.json',rd/'validation_lock.json',rd/'confirmation.json',rd/'confirmation_plan.json',
       rd/'test_predictions.json',rd/'medium.pt',rd/'spatial_metric.pt',rd/'base_transform.npz']
paths += [CORE/n for n in ('dataset_manifest.json','protocol.json','training.json','training_plan.json','maml_training.json','demo_pool.npz')]
for track in ('regional','image_augmentation','rotation_views','medium','rotation'):
    directory=ROOT/'outputs'/('lab04_gpu_'+track)
    paths += [directory/n for n in ('results.json','plan.json','validation_lock.json','training.json','continuation_training.json','test_predictions.json') if (directory/n).is_file()]
paths += [rd/'confirmation_predictions.npz']
paths=list(dict.fromkeys(paths))
for n in ('models.py','calibration.py','experiment.py','improve.py','train_medium_gpu.py','train_rotation_views.py','train_image_augmentation.py','regional_kernel.py','prototype_restarts.py','gpu_metric.py','regional_web.py','regional_web_audit.py','train_resnet_rotation.py','train_gpu_backbone.py','evaluate_gpu_tracks.py','multiscale_study.py','rotation_study.py','supervised_whitening.py','module_contrasts.py'):
    paths.append(ROOT/'experiments'/'lab04'/n)
metadata={'date':'2026-11-27','core_revision':core['artifact_revision'],'regional_revision':reg['artifact_revision'],'web_revision':snapshot['provenance']['artifact_revision'],
          'snapshot':snapshot,'regional_audit':reg,'formal_results':read(CORE/'results.json'),
          'regional_results':tracks['regional']['result'],'rotation_results':tracks['rotation_views']['result'],
          'augmentation_results':tracks['image_augmentation']['result'],'regional_lock':read(rd/'validation_lock.json'),
          'regional_plan':read(rd/'plan.json'),'confirmation':confirmation,'diagnostics':diag,
          'inputs':{p.relative_to(ROOT).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in paths},
          'platform':{'os':platform.platform(),'python':platform.python_version(),'torch':str(torch.__version__),'processor':platform.processor(),'threads':2},
          'scope':'Only existing records were audited; diagnostics were recomputed from frozen predictions. No training, new test inference or model selection.'}
(OUT/'evidence.json').write_bytes(json.dumps(metadata,ensure_ascii=False,indent=2).encode('utf-8'))
np.savez_compressed(OUT/'scores.npz',**{s:np.asarray(tracks['regional']['scores'][s]) for s in ('1','5')})
print(json.dumps({'verified':True,'regional':reg['rows'],'task_diagnostics':{s:{k:v for k,v in x.items() if k not in ('confusion','classes')} for s,x in diag.items()}},ensure_ascii=False))
