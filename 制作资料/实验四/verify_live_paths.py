"""Compare real HTTP upload predictions to the browser exports; never train or send images off the local machine."""
import base64, hashlib, io, json, shutil, sys
from pathlib import Path
import requests
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]; SRC=ROOT/'源码'; sys.path.insert(0,str(SRC))
from experiments.lab04.inference import load_demo_pool
from live_workspace import WORK, DEMO_RELEASE
B=WORK/'browser'; OUT=WORK/'materials';OUT.mkdir(exist_ok=True,parents=True)
URL='http://127.0.0.1:8765/api/labs/lab04/product'; load=lambda p:json.loads(p.read_bytes())
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False),encoding='utf8')
def main():
    session=requests.Session();cat=session.get(URL+'/catalog',timeout=20).json(); methods=[m['id'] for m in cat['models']]
    assert len(methods)==13 and 'metrics' not in cat
    pool=load_demo_pool(SRC/'outputs/lab04'); byid={str(s):i for i,s in enumerate(pool['ids'])}
    def image(s):
        buf=io.BytesIO(); Image.fromarray(pool['images'][byid[s['id']]]).save(buf,format='PNG');return {'name':Path(s['id']).stem+'.png','image':'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()}
    audits=[]; taskid=None
    for shot in (1,5):
        ref=load(B/f'regional-{shot}shot.json'); prev=session.post(URL+'/preview',json={'shots':shot,'seed':ref['seed']},timeout=20).json()
        assert len(prev['classes'])==5 and prev['revision']==cat['revision'] and all(any(s['class_id']==c['id'] and s['id']==c['sample_id'] and s['image']==c['image'] for s in ref['support']) for c in prev['classes']);save(OUT/f'preview-{shot}.json',prev)
        classes=[{'name':c['name'],'support':[image(s) for s in ref['support'] if s['class_id']==c['id']]} for c in ref['classes']]; ids=[c['id'] for c in ref['classes']]; qs=[dict(image(q),target=ids.index(q['target_id'])) for q in ref['queries']]
        if shot==5:
            # Classroom recording: the 5 references come from this episode; its unlabeled query is a real external video frame.
            # The separate 975-prediction parity check below still uses the 75 original episode queries.
            target=DEMO_RELEASE/'demo-input';target.mkdir(parents=True,exist_ok=True);support=[]
            for i,c in enumerate(classes):
                sample=c['support'][0];file=target/f'reference-{i+1}.png';file.write_bytes(base64.b64decode(sample['image'].split(',',1)[1],validate=True));support.append({'target':i,'path':file.name})
            assets=Path(__file__).with_name('demo-assets');meta=load(assets/'query-source.json');assert Path(meta['file']).name==meta['file']
            frame=assets/meta['file'];assert hashlib.sha256(frame.read_bytes()).hexdigest()==meta['sha256']
            shutil.copyfile(frame,target/frame.name);save(target/'inputs.json',{'classes':[{'name':c['name']} for c in classes],'support':support,'queries':[{'path':frame.name}]})
        for m in methods:
            r=load(B/f'{m}-{shot}shot.json');old=load(SRC/f'.local/live-only-20261129/builtin-{shot}-{m}.json');assert r['revision']==cat['revision'] and r['checkpoint_sha256']==old['checkpoint_sha256']
            assert [(q['id'],q['target_id'],q['predicted_id']) for q in r['queries']]==[(q['id'],q['target_id'],q['predicted_id']) for q in old['queries']]
            save(OUT/f'builtin-{shot}-{m}.json',r)
            if shot!=5:continue
            res=session.post(URL+'/upload',json={'method':m,'seed':0,'shots':5,'balanced':True,'classes':classes,'queries':qs},timeout=240);res.raise_for_status();u=res.json();assert u['revision']==r['revision'] and u['checkpoint_sha256']==r['checkpoint_sha256'];taskid=taskid or u['task_id'];assert taskid==u['task_id'];uid=[c['id'] for c in u['classes']]
            assert u['labeled_total']==75 and u['accuracy']==r['accuracy']
            save(OUT/f'upload-exact-{m}.json',u)
            assert [(ids.index(q['predicted_id']),ids.index(q['target_id'])) for q in r['queries']]==[(uid.index(q['predicted_id']),uid.index(q['target_id'])) for q in u['queries']]
            probs=lambda x:np.array([q['probabilities'] for q in x['queries']]); err=float(np.abs(probs(r)-probs(u)).max()); print(m,r['correct'],'max score difference:',err,flush=True)
            # Predictions must agree exactly. CPU floating-point kernel reductions can vary
            # in their least significant bits across executions.
            np.testing.assert_allclose(probs(r),probs(u),rtol=2e-5,atol=3e-6)
            if m=='full':
                t=r['calibration_trace'];v=u['calibration_trace']; assert t.keys()==v.keys()
                for k in t:
                    if k=='classes':
                        for x,y in zip(t[k],v[k],strict=True):np.testing.assert_allclose(list(x.values()),[y[z] for z in x],atol=3e-6,rtol=2e-5)
                    else: np.testing.assert_allclose(t[k],v[k],atol=3e-6,rtol=2e-5)
            audits.append({'method':m,'matching_decisions':75,'max_abs_score_difference':err,'correct':r['correct']})
    result={'revision':cat['revision'],'task':20261124,'builtin_repeat_predictions':1950,'same_raw_pixels_uploaded':975,'pairs':audits,'task_id':taskid};save(WORK/'input-parity.json',result);print('PASS 1950 repeated decisions; 975 identical uploaded decisions; score vectors agree to floating-point tolerance.')
if __name__=='__main__': main()
