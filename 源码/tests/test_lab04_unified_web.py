import json,unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from fastapi.testclient import TestClient
from backend.lab_four_unified import UnifiedLabFourService,details
from backend.api import create_app
from experiments.lab04 import unified256_methods as m

ROOT=Path(__file__).resolve().parents[1]
class UnifiedWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4);cls.service=UnifiedLabFourService(ROOT/'outputs/lab04')
    def test_metadata_and_input_validation(self):
        snap=self.service.snapshot();self.assertEqual(snap['audit']['status'],'passed');self.assertEqual(snap['model']['embedding'],256)
        with TestClient(create_app()) as client:
            r=client.get('/api/labs/lab04/unified/snapshot');self.assertEqual(r.status_code,200)
            self.assertAlmostEqual(r.json()['results']['full']['5']['accuracy'],35016/45000)
            for body in [{'method':'legacy','shots':5,'seed':1},{'method':'full','shots':2,'seed':1},{'method':'full','shots':5,'seed':-1}]:
                self.assertEqual(client.post('/api/labs/lab04/unified/run',json=body).status_code,422)
    def test_display_scores_exactly_follow_frozen_predictor(self):
        torch.manual_seed(19)
        for shot in [1,5]:
            s=torch.nn.functional.normalize(torch.randn(2,5*shot,256),dim=-1);q=torch.nn.functional.normalize(torch.randn(2,75,256),dim=-1);y=torch.arange(5).repeat_interleave(shot).repeat(2,1)
            prior={'means':torch.randn(64,256)*.02,'variances':torch.rand(64,256)*.01+.001}
            for name,spec in m.METHODS.items():
                bonus=torch.randn(2,75,5)*.03 if spec.local else None
                expected=m.calibrated(s,y,q,prior,m.RULES[0],spec,bonus)
                scores,_,_=details(s,y,q,prior,m.RULES[0],spec,bonus)
                self.assertTrue(torch.equal(scores.argmax(-1),expected),name)
                self.assertTrue(torch.allclose(scores.sum(-1),torch.ones(2,75),atol=1e-5),name)
    def test_cpu_replay_of_frozen_tasks(self):
        tasks=json.loads((ROOT/'outputs/lab04/continued_episodes.json').read_bytes())['episodes']
        summary=[]
        for shot in [1,5]:
            row=next(r for r in tasks if r['shots']==shot and r['episode']==0)
            ids=row['support_ids']+row['query_ids'];images=np.stack([np.asarray(Image.open(ROOT/'.local/mini-imagenet'/i).convert('RGB')) for i in ids])
            classes=list(dict.fromkeys(i.split('/')[1] for i in row['support_ids']));labels=np.array([classes.index(i.split('/')[1]) for i in row['support_ids']])
            for method in ['baseline','maml','full','no_alignment','no_mean','no_variance','no_update','no_balance','full_flip','full_local','full_flip_local','maml_no_adapt']:
                reference=json.loads((ROOT/f'outputs/lab04_unified256/test_{method}_{shot}shot.jsonl').read_text(encoding='utf-8').splitlines()[0])
                result=self.service.predict(images,labels,method)
                mismatches=[i for i,(a,b) in enumerate(zip(result['predictions'],reference['predictions'])) if a!=b]
                scores=np.asarray(result['scores']);self.assertEqual(scores.shape,(75,5));self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(np.array_equal(scores.argmax(-1),result['predictions']))
                summary.append({'method':method,'shot':shot,'episode':0,'prediction_matches':75-len(mismatches),'queries':75,'differences':[{'query_index':i,'cpu':result['predictions'][i],'gpu':reference['predictions'][i],'cpu_top2_margin':float(np.sort(scores[i])[-1]-np.sort(scores[i])[-2])} for i in mismatches],'latency_ms':result['latency_ms']})
        out=ROOT/'.local/sync-20261128/cpu-replay-sample.json';out.write_text(json.dumps(summary,indent=2),encoding='utf-8')
if __name__=='__main__':unittest.main()
