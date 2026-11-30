"""The classroom product can classify on CPU without any archived predictions."""
import base64
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from backend.lab_four_live import LiveLabFourService, SOURCES, trace_ok
from backend.lab_four_unified import details
from backend.lab_four_upload import run_upload
from backend.schemas import UploadedLabFourTask
from experiments.lab04 import unified256_methods as m

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=json.loads((SOURCES/'live_assets.json').read_bytes())

class LiveDeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup)
        root=Path(cls.tmp.name)
        for name in MANIFEST['assets']:
            src=ROOT/'outputs'/name;target=root/name;target.parent.mkdir(exist_ok=True,parents=True)
            try:os.link(src,target)
            except OSError:shutil.copyfile(src,target)
        cls.service=LiveLabFourService(root/'lab04');cls.cat=cls.service.snapshot()
        assert len(list(root.rglob('*.*')))==8

    def test_archive_free_real_models_and_inputs(self):
        self.assertEqual(len(self.cat['models']),13);self.assertNotIn('metrics',self.cat);self.assertNotIn('distributions',self.cat)
        self.assertTrue(all('metrics' not in model for model in self.cat['models']));self.assertTrue(all('shots' not in c for c in self.cat['analysis']['contrasts']))
        original=self.service.preview(1,20261124);self.assertEqual(len(original['classes']),5);self.assertEqual(original['query_count'],75)
        self.assertNotIn('accuracy',original);self.assertNotIn('queries',original)
        for method,score in [('baseline',52),('full',58),('maml',42),('regional',56)]:
            with self.subTest(method=method):
                r=self.service.run(dict(method=method,shots=1,seed=20261124));self.assertEqual(r['correct'],score);self.assertEqual(r['compute'],'live');self.assertEqual(r['revision'],self.cat['revision']);self.assertEqual(sum(q['correct'] for q in r['queries']),score)
                self.assertEqual({(s['id'],s['image']) for s in r['support']},{(s['sample_id'],s['image']) for s in original['classes']});self.assertEqual('calibration_trace' in r,method=='full')

    def test_single_query_unsupervised_parity_and_no_update(self):
        def image(i):
            buf=io.BytesIO(); Image.fromarray(np.full((84,84,3),i*20,np.uint8)).save(buf,format='PNG');return dict(name=f'{i}.png',image='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode())
        p=UploadedLabFourTask.model_validate(dict(method='full',shots=1,classes=[dict(name=str(i),support=[image(i)]) for i in range(5)],queries=[image(9)])).model_dump();a=run_upload(self.service,p);self.assertIsNone(a['accuracy']);self.assertIsNone(a['calibration_trace']['variance_gap_rms']);self.assertTrue(a['transductive']);self.assertFalse(a['balanced_queries']);p['queries'][0]['target']=3
        b=run_upload(self.service,p);self.assertEqual(b['queries'][0]['probabilities'],a['queries'][0]['probabilities']);self.assertEqual(a['task_id'],b['task_id']);self.assertEqual(a['calibration_trace'],b['calibration_trace']);p['method']='no_balance';c=run_upload(self.service,p);self.assertEqual(a['queries'][0]['probabilities'],c['queries'][0]['probabilities']);p['method']='no_update';self.assertFalse(run_upload(self.service,p)['transductive'])

    def test_independent_moment_and_prototype_calculation(self):
        torch.set_num_threads(2); gen=torch.Generator().manual_seed(61);vec=lambda n:F.normalize(torch.randn(n,256,generator=gen),dim=-1)
        s,q=vec(25),vec(15);y=torch.arange(5).repeat_interleave(5);mean=vec(64);var=torch.rand(64,256,generator=gen)*.01+.01
        prior=dict(means=mean,variances=var);rule=MANIFEST['rule'];method=m.METHODS['full'];trace={}
        weights,_,final=details(s[None],y[None],q[None],prior,rule,method,None,trace=trace)
        self.assertTrue(trace_ok(trace,5,15,True));self.assertTrue(torch.equal(weights.argmax(-1),m.calibrated(s[None],y[None],q[None],prior,rule,method)))
        self.assertAlmostEqual(trace['mean_gap_l2'],np.linalg.norm(s.numpy().mean(0)-q.numpy().mean(0)),6);self.assertAlmostEqual(trace['variance_gap_rms'],np.sqrt(np.mean((s.numpy().var(0)-q.numpy().var(0))**2)),7)
        for i,row in enumerate(trace['classes']):
            ss=s.numpy()[y==i]; raw=ss.mean(0);idx=np.argsort(np.square(mean.numpy()-raw).sum(1))[:3];mu=mean.numpy()[idx].mean(0);norm=lambda v:v/np.linalg.norm(v);init=norm(.9*raw+.1*mu)
            nearvar=np.mean(var.numpy()[idx]+(mean.numpy()[idx]-mu)**2,axis=0); shrunk=((ss-raw)**2).sum(0)/8+4*nearvar/8;expected=.8*var.numpy().mean()+.2*np.maximum(shrunk,.1*var.numpy().mean(0))
            self.assertAlmostEqual(row['mean_shift_l2'],np.linalg.norm(norm(raw)-init),6);self.assertAlmostEqual(row['variance_scale_ratio'],expected.mean()/var.numpy().mean(),5);self.assertAlmostEqual(row['update_shift_l2'],np.linalg.norm(final[0,i].numpy()-init),6)
        self.assertFalse(trace_ok(dict(trace,variance_gap_rms=float('nan')),5,15,True)); self.assertFalse(trace_ok(dict(trace,classes=trace['classes'][::-1]),5,15,True))

if __name__=='__main__':unittest.main()
