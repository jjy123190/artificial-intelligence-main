"""Input integrity and label separation for genuine uploaded-image inference."""
import base64
import copy
import io
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from pydantic import ValidationError
from backend.schemas import UploadedLabFourTask
from backend.lab_four_upload import decode_image, run_upload
from backend.lab_four_product import ProductLabFourService
from backend.service import WebError

ROOT=Path(__file__).resolve().parents[1]

def image(i):
    stream=io.BytesIO()
    pixels=np.full((84,84,3),i*13,dtype=np.uint8)
    Image.fromarray(pixels).save(stream,format='PNG')
    return {'name':f'{i}.png','image':'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()}

def payload():
    return UploadedLabFourTask.model_validate({'method':'baseline','shots':1,'classes':[{'name':f'类别{i}','support':[image(i)]} for i in range(5)],'queries':[image(7)]}).model_dump()

class UploadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service=ProductLabFourService(ROOT/'outputs/lab04')
        cls.snap=cls.service.snapshot()
    def test_invalid_and_duplicate_images(self):
        with self.assertRaises(WebError):decode_image('data:image/png;base64,aW52YWxpZA==')
        p=payload();p['queries'][0]=dict(p['classes'][0]['support'][0],target=None)
        with self.assertRaises(WebError) as caught:run_upload(self.service,p)
        self.assertEqual(caught.exception.code,'duplicate_images')
    def test_label_does_not_enter_predictor(self):
        p=payload();model=next(m for m in self.snap['models'] if m['id']=='baseline')
        returned={'predictions':[2],'scores':[[.1,.1,.6,.1,.1]],'latency_ms':1.,'checkpoint_sha256':model['checkpoint_sha256']}
        with patch('backend.lab_four_upload.unified_predict',return_value=returned) as predictor:
            a=run_upload(self.service,p)
            inputs1=predictor.call_args.args
            p['queries'][0]['target']=2
            b=run_upload(self.service,p)
            inputs2=predictor.call_args.args
        self.assertEqual(len(inputs1),5)
        self.assertTrue(np.array_equal(inputs1[1],inputs2[1]))
        self.assertEqual(inputs1[2:],inputs2[2:])
        self.assertIsNone(a['accuracy']);self.assertIsNone(a['queries'][0]['correct'])
        self.assertEqual(b['accuracy'],1);self.assertEqual(a['task_id'],b['task_id'])
        self.assertEqual(a['queries'][0]['predicted_id'],b['queries'][0]['predicted_id'])
    def test_partial_labels_and_finite_scores(self):
        p=payload();p['queries'].append(dict(image(8),target=0));model=next(m for m in self.snap['models'] if m['id']=='baseline')
        raw={'predictions':[2,1],'scores':[[.1,.1,.6,.1,.1],[.1,.6,.1,.1,.1]],'latency_ms':2.,'checkpoint_sha256':model['checkpoint_sha256']}
        with patch('backend.lab_four_upload.unified_predict',return_value=raw):
            r=run_upload(self.service,p)
        self.assertEqual((r['total'],r['labeled_total'],r['correct'],r['accuracy']),(2,1,0,0))
        raw['scores'][0][0]=float('nan')
        with patch('backend.lab_four_upload.unified_predict',return_value=raw),self.assertRaises(WebError):run_upload(self.service,p)
    def test_schema_rejects_unsupported_counts(self):
        p=payload();p['balanced']=True
        with self.assertRaises(ValidationError):UploadedLabFourTask.model_validate(p)
        p=payload();p['classes'][0]['name']=' '
        with self.assertRaises(ValidationError):UploadedLabFourTask.model_validate(p)
        p=payload();p['classes'][0]['support'].append(image(8))
        with self.assertRaises(ValidationError):UploadedLabFourTask.model_validate(p)

if __name__=='__main__':unittest.main()
