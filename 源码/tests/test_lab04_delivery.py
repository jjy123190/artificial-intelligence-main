"""Full delivery must include materials alongside source without leaking local state."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from scripts.package_lab04_delivery import CURRENT_REQUIRED,build_delivery,verify_materials,material_files


class LabFourDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='lab04_delivery_fixture_');self.root=Path(self.temp.name).resolve()
        self.assertEqual(self.root.parent,Path(tempfile.gettempdir()).resolve())
        source=self.root/'源码';source.mkdir();self.source=source
        for name in ('main.py','README.md','打开网站.cmd','experiments/lab04/打开网站.cmd','web/dist/index.html','outputs/lab04/results.json'):
            path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('fixture',encoding='utf-8')
        for name in ('.local/private.json','.state/personal.json','web/node_modules/package.json'):
            path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('private',encoding='utf-8')
        from scripts.package_lab04_delivery import RECORD, METHOD_IDS
        self.current=self.root/'deliverables/lab4';self.current.mkdir(parents=True)
        for name in CURRENT_REQUIRED:(self.current/name).write_text('fixture '+name,encoding='utf-8')
        (self.current/'用户编辑中的演示.pptx').write_text('private',encoding='utf8');self.revision='a'*64
        self.record=self.root/RECORD;self.record.parent.mkdir(parents=True)
        correct={m:30 for m in METHOD_IDS};shots={str(s):{'support_ids':[f's{i}' for i in range(5*s)],'query_ids':[f'q{i}' for i in range(75)],'correct_by_method':correct} for s in (1,5)}
        self.data={'revision':self.revision,'files':{n:hashlib.sha256((self.current/n).read_bytes()).hexdigest() for n in CURRENT_REQUIRED},'dataset':'mini-ImageNet','methods':list(METHOD_IDS),'shots':shots,'same_input_upload_predictions':975,'document':{'paired_contrasts':11},'video':{'methods':list(METHOD_IDS),'correct_by_method':correct,'result_before_navigation':True,'single_unlabeled_upload':True,'seconds':120,'frames':3600,'width':1920,'height':1080,'audio_tracks':0,'subtitle_tracks':0}};self.record.write_text(json.dumps(self.data),encoding='utf8')

    def tearDown(self):self.temp.cleanup()

    def test_bundle_layout_checksums_allowlist_and_launcher_are_correct(self):
        with patch('scripts.package_lab04_delivery.deployment_revision',return_value=self.revision):
            result=build_delivery(self.root)
        self.assertTrue(result['all_hashes_match'])
        with zipfile.ZipFile(result['archive']) as z:
            names=set(z.namelist());hashes=json.loads(z.read('SHA256.json'))
            self.assertEqual(names,set(hashes)|{'SHA256.json'})
            self.assertIn('源码/main.py',names);self.assertEqual({n for n in names if n.startswith('deliverables/')},{'deliverables/lab4/'+n for n in CURRENT_REQUIRED})
            self.assertFalse(any('.local/' in name or '.state/' in name or '/node_modules/' in name for name in names))
            launcher=z.read('打开实验四.cmd').decode('utf-8')
            self.assertIn('源码\\experiments\\lab04\\打开网站.cmd',launcher)
            self.assertNotIn('打开网站.cmd" lab04',launcher)
            for name,digest in hashes.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)

    def test_missing_current_file_is_not_silently_omitted(self):
        path=self.current/CURRENT_REQUIRED[0];path.unlink()
        with self.assertRaises(FileNotFoundError):material_files(self.root)

    def test_wrong_media_revision_and_changed_demo_are_rejected(self):
        self.data['video']['seconds']=90;self.record.write_text(json.dumps(self.data),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'Incomplete'):verify_materials(self.root)
        self.data['video']['seconds']=120;self.record.write_text(json.dumps(self.data),encoding='utf8');(self.current/CURRENT_REQUIRED[-1]).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'checksum mismatch'):verify_materials(self.root)

    def test_unpaired_real_demo_claim_is_rejected(self):
        self.data['video']['correct_by_method']={};self.record.write_text(json.dumps(self.data),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'Incomplete'): verify_materials(self.root)

    def test_changed_model_revision_prevents_packaging(self):
        with patch('scripts.package_lab04_delivery.deployment_revision',return_value='other'):
            with self.assertRaisesRegex(ValueError,'do not describe'):build_delivery(self.root)
        self.assertFalse((self.source/'outputs/submissions').exists())


if __name__=='__main__':unittest.main()
