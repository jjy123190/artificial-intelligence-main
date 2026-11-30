"""Rebuild the classroom handoff record from verified real responses, never from hand-entered scores."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from live_workspace import ROOT, DEMO_RELEASE as WORK
MATERIALS = WORK / 'materials'
sys.path.insert(0, str(ROOT/'源码'))
from scripts.package_lab04_delivery import CURRENT_REQUIRED, RECORD, deployment_revision, verify_materials


def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def make():
    source=ROOT/'源码'; revision=deployment_revision(source); public=ROOT/'deliverables/lab4'
    files={p.name:sha(p) for p in public.iterdir() if p.is_file()}
    assert set(files)==set(CURRENT_REQUIRED), 'The public directory must only contain the three final files.'
    docs=read(MATERIALS/'final-materials-qa.json'); assert docs['sha256']=={k:files[k] for k in CURRENT_REQUIRED[:2]}
    video=read(WORK/'demo/video-validation.json'); track,=video['tracks']; evidence=read(WORK/'demo/recording-evidence.json')
    assert video['decoded'] and video['sha256']==files[CURRENT_REQUIRED[2]] and video['duration_seconds']==120 and not video['audio_tracks'] and not video['subtitle_tracks']
    methods=[r['method'] for r in evidence['runs']]; assert len(methods)==len(set(methods))==13
    shots={}; seed=None
    for shot in (1,5):
        runs=[read(MATERIALS/f'builtin-{shot}-{m}.json') for m in methods]; a=runs[0]; seed=a['seed'] if seed is None else seed
        def ids(r,field): return [q['id'] for q in r[field]]
        for r in runs:
            assert r['compute']=='live' and r['revision']==revision and r['shots']==shot and r['seed']==seed
            assert ids(r,'support')==ids(a,'support') and ids(r,'queries')==ids(a,'queries')
            assert len(r['queries'])==r['total']==75 and r['correct']==sum(q['predicted_id']==q['target_id'] for q in r['queries'])
        shots[str(shot)]={'support_ids':ids(a,'support'),'query_ids':ids(a,'queries'),'correct_by_method':{r['method']:r['correct'] for r in runs},'full_calibration':next(r for r in runs if r['method']=='full')['calibration_trace']}
    scores={r['method']:r['correct'] for r in evidence['runs']};assert scores==shots['5']['correct_by_method']
    parity=read(WORK/'input-parity.json'); assert parity['revision']==revision and parity['same_raw_pixels_uploaded']==975
    drift=read(WORK/'feature-shift.json'); assert drift['base']['images']==38400 and drift['novel']['images']==12000
    return {'revision':revision,'dataset':'mini-ImageNet','seed':seed,'methods':methods,'shots':shots,'files':files,
            'document':{'pages':docs['report_pages'],'slides':docs['editable_slides'],'paired_contrasts':docs['paired_live_contrasts']},
            'same_input_upload_predictions':parity['same_raw_pixels_uploaded'],'feature_shift_probe':drift,
            'video':{'seconds':video['duration_seconds'],'frames':track['frames'],'width':int(track['width']),'height':int(track['height']),
                     'audio_tracks':video['audio_tracks'],'subtitle_tracks':video['subtitle_tracks'],'methods':methods,'correct_by_method':scores,
                     'result_before_navigation':evidence['classification_result_before_navigation'],'single_unlabeled_upload':evidence['upload_single_real_inference'],
                     'upload_example':{'source':evidence['upload_example']['source'],'input_pixels_sha256':evidence['upload_example']['input_pixels_sha256'],'predicted':evidence['upload_example']['predicted']}}}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--write',action='store_true'); args=parser.parse_args()
    value=make(); path=ROOT/RECORD
    if args.write and read(path)!=value:
        backup=WORK/'before-delivery'/path.name
        assert backup.is_file() and sha(path)==sha(backup), 'Record changed since backup; refusing to overwrite.'
        fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.tmp');os.close(fd);temp=Path(tmp)
        try:
            temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');assert read(temp)==value;os.replace(temp,path)
        finally: temp.unlink(missing_ok=True)
    assert read(path)==value and verify_materials(ROOT)==value['revision']
    print(f"Verified {len(value['files'])} published files, {len(value['methods'])} methods, both shots and the split feature probe.")


if __name__=='__main__': main()
