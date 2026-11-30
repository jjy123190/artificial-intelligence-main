"""Publish exactly the two rendered Office candidates; never overwrite unknown user edits."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from live_workspace import ROOT, WORK
C=WORK/'materials'; PUBLIC=ROOT/'deliverables/lab4'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    verifier=Path(__file__).with_name('verify_live_materials.py'); cmd=[sys.executable,'-B','-X','utf8',str(verifier)]
    subprocess.run(cmd+['--candidate'],check=True)
    backup=WORK/'before-delivery'; new=read(C/'materials.json')['sha256']; recorded=read(backup/'实时交付记录.json')['files']; old={name:recorded[name] for name in new}
    assert not list(PUBLIC.glob('~$*')), 'Close Office before publishing.'
    assert set(old)==set(new) and len(new)==2
    assert len(list((C/'render').glob('report-*.png')))==8 and len([p for p in (C/'render').glob('*.PNG') if not p.name.startswith('report-')])==20
    for name,h in new.items():
        assert Path(name).name==name and (name.endswith('_实验报告.docx') or name.endswith('_汇报_实时推理.pptx'))
        assert sha(PUBLIC/name) in {h,old[name]}, f'文件已被修改，保留原件：{name}'
        assert sha(C/'candidates'/name)==h
    for name,h in new.items():
        dst=PUBLIC/name
        if sha(dst)==h:continue
        if not (backup/name).exists():shutil.copy2(dst,backup/name)
        assert sha(backup/name)==old[name]
        fd,tmp=tempfile.mkstemp(dir=PUBLIC,suffix='.tmp');os.close(fd)
        try:
            shutil.copyfile(C/'candidates'/name,tmp);assert sha(Path(tmp))==h and sha(dst)==old[name];os.replace(tmp,dst)
        finally:Path(tmp).unlink(missing_ok=True)
    subprocess.run(cmd,check=True);(C/'published.json').write_text(json.dumps({'directory':str(PUBLIC),'sha256':new},ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
