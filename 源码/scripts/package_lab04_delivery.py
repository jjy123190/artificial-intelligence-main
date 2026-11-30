"""Create one runnable lab04 delivery including source and the three verified classroom materials.

Keeps the source checkout at 源码/ beside deliverables/ so approved download
paths work after extraction. All files are explicitly checksummed; no .local,
training data, installed dependencies, private state or nested source ZIPs.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import zipfile
from .package_project import ROOT, build_package

CURRENT_REQUIRED=(
    '实验四_小样本学习与特征校准_实验报告.docx',
    '实验四_小样本学习与特征校准_汇报_实时推理.pptx',
    '实验四_网站操作演示_Demo.mp4',
)
RECORD=Path('制作资料/实验四/实时交付记录.json')
METHOD_IDS=frozenset('regional full baseline maml no_alignment no_mean no_variance no_update no_balance full_flip full_local full_flip_local maml_no_adapt'.split())

def hash_file(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def material_files(repo):
    repo=Path(repo).resolve();root=repo/'deliverables/lab4'
    files=[root/name for name in CURRENT_REQUIRED]
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(repo) or root.is_symlink(): raise ValueError('Unsafe material path')
        if not path.is_file():raise FileNotFoundError(f'缺少已发布材料：{path.name}')
    return files  # allowlist: never include Office lock files, backups, or the user’s other presentation


def verify_materials(repo):
    import re
    repo=Path(repo).resolve();files=material_files(repo);record=json.loads((repo/RECORD).read_bytes())
    rev=record['revision']; hashes=record['files']
    if not re.fullmatch(r'[a-f0-9]{64}',rev) or set(hashes)!=set(CURRENT_REQUIRED): raise ValueError('Invalid published identities')
    for p in files:
        if hash_file(p)!=hashes[p.name]:raise ValueError('Material checksum mismatch: '+p.name)
    if record['dataset']!='mini-ImageNet' or set(record['methods'])!=METHOD_IDS or len(record['methods'])!=13 or set(record['shots'])!={'1','5'}: raise ValueError('Invalid real-task coverage')
    for shot,run in record['shots'].items():
        si,qi,correct=run['support_ids'],run['query_ids'],run['correct_by_method']
        if len(si)!=5*int(shot) or len(qi)!=75 or len(set(si+qi))!=len(si)+len(qi) or set(correct)!=METHOD_IDS or not all(type(n) is int and 0<=n<=75 for n in correct.values()):raise ValueError('Invalid live task evidence')
    v=record['video']
    if (set(v['methods'])!=METHOD_IDS or len(v['methods'])!=13 or v['correct_by_method']!=record['shots']['5']['correct_by_method'] or v['result_before_navigation'] is not True or v['single_unlabeled_upload'] is not True or
        (v['seconds'],v['frames'],v['width'],v['height'],v['audio_tracks'],v['subtitle_tracks'])!=(120,3600,1920,1080,0,0) or record['same_input_upload_predictions']!=975 or record['document']['paired_contrasts']!=11):raise ValueError('Incomplete live presentation evidence')
    return rev


def deployment_revision(source):
    from backend.lab_four_live import LiveLabFourService
    return LiveLabFourService(source/'outputs/lab04').snapshot()['revision']


def build_delivery(repo=None):
    repo=Path(repo).resolve() if repo else ROOT.parent
    source=repo/'源码'
    if not source.is_dir():raise FileNotFoundError('Bundle expects repo/源码')
    files=material_files(repo);revision=verify_materials(repo)
    if deployment_revision(source)!=revision:raise ValueError('Materials do not describe deployed model')
    source_package=build_package('lab04',source)
    directory=source/'outputs/submissions';destination=directory/('lab04-complete-delivery-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'.zip')
    temporary=destination.with_suffix('.zip.tmp');hashes={}
    note=('实验四：打开根目录“打开实验四.cmd”。依赖若未安装，先按源码/README.md准备。\n'
          '成绩来自网页本地CPU推理，启动时不显示准确率。报告、实时推理PPT和120秒静音演示在deliverables/lab4。\n'
          '教师要求核对和实测记录在制作资料/实验四；完整清单见SHA256.json。\n').encode('utf-8')
    launcher='@echo off\r\nsetlocal\r\nchcp 65001 >nul\r\ncall "%~dp0源码\\experiments\\lab04\\打开网站.cmd" %*\r\nexit /b %errorlevel%\r\n'.encode('utf-8')
    try:
        with zipfile.ZipFile(source_package['archive']) as src,zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
            for info in src.infolist():
                if info.is_dir():continue
                if '..' in Path(info.filename).parts or Path(info.filename).is_absolute():raise ValueError('Unsafe source ZIP member')
                content=src.read(info.filename);name='源码/'+info.filename;archive.writestr(name,content);hashes[name]=hashlib.sha256(content).hexdigest()
            for path in files:
                name=path.relative_to(repo).as_posix();archive.write(path,name);hashes[name]=hash_file(path)
            for path in [repo/RECORD, repo/'制作资料/实验四/要求与证据核对.md']:
                if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(repo):
                    name=path.relative_to(repo).as_posix();archive.write(path,name);hashes[name]=hash_file(path)
            for name,content in (('交付说明.txt',note),('打开实验四.cmd',launcher)):
                archive.writestr(name,content);hashes[name]=hashlib.sha256(content).hexdigest()
            archive.writestr('SHA256.json',json.dumps(hashes,ensure_ascii=False,indent=2))
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:raise ValueError('Full delivery ZIP corruption')
            if set(archive.namelist())!=set(hashes)|{'SHA256.json'}:raise ValueError('Full delivery inventory mismatch')
            for name,digest in hashes.items():
                if hashlib.sha256(archive.read(name)).hexdigest()!=digest:raise ValueError('Full delivery checksum mismatch: '+name)
        temporary.replace(destination)
    finally:temporary.unlink(missing_ok=True)
    return {'archive':str(destination),'bytes':destination.stat().st_size,'sha256':hash_file(destination),'files':len(hashes),
            'artifact_revision':revision,'source_archive':source_package['archive'],'live_materials_only':True,'all_hashes_match':True,'private_state_excluded':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo');args=parser.parse_args()
    print(json.dumps(build_delivery(args.repo),ensure_ascii=False,indent=2))
