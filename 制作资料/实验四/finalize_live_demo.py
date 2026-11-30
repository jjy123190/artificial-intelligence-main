"""Trim only the recorded CPU wait. Validate stream, real browser frames and exports before publishing."""
import argparse
import base64
import io
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageChops, ImageDraw, ImageStat

from live_workspace import ROOT, DEMO_RELEASE as RELEASE
WORK = RELEASE / 'demo'
RAW = WORK / 'recording-raw.mp4'
VIDEO = WORK / 'recording-120s.mp4'
PUBLIC = ROOT / 'deliverables/lab4/实验四_网站操作演示_Demo.mp4'
PRIOR_QA = RELEASE / 'before-delivery/实时交付记录.json'
BACKUP = WORK.parent / 'before-delivery' / PUBLIC.name
RATE, LENGTH = 30, 120
METHODS = set('regional full baseline maml no_alignment no_mean no_variance no_update no_balance full_flip full_local full_flip_local maml_no_adapt'.split())

def read(p): return json.loads(p.read_bytes())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, data): p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def ff(*args):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-nostdin', '-loglevel', 'error', '-xerror', '-y', *map(str,args)], check=True,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

def check_recording(e):
    assert RAW.is_file() and e['errors']==[] and not e['audio'] and not e['subtitles']
    assert e['duration_seconds']==LENGTH and e['all_13_selected_and_run'] and e['classification_result_before_navigation'] and e['upload_single_real_inference']
    assert len(e['runs'])==13 and {r['method'] for r in e['runs']}==METHODS
    assert e['upload']==[{'method':'regional', 'total':1, 'accuracy':None}]
    before=read(WORK/'exports/模型对比-20261124.json')['runs']; assert len(before)==13
    for r in before:
        assert r==read(WORK/f"builtin-{r['method']}.json") and 'formal' not in r and r['compute']=='live'
        assert r['total']==75 and r['correct']==sum(q['predicted_id']==q['target_id'] for q in r['queries']) and r['accuracy']==r['correct']/75
        example=read(RELEASE/'materials'/f"builtin-5-{r['method']}.json");assert r['revision']==example['revision']
        assert r['checkpoint_sha256']==example['checkpoint_sha256'] and [(q['id'],q['predicted_id']) for q in r['queries']]==[(q['id'],q['predicted_id']) for q in example['queries']]
    up=read(WORK/'upload-regional.json'); assert up['balanced_queries'] is False and up['labeled_total']==0 and up['accuracy'] is None
    assert read(WORK/'exports/上传图片推理结果.json')['runs']==[up]
    assert len(up['support'])==5 and len(up['queries'])==1 and len(up['queries'][0]['probabilities'])==5
    dog=e['upload_example'];assets=Path(__file__).with_name('demo-assets');src=read(assets/'query-source.json')
    assert dog['source']==src and Path(src['file']).name==src['file']
    assert digest(assets/src['file'])==digest(RELEASE/'demo-input'/src['file'])==src['sha256']
    q,=up['queries'];assert q['name']==dog['query_name']==src['file'] and q['target_id'] is None
    with Image.open(io.BytesIO(base64.b64decode(q['image'].split(',',1)[1],validate=True))) as thumb:
        assert thumb.size==(84,84) and hashlib.sha256(thumb.convert('RGB').tobytes()).hexdigest()==q['id']==dog['input_pixels_sha256']
    assert dog['predicted']==next(c['name'] for c in up['classes'] if c['id']==q['predicted_id'])
    assert sorted(dog['image_boxes'])==['prediction','preview','scores']
    coverage={v['label']:v['text'] for v in e['coverage']}; assert '85.33%' in coverage['分类结果'] and '64/75' in coverage['分类结果']
    assert '未提供真实标签，不计算准确率' in coverage['无标签图片不计算准确率'] and '已选13项' in coverage['13个方案全选']
    trace=next(r for r in before if r['method']=='full')['calibration_trace'];assert f"{trace['mean_gap_l2']:.4f}" in coverage['校准实测'] and f"{trace['variance_gap_rms']:.6f}" in coverage['校准实测'] and '非预测结果' in coverage['无预测的输入预览']
    table=coverage['11项实时消融']; assert len(table.splitlines()[-11:])==11 and '去除支持集任务适应' in table and '等待两项均完成' not in table and '尚未运行' not in table
    scenes={s['label']:s for s in e['timeline']}; result=scenes['先显示分类结果']; nav=scenes['全部13项实时模型对比']
    assert result['output_end']<nav['output_seconds'] and scenes['启动真实CPU推理']['output_end']<result['output_seconds']
    assert all(s['route']=='#/labs/lab04' for s in e['timeline'] if s['output_seconds']<nav['output_seconds'])
    assert len(e['wait_cuts'])==1; cut=e['wait_cuts'][0]; cf=e['capture_fps']; assert cf==cut['fps']==15
    assert scenes['启动真实CPU推理']['end']<cut['start_frame']/cf<cut['end_frame']/cf<result['seconds']
    return scenes

def encode(e):
    fps=e['capture_fps']; factor=RATE//fps; assert factor*fps==RATE
    end=e['frames']*factor; cut=e['wait_cuts'][0]; a=cut['start_frame']*factor; b=cut['end_frame']*factor
    assert end-(b-a)==RATE*LENGTH
    expr=f"select='lt(n,{a})+gte(n,{b})',setpts=N/({RATE}*TB)"
    ff('-i', RAW, '-map','0:v:0','-vf',expr,'-an','-sn','-dn','-r',RATE,'-frames:v',RATE*LENGTH,'-c:v','libx264','-preset','fast','-crf',18,'-pix_fmt','yuv420p','-movflags','+faststart','-map_metadata','-1',VIDEO)
    save(WORK/'edit-decision.json',{'raw_sha256':digest(RAW),'fps':RATE,'kept_frame_ranges_exclusive':[[0,a],[b,end]],'excluded_seconds':(b-a)/RATE,'reason':'CPU inference waiting only'})

def streams(path):
    buf=path.read_bytes()
    def boxes(start,end):
        while start+8<=end:
            size,kind=struct.unpack_from('>I4s',buf,start); header=8
            if size==1: size=struct.unpack_from('>Q',buf,start+8)[0]; header=16
            if not size: size=end-start
            assert header<=size<=end-start
            yield kind,start+header,start+size; start+=size
    def duration(start):
        version=buf[start]; off=start+(20 if version else 12); scale=struct.unpack_from('>I',buf,off)[0]; n=8 if version else 4
        return int.from_bytes(buf[off+4:off+4+n],'big')/scale
    moov=next((s,e) for k,s,e in boxes(0,len(buf)) if k==b'moov'); tracks=[]; movie=None
    for kind,s,e in boxes(*moov):
        if kind==b'mvhd': movie=duration(s)
        if kind!=b'trak': continue
        track={}
        for k,a,b in boxes(s,e):
            if k==b'tkhd': track['width'],track['height']=[v/65536 for v in struct.unpack_from('>II',buf,b-8)]
            if k==b'mdia':
                for k2,x,y in boxes(a,b):
                    if k2==b'mdhd': track['duration']=duration(x)
                    if k2==b'hdlr': track['handler']=buf[x+8:x+12].decode()
                    if k2==b'minf':
                        for k3,c,d in boxes(x,y):
                            if k3==b'stbl':
                                for k4,i,j in boxes(c,d):
                                    if k4==b'stsz': track['frames']=struct.unpack_from('>I',buf,i+8)[0]
                                    if k4==b'stsd': track['codec']=buf[i+12:i+16].decode()
        tracks.append(track)
    return movie, tracks

def verify(e,scenes):
    movie,tracks=streams(VIDEO)
    assert movie==120 and tracks==[dict(width=1920,height=1080,duration=120,handler='vide',frames=3600,codec='avc1')],(movie,tracks)
    ff('-i',VIDEO,'-map','0:v:0','-f','null','-')  # decode through the very last packet
    rows=[('查看全部方案和参照',7.5),('先显示分类结果',16),('类别召回率和混淆矩阵',20),('全部13项实时模型对比',34),('13项类别热力图',42),('五类原型与特征差异',53.6),('实时校准和组合消融',56.8),('完整数值表',62),('模型原理与损失',70),('设置5类并上传参考图片',89),('上传单张待分类图片',94),('展示单张图片真实预测',104),('展开上传图片类别分数',109),('保留操作完成后的结果画面',119.9)]
    results=[]; sheet=Image.new('RGB',(4*400,math.ceil(len(rows)/4)*250),'#f4f4f4'); draw=ImageDraw.Draw(sheet)
    for i,(label,t) in enumerate(rows):
        s=scenes[label]; ix=e['timeline'].index(s)+1; assert s['output_end']<=t
        frame=WORK/f'frame-{t:g}.png'; ff('-ss',t,'-i',VIDEO,'-map','0:v:0','-frames:v',1,frame)
        with Image.open(frame) as im, Image.open(WORK/'captures'/f'{ix:02}.png') as ref:
            assert im.size==ref.size==(1920,1080)
            a,b=[v.convert('RGB').resize((480,270),Image.Resampling.LANCZOS) for v in (im,ref)]
            mae=sum(ImageStat.Stat(ImageChops.difference(a,b)).mean)/3
            assert mae<5,(label,t,mae)
            x,y=(i%4)*400,(i//4)*250; sheet.paste(a.resize((400,225)),(x,y+22)); draw.text((x+8,y+3),f'{t:g} s / scene {ix}',fill='#132d41')
        results.append(dict(scene=label,seconds=t,channel_error=round(mae,3)))
    # Compare the dog thumbnail visible in three decoded movie frames with the actual uploaded pixels.
    # A page-wide similarity test alone would miss a wrong/empty image in this small part of the frame.
    q=read(WORK/'upload-regional.json')['queries'][0]; dog=e['upload_example']; dog_checks=[]
    with Image.open(io.BytesIO(base64.b64decode(q['image'].split(',',1)[1],validate=True))) as thumb:
        expected=thumb.convert('RGB')
    for name,sec in [('preview',94),('prediction',104),('scores',109)]:
        b=dog['image_boxes'][name]; scale=b['dpr']; assert scale==1.5
        box=tuple(round(scale*v) for v in (b['x'],b['y'],b['x']+b['width'],b['y']+b['height']))
        assert 0<=box[0]<box[2]<=1920 and 0<=box[1]<box[3]<=1080 and box[2]-box[0]>=(90 if name=='preview' else 150)
        with Image.open(WORK/f'frame-{sec:g}.png') as still:
            actual=still.convert('RGB').crop(box).resize((84,84),Image.Resampling.LANCZOS)
        error=sum(ImageStat.Stat(ImageChops.difference(actual,expected).crop((6,6,78,78))).mean)/3
        assert error<15,(name,sec,box,error,'wrong or obscured image');dog_checks.append({'scene':name,'seconds':sec,'encoded_image_box':box,'mean_pixel_error':round(error,3)})
    sheet.save(WORK/'video-contact.jpg',quality=91)
    result=dict(duration_seconds=movie,tracks=tracks,audio_tracks=0,subtitle_tracks=0,decoded=True,frames_vs_browser=results,sha256=digest(VIDEO),size_bytes=VIDEO.stat().st_size,methods=len(e['runs']),upload_unlabeled=True,dog_frame_checks=dog_checks)
    save(WORK/'video-validation.json',result); return result

def publish(result):
    # Never overwrite a video edited since the previous backup/check.
    if PUBLIC.exists() and digest(PUBLIC)!=result['sha256']:
        assert digest(PUBLIC)==read(PRIOR_QA)['files'][PUBLIC.name], 'The existing video was modified; do not overwrite.'
        BACKUP.parent.mkdir(exist_ok=True);
        if not BACKUP.exists(): shutil.copy2(PUBLIC,BACKUP)
        assert digest(BACKUP)==digest(PUBLIC)
    if not PUBLIC.exists() or digest(PUBLIC)!=result['sha256']:
        fd,name=tempfile.mkstemp(dir=PUBLIC.parent,suffix='.mp4.tmp'); os.close(fd); temp=Path(name)
        try:
            shutil.copyfile(VIDEO,temp); assert digest(temp)==result['sha256']; os.replace(temp,PUBLIC)
        finally: temp.unlink(missing_ok=True)
    assert digest(PUBLIC)==result['sha256']; save(WORK/'published.json',dict(path=str(PUBLIC),sha256=result['sha256'],bytes=PUBLIC.stat().st_size))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--publish',action='store_true');parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    evidence=read(WORK/'recording-evidence.json');scenes=check_recording(evidence)
    if not args.verify_only: encode(evidence)
    result=verify(evidence,scenes)
    if args.publish: publish(result)
    print(json.dumps({k:v for k,v in result.items() if k!='frames_vs_browser'},ensure_ascii=False))