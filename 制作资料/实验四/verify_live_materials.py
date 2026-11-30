"""Cross-check the published lab-four materials against actual browser responses and Office renders."""
import sys
import hashlib
import json
import re
import zipfile
from pathlib import Path

import fitz
from docx import Document
from lxml import etree
from pptx import Presentation

from live_workspace import ROOT, MATERIALS as WORK
DEST=WORK/'candidates' if '--candidate' in sys.argv else ROOT/'deliverables/lab4'
LABELS={'Baseline':'baseline','MAML':'maml','完整特征校准':'full','ResNet12＋局部匹配':'regional','去分布对齐':'no_alignment','去均值校准':'no_mean','去方差校准':'no_variance','去原型更新':'no_update','去查询均衡':'no_balance','双视图校准':'full_flip','校准＋局部匹配':'full_local','双视图校准＋局部匹配':'full_flip_local','MAML无任务适应':'maml_no_adapt'}

def read(p):return json.loads(p.read_bytes())
def normalized(s):return re.sub(r'\s','',s)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest=read(WORK/'materials.json');doc,ppt=[DEST/Path(manifest[k]).name for k in ('report','ppt')];notes=0
    for f,src,pattern in [(doc,WORK/'live-report.docx',r'word/(document|header\d+|footer\d+)\.xml'),(ppt,WORK/'live-deck.pptx',r'ppt/(slides/slide|notesSlides/notesSlide)\d+\.xml')]:
        assert sha(f)==manifest['sha256'][f.name]
        with zipfile.ZipFile(f) as z, zipfile.ZipFile(src) as render_input:
            assert z.testzip() is None; text=[]
            for n in z.namelist():
                if re.fullmatch(pattern,n) or '/media/' in n:assert z.read(n)==render_input.read(n)
                if n.endswith('.xml'):
                    content=' '.join(etree.fromstring(z.read(n)).itertext());text.append(content)
                    if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',n):assert content.strip();notes+=1
            text=' '.join(text);assert not re.search(r'82[.．]64\s*%|77[.．]81\s*%|第\s*\d+\s*组|组长|组员',text);assert '85.33%' in text and '上传' in text
    report,deck=Document(doc),Presentation(ppt);assert len(deck.slides)==notes==20
    rs={shot:{m:read(WORK/f'builtin-{shot}-{m}.json') for m in LABELS.values()} for shot in [1,5]}
    for shot,methods in rs.items():
        ref=methods['regional']; ids=lambda rows:[q['id'] for q in rows]
        for m,r in methods.items():
            assert r['compute']=='live' and r['method']==m and r['seed']==20261124 and r['shots']==shot and r['total']==75
            assert r['correct']==sum(q['predicted_id']==q['target_id'] for q in r['queries']) and r['accuracy']==r['correct']/75
            assert ids(ref['support'])==ids(r['support']) and len(r['support'])==5*shot
            assert ids(ref['queries'])==ids(r['queries']) and len(r['queries'])==75
    body=' '.join(p.text for p in report.paragraphs); s6=deck.slides[5]; visible=' '.join(sh.text for sh in s6.shapes if sh.has_text_frame); notes_text=s6.notes_slide.notes_text_frame.text
    drift=read(WORK.parent/'feature-shift.json'); s3=deck.slides[2]; visible3=' '.join(sh.text for sh in s3.shapes if sh.has_text_frame)
    for k,digits in [('mean_gap_l2',4),('variance_gap_rms',6)]:
        n=f'{drift[k]:.{digits}f}'; assert n in body and n in visible3 and n in s3.notes_slide.notes_text_frame.text
    assert '38,400' in body and '12,000' in body and '类间' in body
    for shot in (1,5):
        t=rs[shot]['full']['calibration_trace'];mu=f"{t['mean_gap_l2']:.4f}";var=f"{t['variance_gap_rms']:.6f}";assert mu in body and var in body and mu in visible and var in notes_text
    assert all(v in body for v in ['2,018,048','2,002,885','2,494,208'])
    slide=[s.text for s in deck.slides[7].shapes if s.has_text_frame];assert len(report.tables[2].rows)==5
    for row in report.tables[2].rows[1:]:
        name,p1,n1,p5,n5=[c.text for c in row.cells];ix=slide.index(name)
        for shot,p,n in [(1,p1,n1),(5,p5,n5)]:
            r=rs[shot][LABELS[name]];assert p==f"{r['accuracy']*100:.2f}%" and n==f"{r['correct']}/75" and slide[ix+(1 if shot==1 else 2)]==p
    assert len(report.tables[3].rows)==12
    for row in report.tables[3].rows[1:]:
        a,b,p1,p5=[c.text for c in row.cells];assert [p1,p5]==[f"{(rs[s][LABELS[a]]['accuracy']-rs[s][LABELS[b]]['accuracy'])*100:+.2f} pp" for s in (1,5)]
    for m,r in rs[5].items():
        u=read(WORK/f'upload-exact-{m}.json');assert u['source']=='upload' and u['compute']=='live' and u['total']==u['labeled_total']==75
        assert r['checkpoint_sha256']==u['checkpoint_sha256'] and u['accuracy']==r['accuracy']
        for k in ('target_id','predicted_id'):
            names=lambda v:[next(c['name'] for c in v['classes'] if c['id']==q[k]) for q in v['queries']];assert names(u)==names(r)
    pages=fitz.open(WORK/'live-report.pdf');assert len(pages)==8
    # Preserve each dotted leader's trailing line break so adjacent section numbers cannot merge (e.g., 1 + 1 = 11).
    toc=normalized(re.sub(r'(\.{2,}[ \t]*\d+)[ \t]*\r?\n',r'\1|',pages[1].get_text()));matched={}
    for p in report.paragraphs:
        if p.style.name!='Heading 1':continue
        h=normalized(p.text)
        if h in ('','目录'):continue
        m=re.search(re.escape(h)+r'\.{2,}(\d+)(?:\||$)',toc);assert m,(h,toc);i=int(m.group(1));assert 1<=i<=len(pages) and h in normalized(pages[i-1].get_text());matched[h]=i
    assert len(matched)>=11
    v={'report_pages':len(pages),'toc_verified':matched,'tables':len(report.tables),'editable_slides':len(deck.slides),'notes_slides':notes,'configurations':13,'primary_score_cells_checked':8,'paired_live_contrasts':11,'matched_uploaded_predictions':13*75,'sha256':manifest['sha256']}
    (WORK/'final-materials-qa.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(v,ensure_ascii=False))

if __name__=='__main__': main()