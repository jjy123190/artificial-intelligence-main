"""Validate current report files, linked evidence, values, PDF layout and editable equations."""
from pathlib import Path
import hashlib,json,re,sys,zipfile,xml.etree.ElementTree as ET
import fitz
from docx import Document
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'源码';DEST=ROOT/'deliverables/lab4/实验报告'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_regional_report import pages,BASENAME

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
E=json.loads((DEST/'report_evidence.json').read_bytes())
for name,entry in E['inputs'].items():
    p=SRC/name
    assert p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],name
for name,expected in E['report_source_sha256'].items():assert sha(Path(__file__).with_name(name))==expected,name
word=Document(DEST/(BASENAME+'.docx'));tables=[b for page in pages for b in page if b[0]=='table']
assert len(word.tables)==len(tables)==14
for number,(actual,expected) in enumerate(zip(word.tables,tables,strict=True),1):
    assert [[c.text for c in row.cells] for row in actual.rows]==[expected[2]]+[[str(v) for v in row] for row in expected[3]],number
with zipfile.ZipFile(DEST/(BASENAME+'.docx')) as z:
    assert z.testzip() is None
    xml=ET.fromstring(z.read('word/document.xml'))
    equations=len(xml.findall('.//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath'))
    assert equations==11
    images=len(xml.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/picture}pic'))
    assert images==6
pdf=fitz.open(DEST/(BASENAME+'.pdf'));assert len(pdf)==len(pages)==16
text='\n'.join(page.get_text() for page in pdf)
compact=re.sub(r'\s+','',text)
for token in ('82.64%','74.37%','51.41%','64.50%','45.87%','61.70%','41.88±0.75','54.89±0.72','64/75','BatchNorm2d','GroupNorm','182','2,494,208','20次计时','1-shot与5-shot交替'):
    assert token in compact,token
for token in ('元训练任务为2-shot','TODO','TBD','[待填写]','\ufffd'):
    assert token not in text,token
bounds=[]
for index,page in enumerate(pdf):
    assert len(page.get_text().strip())>150
    for b in page.get_text('dict')['blocks']:
        if b['type']!=0:continue
        x0,y0,x1,y1=b['bbox']
        if x0<0 or y0<0 or x1>page.rect.width+.1 or y1>page.rect.height+.1:bounds.append({'page':index+1,'bbox':b['bbox']})
assert not bounds,bounds
for p in (DEST/'figures').glob('*.png'):
    with Image.open(p) as image:image.verify()
md=(DEST/(BASENAME+'.md')).read_text(encoding='utf-8')
for link in re.findall(r'\]\(([^)]+)\)',md):
    if '://' not in link:assert (DEST/link.split('#')[0]).is_file(),link
assert abs(E['regional_results']['test']['5']['accuracy']-37189/45000)<1e-12
assert abs(E['regional_results']['test']['1']['accuracy']-33467/45000)<1e-12
live=E['live_demo']['runs'];assert len(live)==3
for run in live:
    assert run['total']==75 and run['shots']==5 and run['seed']==20261124
    assert run['artifact_revision']==E['web_revision']
    assert run['correct']==sum(q['predicted_id']==q['target_id'] for q in run['queries'])
    assert [q['id'] for q in run['queries']]==[q['id'] for q in live[0]['queries']]
    assert [q['id'] for q in run['support']]==[q['id'] for q in live[0]['support']]
assert {r['method'] for r in live}=={'baseline','maml','calibrated'}
report={'status':'passed','date':'2026-11-27','pages':len(pdf),'tables':len(tables),'figures':images,'editable_equations':equations,
        'checked_source_files':len(E['inputs']),'all_input_hashes_match':True,'all_report_tables_match_evidence':True,
        'pdf_no_out_of_page_text':True,'pdf_no_blank_pages':True,'docx_zip_valid':True,'real_demo_paired':True,
        'visual_review':'All 16 pages rendered; contact sheets and full-size equations, comparison, ablation, deployment and references reviewed in the authoring session.',
        'model_or_formal_results_modified':False}
(DEST/'validation.json').write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
manifest={p.relative_to(DEST).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='SHA256.json'}
(DEST/'SHA256.json').write_bytes((json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
print(json.dumps({**report,'manifest_files':len(manifest)},ensure_ascii=False))
