from pathlib import Path
import json
from PIL import Image,ImageOps,ImageDraw
import fitz,pythoncom
from win32com.client import DispatchEx
from live_workspace import MATERIALS as work
dest=work/'render';dest.mkdir(exist_ok=True)
pythoncom.CoInitialize();app=DispatchEx('PowerPoint.Application');prs=None
try:
 prs=app.Presentations.Open(str((work/'live-deck.pptx').resolve()),True,False,False)
 prs.Export(str(dest),'PNG',1600,900)
finally:
 if prs is not None:prs.Close()
 app.Quit();pythoncom.CoUninitialize()
pdf=fitz.open(work/'live-report.pdf');pages=[]
for i,page in enumerate(pdf):
 path=dest/f'report-{i+1:02}.png';page.get_pixmap(matrix=fitz.Matrix(1,1)).save(path);pages.append(str(path))
slides=sorted([p for p in dest.glob('*.PNG') if 'report' not in p.name],key=lambda p:int(''.join(c for c in p.stem if c.isdigit())))
if not slides:slides=sorted([p for p in dest.glob('*.png') if 'report' not in p.name],key=lambda p:int(''.join(c for c in p.stem if c.isdigit())))
for name,files,w,h,cols in [('slide-contact.jpg',slides,400,225,4),('report-contact.jpg',[Path(p) for p in pages],240,340,4)]:
 rows=(len(files)+cols-1)//cols;sheet=Image.new('RGB',(cols*w,rows*(h+25)),'#ddd');draw=ImageDraw.Draw(sheet)
 for i,p in enumerate(files):
  im=Image.open(p).convert('RGB');im.thumbnail((w,h));x=(i%cols)*w;y=(i//cols)*(h+25);sheet.paste(im,(x,y+25));draw.text((x+5,y+5),str(i+1),fill='black')
 sheet.save(work/name,quality=90)
print(json.dumps({'slides':len(slides),'report_pages':len(pdf),'pdf_text':len(''.join(p.get_text() for p in pdf))}))
