"""Reusable page renderer for the current course report; DOCX is the PDF source."""
from pathlib import Path
import importlib.util, json, sys, subprocess
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'deliverables/lab4/实验报告'
BASENAME='第33组_实验四_小样本学习与特征校准_实验报告'


def math_symbols(text):
    mapping={'p̃꜀':'p̃_c','p꜀':'p_c','m꜀':'m_c','ν꜀':'ν_c','n꜀':'n_c','s꜀²':'s_c²'}
    for a,b in mapping.items():text=text.replace(a,b)
    return text

def math_eq(doc,key,fallback,helper):
    sub,sup,frac,ss=helper.sub,helper.sup,helper.fraction,helper.sub_sup
    if key=='accuracy':parts=['ā = ',frac('1','E'),sub('∑','e'),sub('a','e'),';   ',sub('CI','95'),' = ā ± 1.96 ',frac(['s(',sub('a','e'),')'],'√E'),',  E = 600']
    elif key=='loss':parts=['L = ',frac('1','2'),'[CE(',sub('f','θ'),'(',sub('a','1'),'(x)), y) + CE(',sub('f','θ'),'(',sub('a','2'),'(x)), y)] + λ',sub('L','align')]
    elif key=='align':parts=[sub('L','align'),' = mean[',sup(['(',sub('μ','1'),'−',sub('μ','2'),')'],'2'),'] + mean[',sup(['(',sub('v','1'),'−',sub('v','2'),')'],'2'),']']
    elif key=='maml':parts=[sub('θ′','τ'),' = θ − α',sub('∇','θ'),sub('L','support'),'(θ);   ',sub('min','θ'),sub('∑','τ'),sub('L','query'),'(',sub('θ′','τ'),')']
    elif key=='mean':parts=[sub('p̃','c'),' = (1−a)',sub('p','c'),' + a',sub('m','c')]
    elif key=='variance':parts=[sub('v̂','c'),' = ',frac(['(',sub('n','c'),'−1)',ss('s','c','2'),' + κ',sub('ν','c')],['(',sub('n','c'),'−1)+κ'])]
    elif key=='blend':parts=[sub('v','c'),' = (1−ρ)',sub('v','shared'),' + ρ max(',sub('v̂','c'),', ',sub('v','floor'),')']
    elif key=='distance':parts=['logit(q,c) = −',frac('1','T'),sub('mean','d'),'[',frac(sup(['(',sub('z','q,d'),'−',sub('p','c,d'),')'],'2'),sub('v','c,d')),']']
    elif key=='prototype':parts=[ss('p','c','(t+1)'),' = ',frac([sub('n','c'),sub('p̃','c'),' + β',sub('∑','q'),sub('w','qc'),sub('z','q')],[sub('n','c'),' + β∑',sub('w','qc')])]
    elif key=='kernel':parts=[sub('K','ij'),' = ',frac('1','81'),sub('∑','a'),sub('∑','b'),'exp[',frac(['cos(',sub('r','ia'),',',sub('r','jb'),')−1'],'0.2'),']']
    elif key=='fusion':parts=[sub('z','i'),' = [√0.8 ',sub('g','i'),',  √0.2 ',sub('ℓ','i'),']']
    else:parts=[fallback]
    p=helper.equation(doc,*parts);p.paragraph_format.keep_with_next=False
    for run in p._p.iter(qn('m:r')):
        style=OxmlElement('m:rPr');plain=OxmlElement('m:sty');plain.set(qn('m:val'),'p');style.append(plain);run.insert(0,style)
    return p


def font(run,size=11,bold=False,face='宋体'):
    run.font.name='Times New Roman';run.font.size=Pt(size);run.font.bold=bold
    pr=run._element.get_or_add_rPr();fonts=pr.rFonts
    if fonts is None:fonts=OxmlElement('w:rFonts');pr.insert(0,fonts)
    for key,value in [('eastAsia',face),('ascii','Times New Roman'),('hAnsi','Times New Roman')]:fonts.set(qn('w:'+key),value)

def para(doc,text,size=11,bold=False,indent=True,after=5):
    p=doc.add_paragraph();p.paragraph_format.line_spacing=1.22;p.paragraph_format.space_after=Pt(after)
    p.paragraph_format.widow_control=True
    if indent:p.paragraph_format.first_line_indent=Pt(size*2)
    font(p.add_run(math_symbols(text)),size,bold)
    return p

def table(doc,headers,rows,widths=None):
    widths=widths or [16.8/len(headers)]*len(headers)
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for column,width in zip(t.columns,widths):column.width=Cm(width)
    borders=OxmlElement('w:tblBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        e=OxmlElement('w:'+edge)
        for k,v in [('val','single'),('sz','4'),('color','C6CCD2')]:e.set(qn('w:'+k),v)
        borders.append(e)
    t._tbl.tblPr.append(borders)
    margins=OxmlElement('w:tblCellMar')
    for side,value in [('top',70),('bottom',70),('left',85),('right',85)]:
        e=OxmlElement('w:'+side);e.set(qn('w:w'),str(value));e.set(qn('w:type'),'dxa');margins.append(e)
    t._tbl.tblPr.append(margins)
    for i,values in enumerate([headers]+rows):
        row=t.rows[0] if i==0 else t.add_row();tr=row._tr.get_or_add_trPr();tr.append(OxmlElement('w:cantSplit'))
        if i==0:tr.append(OxmlElement('w:tblHeader'))
        for j,(cell,value,width) in enumerate(zip(row.cells,values,widths)):
            cell.width=Cm(width);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.12
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 or len(str(value))>26 else WD_ALIGN_PARAGRAPH.CENTER
            font(p.add_run(str(value)),9.2,i==0)
            if i==0:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E9EEF3');cell._tc.get_or_add_tcPr().append(shade)
    return t

def build(pages):
    DEST.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('legacy_word_helpers',Path(__file__).with_name('build_report.py'))
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    doc=Document();section=doc.sections[0]
    section.page_width=Cm(21);section.page_height=Cm(29.7)
    section.top_margin=Cm(2.0);section.bottom_margin=Cm(1.8);section.left_margin=Cm(2.1);section.right_margin=Cm(2.1)
    section.header_distance=Cm(.9);section.footer_distance=Cm(.8)
    normal=doc.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(11)
    normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
    for level,size in [(1,16),(2,12.5)]:
        st=doc.styles['Heading '+str(level)];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.bold=True;st.font.color.rgb=RGBColor.from_string('253347');st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'黑体')
        st.paragraph_format.keep_with_next=True;st.paragraph_format.space_after=Pt(7);st.paragraph_format.space_before=Pt(6)
    header=section.header.paragraphs[0];font(header.add_run('人工智能课程实验四  |  小样本学习与特征校准'),8.5,face='黑体');header.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    font(footer.add_run('第 '),9);field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field);font(footer.add_run(' 页'),9)
    doc.core_properties.title='小样本图像分类中的特征校准与局部匹配'
    doc.core_properties.subject='实验四：ResNet12、MAML、均值方差校准与原型自适应'
    doc.core_properties.author='第33组：梁镇贤、陈宗波、温文辉、陈宇冲、刘亦达'
    markdown=[]
    for page_index,blocks in enumerate(pages):
        if page_index:doc.add_page_break();markdown.append('\n---\n')
        for b in blocks:
            kind=b[0]
            if kind=='title':
                p=para(doc,b[1],21,True,False,12);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;markdown.append('# '+b[1])
            elif kind=='meta':
                p=para(doc,b[1],10.5,False,False,6);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;markdown.append(b[1])
            elif kind in ('h1','h2'):
                doc.add_heading(b[1],level=1 if kind=='h1' else 2);markdown.append(('## ' if kind=='h1' else '### ')+b[1])
            elif kind=='p':para(doc,b[1]);markdown.append(b[1])
            elif kind=='note':para(doc,b[1],9.3,False,False,5);markdown.append(b[1])
            elif kind=='eq':
                math_eq(doc,b[2] if len(b)>2 else '',b[1],helper);markdown.append('    '+b[1])
            elif kind=='table':
                caption,headers,rows=b[1:4];p=para(doc,caption,9.5,True,False,4);p.paragraph_format.keep_with_next=True
                table(doc,headers,rows,b[4] if len(b)>4 else None);para(doc,'',5,False,False,1)
                markdown.extend([caption,'| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',*['| '+' | '.join(str(x).replace('\n','；') for x in row)+' |' for row in rows]])
            elif kind=='image':
                image=DEST/b[1];p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(2);p.paragraph_format.keep_with_next=True
                p.add_run().add_picture(str(image),width=Cm(b[3] if len(b)>3 else 16.5))
                cap=para(doc,b[2],9.3,False,False,6);cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
                markdown.append('!['+b[2]+']('+b[1]+')\n\n'+b[2])
            elif kind=='code':
                for line in b[1].splitlines():
                    p=para(doc,line,9,False,False,1);p.paragraph_format.left_indent=Cm(.15)
                markdown.append(chr(96)*3+'powershell\n'+b[1]+'\n'+chr(96)*3)
            else:raise ValueError(kind)
    docx=DEST/(BASENAME+'.docx');doc.save(docx)
    (DEST/(BASENAME+'.md')).write_bytes(('\n\n'.join(markdown)+'\n').encode('utf-8'))
    subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).with_name('export_report_pdf.py')),str(docx),str(DEST/(BASENAME+'.pdf'))],check=True,timeout=150,creationflags=subprocess.CREATE_NO_WINDOW)
    print(json.dumps({'docx':str(docx),'pdf':str(DEST/(BASENAME+'.pdf')),'planned_pages':len(pages)},ensure_ascii=False))
    return docx
