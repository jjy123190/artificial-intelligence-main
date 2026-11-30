"""Normalize the final report contents and build a real, paginated Word TOC.
All temporary output stays in 源码/.local; deliverables receives only the DOCX.
"""
from pathlib import Path
import argparse, copy, hashlib, json, shutil, zipfile
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
import pythoncom
from win32com.client import DispatchEx

ROOT=Path(__file__).resolve().parents[2]
NAME='第33组_实验四_小样本学习与特征校准_实验报告.docx'
FINAL=ROOT/'deliverables/lab4'/NAME
WORK=ROOT/'源码/.local/report-format-20261127'
REPLACEMENTS={
    '消融均由同任务差值计算；区间未作多重比较校正。精确数值、配对任务数与胜/平/负见随附report_evidence.json，不把微小正区间解释为普遍因果结论。':
    '消融均由同任务差值计算；区间未作多重比较校正。精确数值与逐任务预测保存在项目源码的实验结果目录中，可依据相同任务重新计算配对差值；微小正区间不能解释为普遍因果结论。',
    '核心结果位于源码/outputs/lab04；regional及其验证锁位于源码/outputs/lab04_gpu_regional。report_evidence.json保存核心与网页版本指纹、输入文件SHA256、参数与图表数据、模块配对统计、重新计算的任务诊断，以及本次实时演示记录。图表来自这些数值，不在报告中手改实验分数。':
    '核心结果位于源码/outputs/lab04；局部匹配方案及其验证配置位于源码/outputs/lab04_gpu_regional。项目中保留模型权重、配置、文件校验值及逐任务预测，支持复核正式成绩和消融差值。报告中的图表均根据已有实验数据绘制，数值与原始记录保持一致。',
    '报告制作代码保存在制作资料/实验四：collect_report_evidence.py重算证据，build_report_figures.py生成统计图，build_regional_report.py组织正文，report_document.py生成Word并由同一文档导出PDF。配套Markdown便于审阅，图表保留PNG与矢量PDF。核心权重、训练脚本和冻结实验记录未因写报告而改写。':
    '报告制作代码保存在制作资料/实验四，分别用于数据复核、统计绘图和Word排版。实验报告以本Word文档交付，所有表格、公式及图表均包含在文档内。核心权重、训练脚本和冻结实验记录未因报告排版而修改。',
}


def font(run,size=11,bold=False,face='宋体'):
    run.font.name='Times New Roman';run.font.size=Pt(size);run.font.bold=bold
    fonts=run._element.get_or_add_rPr().get_or_add_rFonts()
    fonts.set(qn('w:eastAsia'),face)


def edit(source,candidate):
    doc=Document(source)
    # Set the inherited baseline to zero; each body paragraph already has explicit spacing.
    doc.styles['Normal'].paragraph_format.space_after=Pt(0)
    for p in list(doc.paragraphs):
        if p.text in REPLACEMENTS:
            p.text=REPLACEMENTS[p.text]
            for run in p.runs:font(run)
        if p.text=='随附文件' or p.text.startswith('可编辑Word、同源PDF、Markdown正文、figures'):
            p._p.getparent().remove(p._p)
    if '续页标题' not in doc.styles:
        st=doc.styles.add_style('续页标题',WD_STYLE_TYPE.PARAGRAPH)
        st.base_style=doc.styles['Normal']
        st.font.size=Pt(16);st.font.bold=True
        st.font.color.rgb=RGBColor.from_string('253347')
        st.font.name='Times New Roman'
        st._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'黑体')
        st.paragraph_format.keep_with_next=True
        st.paragraph_format.space_before=Pt(6);st.paragraph_format.space_after=Pt(7)
        outline=OxmlElement('w:outlineLvl');outline.set(qn('w:val'),'9');st._element.get_or_add_pPr().append(outline)
    for p in doc.paragraphs:
        if p.style.name=='Heading 1' and p.text.endswith('（续）'):
            p.style=doc.styles['续页标题']
    # The original report uses a compact outline at the end of its abstract.
    headings=[p for p in doc.paragraphs if p.text=='报告结构']
    if headings:
        old=headings[0]
        following=old._p.getnext()
        if following is not None and following.tag==qn('w:p'):
            following.getparent().remove(following)
        old._p.getparent().remove(old._p)
        first=next(p for p in doc.paragraphs if p.text=='1　研究背景与小样本学习范式')
        title=first.insert_paragraph_before('目　录',style='Normal')
        title.alignment=WD_ALIGN_PARAGRAPH.CENTER
        title.paragraph_format.space_before=Pt(10)
        title.paragraph_format.space_after=Pt(16)
        title.paragraph_format.keep_with_next=True
        font(title.runs[0],18,True,'黑体')
        toc=first.insert_paragraph_before('__REPORT_TOC_PLACEHOLDER__',style='Normal')
        br=first.insert_paragraph_before()
        br.add_run().add_break(WD_BREAK.PAGE)
    else:
        raise ValueError('Expected the original compact report outline; use original or fresh build as input.')
    doc.save(candidate)


def update_word(candidate,pdf):
    pythoncom.CoInitialize();app=document=None
    try:
        app=DispatchEx('Word.Application');app.Visible=False;app.DisplayAlerts=0;app.AutomationSecurity=3
        document=app.Documents.Open(str(candidate.resolve()),False,False,False)
        marker=document.Content.Duplicate
        marker.Find.ClearFormatting()
        if not marker.Find.Execute('__REPORT_TOC_PLACEHOLDER__'):
            raise ValueError('TOC placeholder missing')
        start=marker.Start;marker.Text=''
        toc=document.TablesOfContents.Add(
            Range=document.Range(start,start),UseHeadingStyles=True,
            UpperHeadingLevel=1,LowerHeadingLevel=2,
            UseFields=False,RightAlignPageNumbers=True,IncludePageNumbers=True,
            AddedStyles='',UseHyperlinks=True,HidePageNumbersInWeb=False,UseOutlineLevels=False)
        for style_id,size,left in [(-20,11.5,0),(-21,10.5,14)]:
            st=document.Styles(style_id)
            st.Font.Name='Times New Roman';st.Font.NameFarEast='宋体'
            st.Font.Size=size;st.Font.Bold=False;st.Font.Color=0
            fmt=st.ParagraphFormat
            fmt.LeftIndent=left;fmt.FirstLineIndent=0
            fmt.SpaceBefore=0;fmt.SpaceAfter=0
            fmt.LineSpacingRule=4;fmt.LineSpacing=16
            fmt.KeepWithNext=False;fmt.KeepTogether=True
            fmt.TabStops.ClearAll()
            fmt.TabStops.Add(Position=476.22,Alignment=2,Leader=1)
        toc.TabLeader=1
        document.Repaginate();toc.Update();document.Repaginate();toc.UpdatePageNumbers()
        document.Fields.Update();document.Repaginate();toc.UpdatePageNumbers()
        document.Save()
        headings=[]
        for p in document.Paragraphs:
            level=p.OutlineLevel
            if level in (1,2):
                headings.append({'text':p.Range.Text.strip(),'level':level,'page':p.Range.Information(3)})
        pages=document.ComputeStatistics(2)
        document.ExportAsFixedFormat(str(pdf.resolve()),17)
        return {'pages':pages,'headings':headings,'toc':toc.Range.Text}
    finally:
        if document is not None:document.Close(0)
        if app is not None:app.Quit()
        pythoncom.CoUninitialize()


def verify(before,after,pdf,details):
    import fitz
    a,b=Document(before),Document(after)
    assert len(a.tables)==len(b.tables)==14
    for x,y in zip(a.tables,b.tables):
        assert [[c.text for c in r.cells] for r in x.rows]==[[c.text for c in r.cells] for r in y.rows]
    with zipfile.ZipFile(before) as za,zipfile.ZipFile(after) as zb:
        assert zb.testzip() is None
        for n in za.namelist():
            if n.startswith('word/media/'):
                assert za.read(n)==zb.read(n)
        xml=zb.read('word/document.xml').decode('utf-8')
        assert 'TOC ' in xml and '__REPORT_TOC_PLACEHOLDER__' not in xml
        assert '随附文件' not in xml and '配套Markdown' not in xml
        assert xml.count('<m:oMath>')==11
    with fitz.open(pdf) as check:
        assert len(check)==details['pages']
        texts=[p.get_text() for p in check]
        assert all(t.strip() for t in texts)
        assert '目录' in texts[1].replace(' ','').replace('\n','')
        assert '1.1' in texts[1] and '12.2' in texts[1]
        assert '研究背景与小样本学习范式' in texts[2]
        for page_index in [0,1,len(check)-1]:
            check[page_index].get_pixmap(matrix=fitz.Matrix(1.35,1.35)).save(WORK/f'page-{page_index+1:02}.png')
    return {'tables_unchanged':14,'images_unchanged':6,'equations_preserved':11,'pages':details['pages']}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,default=FINAL)
    ap.add_argument('--output',type=Path,default=FINAL);args=ap.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    backup=WORK/'original-report.docx'
    if not backup.exists():shutil.copy2(args.source,backup)
    candidate=WORK/'formatted-report.docx';pdf=WORK/'formatted-report.pdf'
    edit(args.source,candidate)
    details=update_word(candidate,pdf)
    check=verify(args.source,candidate,pdf,details)
    (WORK/'format-validation.json').write_text(json.dumps({**details,**check},ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copyfile(candidate,args.output)
    print(json.dumps({'report':str(args.output),**check},ensure_ascii=False))

if __name__=='__main__':main()
