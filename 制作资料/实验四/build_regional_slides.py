"""Build editable experiment-4 slides exclusively from the final report and archived results.
Intermediate assets, notes and QA files stay outside deliverables/lab4.
"""
from pathlib import Path
from collections import defaultdict
from io import BytesIO
import base64, hashlib, json, math, zipfile
import numpy as np
from PIL import Image
from docx import Document
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'源码/.local/report-regional-20261127'
WORK=ROOT/'源码/.local/slides-regional-20261127'
ASSETS=WORK/'assets'
REPORT=ROOT/'deliverables/lab4/实验四_小样本学习与特征校准_实验报告.docx'
OUTPUT=ROOT/'deliverables/lab4/实验四_小样本学习与特征校准_汇报.pptx'
BG='F7F8FA';WHITE='FFFFFF';INK='172E40';MUTED='607487';TEAL='087F80';NAVY='132B3D'
BLUE='6A85A1';GOLD='C79A50';RED='B96049';LINE='D6E0E7';PALE='E6F2F1';PALEBLUE='EAF0F5'
FONT='微软雅黑'
SW,SH=13.333333,7.5
PAGES=[];AUDIT={'numeric_sources':{},'report_sha256':hashlib.sha256(REPORT.read_bytes()).hexdigest()}


def col(value):return RGBColor.from_string(value)

def txt(s,value,x,y,w,h,size=20,color=INK,bold=False,align=PP_ALIGN.LEFT,margin=0):
    shape=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=shape.text_frame;tf.clear();tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(margin);tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor=MSO_ANCHOR.TOP
    for i,line in enumerate(str(value).split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align;p.space_before=Pt(0);p.space_after=Pt(3);p.line_spacing=1.12
        r=p.add_run();r.text=line;r.font.name=FONT;r.font.size=Pt(size)
        r.font.bold=bold;r.font.color.rgb=col(color)
        rp=r._r.get_or_add_rPr()
        for tag in ['a:ea','a:latin','a:cs']:
            node=rp.find('{http://schemas.openxmlformats.org/drawingml/2006/main}'+tag.split(':')[1])
            if node is None:node=OxmlElement(tag);rp.append(node)
            node.set('typeface',FONT)
        r.font.language_id=2052
    return shape


def box(s,x,y,w,h,fill=WHITE,stroke=None,radius=False):
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=col(fill)
    if stroke:sh.line.color.rgb=col(stroke);sh.line.width=Pt(.8)
    else:sh.line.fill.background()
    sh._element.spPr.append(OxmlElement('a:effectLst'))
    if radius:sh.adjustments[0]=.08
    return sh


def line(s,x1,y1,x2,y2,color=LINE,width=1):
    sh=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2))
    sh.line.color.rgb=col(color);sh.line.width=Pt(width)
    sh._element.spPr.append(OxmlElement('a:effectLst'));return sh


def dot(s,x,y,r=.055,color=TEAL):
    sh=s.shapes.add_shape(MSO_SHAPE.OVAL,Inches(x-r),Inches(y-r),Inches(2*r),Inches(2*r))
    sh.fill.solid();sh.fill.fore_color.rgb=col(color);sh.line.fill.background();return sh


def chevron(s,x,y,w=.25,h=.3,color=TEAL):
    sh=s.shapes.add_shape(MSO_SHAPE.CHEVRON,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=col(color);sh.line.fill.background();return sh


def pill(s,label,x,y,w,color=TEAL,fill=PALE):
    box(s,x,y,w,.38,fill,radius=True);txt(s,label,x+.11,y+.07,w-.22,.24,11,color,True)


def picture(s,p,x,y,w,h=None):
    iw,ih=Image.open(p).size
    if h is None:h=w*ih/iw
    return s.shapes.add_picture(str(p),Inches(x),Inches(y),width=Inches(w),height=Inches(h))


def number(s,value,label,x,y,w=3.5,color=TEAL,size=42):
    txt(s,value,x,y,w,.86,size,color,True)
    txt(s,label,x,y+.85,w,.5,15,MUTED)


def new(prs,title,kicker,subtitle='',dark=False):
    s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid()
    s.background.fill.fore_color.rgb=col(NAVY if dark else BG)
    fg=WHITE if dark else INK;muted='AFC3D1' if dark else MUTED
    txt(s,kicker,.6,.28,11.7,.25,10.5,'7BCBC5' if dark else TEAL,True)
    txt(s,title,.6,.86,12.1,.7,30,fg,True)
    if subtitle:txt(s,subtitle,.62,1.6,12,.57,14,muted)
    index=len(prs.slides)
    line(s,.6,7.06,12.72,7.06,'365265' if dark else LINE,.6)
    txt(s,'人工智能实验四  ·  mini-ImageNet',.6,7.17,10,.21,9,muted)
    txt(s,f'{index:02d}',12.1,7.14,.6,.25,11,muted,align=PP_ALIGN.RIGHT)
    PAGES.append({'slide':index,'title':title,'notes':'','source':''})
    return s


def notes(s,value,source='实验报告'):
    PAGES[-1]['notes']=value;PAGES[-1]['source']=source
    s.notes_slide.notes_text_frame.text=value+'\n\n数据与内容来源：'+source


def source(s,value,dark=False):
    txt(s,value,.62,6.73,12,.22,9.5,'AFC3D1' if dark else MUTED)


def table(s,headers,rows,x,y,widths,row_h=.53,fs=16,highlight=(),header_h=.43):
    width=sum(widths)
    box(s,x,y,width,header_h,NAVY)
    offset=x
    for i,(h,w) in enumerate(zip(headers,widths)):
        txt(s,h,offset+.13,y+.09,w-.26,header_h-.1,12,WHITE,True)
        offset+=w
    for i,row in enumerate(rows):
        yy=y+header_h+i*row_h
        if i in highlight:box(s,x,yy,width,row_h,PALE)
        elif i%2==0:box(s,x,yy,width,row_h,WHITE)
        line(s,x,yy+row_h,x+width,yy+row_h,LINE,.45)
        off=x
        for j,(cell,w) in enumerate(zip(row,widths)):
            txt(s,cell,off+.13,yy+.12,w-.26,row_h-.12,fs,TEAL if i in highlight else INK,i in highlight or j==0)
            off+=w


def verify_evidence(e,live):
    assert e['regional_audit']['verified']
    for relative,metadata in e['inputs'].items():
        path=ROOT/'源码'/relative
        expected=metadata['sha256'] if isinstance(metadata,dict) else metadata
        if isinstance(expected,str) and len(expected)==64:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,relative
    reference=live['runs'][0]
    for r in live['runs'][1:]:
        assert [x['id'] for x in r['support']]==[x['id'] for x in reference['support']]
        assert [x['id'] for x in r['queries']]==[x['id'] for x in reference['queries']]
        assert r['seed']==reference['seed']==20261124
    AUDIT['verified_input_files']=len(e['inputs'])
    AUDIT['same_live_task']=True


def prepare_assets(live):
    ASSETS.mkdir(parents=True,exist_ok=True)
    run=next(r for r in live['runs'] if r['method']=='calibrated')
    result={}
    for kind in ['support','queries']:
        for i,item in enumerate(run[kind]):
            p=ASSETS/f'{kind}-{i:02}.jpg'
            data=base64.b64decode(item['image'].split(',',1)[1]);p.write_bytes(data)
            result[item['id']]=p
    return run,result


def main():
    e=json.loads((CACHE/'evidence.json').read_bytes())
    live=json.loads((CACHE/'live-evidence.json').read_bytes())
    verify_evidence(e,live)
    run,images=prepare_assets(live)
    core={(r['method'],r['shots']):r for r in e['formal_results']['rows']}
    region={r['shot']:r for r in e['regional_audit']['rows']}
    doc=Document(REPORT)
    tables=[[[c.text for c in row.cells] for row in t.rows] for t in doc.tables]
    assert len(tables)==14
    assert tables[5][1][1].startswith(f"{core['baseline',1]['accuracy']*100:.2f}")
    assert tables[6][-1][2].startswith(f"{region[5]['accuracy']*100:.2f}")
    prs=Presentation();prs.slide_width=Inches(SW);prs.slide_height=Inches(SH)
    prs.core_properties.title='小样本图像分类中的特征校准与局部匹配'
    prs.core_properties.subject='人工智能实验四 · mini-ImageNet实验与Windows CPU部署'
    prs.core_properties.author=''
    prs.core_properties.keywords='ResNet12; MAML; 特征校准; 原型自适应; mini-ImageNet'

    # 01 — opening, actual support imagery and formal mean
    s=new(prs,'小样本图像分类','ARTIFICIAL INTELLIGENCE  /  实验四',dark=True)
    txt(s,'特征校准与局部匹配',.6,1.67,7.0,.7,31,WHITE,True)
    txt(s,'从少量支持样本出发，\n研究统计校准与表征能力的作用。',.64,2.72,6.1,1.2,23,'D3E2EB')
    pill(s,'ResNet12',.65,4.23,1.55,color='A8DFD9',fill='234B58')
    pill(s,'二阶 MAML',2.35,4.23,1.6,color='A8DFD9',fill='234B58')
    pill(s,'mini-ImageNet',4.1,4.23,2.0,color='A8DFD9',fill='234B58')
    line(s,7.35,1.1,7.35,6.55,'365265',1)
    txt(s,f"{region[5]['accuracy']*100:.2f}%",8.02,1.55,4.5,1.1,60,'7BCBC5',True)
    txt(s,'5-way 5-shot · 600任务平均准确率',8.08,2.77,4.5,.65,16,'D3E2EB')
    txt(s,'ResNet12＋局部匹配  /  独立扩展方案',8.08,3.44,4.5,.55,14,'AFC3D1')
    for i,cls in enumerate(run['classes'][:3]):
        sample=next(v for v in run['support'] if v['class_id']==cls['id'])
        picture(s,images[sample['id']],8.1+i*1.48,4.62,1.25,1.25)
        txt(s,cls['name'],8.1+i*1.48,6.02,1.25,.35,13,'D3E2EB',align=PP_ALIGN.CENTER)
    notes(s,'开场先说明小样本的含义：模型已经在基础类别上训练，面对未见类别时仅获得1张或5张支持图像。本次实验完成ResNet12、MAML、均值方差校准、原型更新及本机CPU部署。右侧82.64%是局部匹配扩展在600个5-shot固定任务上的均值，与后面核心校准的受控结果分别报告。画面样本来自已归档的真实演示任务。建议用时30秒。','报告摘要；表7；冻结regional测试结果；演示支持集')

    # 02 — framing and paradigms
    s=new(prs,'少量标注带来两类误差','01  /  研究问题','医疗影像、工业缺陷、小众物种是应用动机；本实验在 mini-ImageNet 上验证。')
    box(s,.65,2.42,5.83,2.05,WHITE)
    box(s,6.83,2.42,5.83,2.05,WHITE)
    txt(s,'表征偏移',.88,2.64,5.2,.5,23,INK,True)
    txt(s,'基础类的判别方向，\n未必适合未见类别。',.9,3.33,5.1,.95,20,MUTED)
    txt(s,'统计估计不稳定',7.06,2.64,5.2,.5,23,INK,True)
    txt(s,'少量样本影响类中心；\n1-shot 无法直接估计类内方差。',7.08,3.33,5.1,.95,20,MUTED)
    for i,(a,b) in enumerate([('监督表征','Baseline：冻结编码器＋原型'),('优化式元学习','MAML：学习可快速适应的初始化'),('统计迁移与转导','借用基础统计，联合无标签查询')]):
        x=.72+i*4.17
        txt(s,a,x,5.0,3.85,.45,19,TEAL,True)
        txt(s,b,x,5.66,3.77,.7,16,INK)
    source(s,'相关背景：ProtoNet [1]、MAML [2]、分布校准 [3]、TPN [4]；引用编号见末页。')
    notes(s,'报告梳理了监督表征、元学习、统计迁移和转导推理。这里把问题拆成基础类到新类的表征差异，以及少样本统计量的波动。训练视图对齐针对表示一致性，基础统计迁移和原型更新针对任务内估计。现实场景只作为研究动机，尚无临床或工业专用数据验证。建议用时45秒。','报告第1章；表1')

    # 03 — exact episode and class split
    s=new(prs,'用同一批任务比较方法','02  /  数据与协议','类别隔离、样本ID配对和固定任务共同确定评分口径。')
    for i,(v,label) in enumerate([('64','训练类别  ·  38,400张'),('16','验证类别  ·  9,600张'),('20','测试类别  ·  12,000张')]):
        number(s,v,label,.75+i*4.2,2.34,w=3.8,size=44)
    line(s,.72,3.91,12.6,3.91)
    txt(s,'5-way 任务示例',.74,4.17,4.6,.4,20,INK,True)
    for i,cls in enumerate(run['classes']):
        item=next(v for v in run['support'] if v['class_id']==cls['id'])
        picture(s,images[item['id']],.78+i*1.15,4.87,.92,.92)
        label=cls['name'].replace('阿拉斯加雪橇犬','雪橇犬').replace('金毛寻回犬','金毛犬')
        txt(s,label,.72+i*1.15,5.96,1.06,.33,11.5,MUTED,align=PP_ALIGN.CENTER)
    txt(s,'每类 1 / 5 张支持图像',7.16,4.17,5.5,.5,22,TEAL,True)
    txt(s,'每类15张查询图像 → 每任务75次预测\n每种shot评估600任务 → 45,000次预测',7.16,4.98,5.45,1.05,17,INK)
    source(s,'支持标签参与分类；查询标签仅在预测后评分。45,000为预测次数，包含跨任务重复图像。')
    notes(s,'mini-ImageNet按64、16、20个互斥类别划分。训练类学习权重与基础统计，验证类选择配置，测试类进行固定任务评估。每个任务5类，每类15张query，因此75次预测。1-shot和5-shot分别600任务，各方法共享support与query ID。图中为真实演示任务的五个类别，仅用于说明任务结构。区间来自任务抽样，不覆盖重新训练的随机波动。建议用时45秒。','报告第2章、表2；演示支持集')

    # 04 — core backbone and objective
    s=new(prs,'用 ResNet12 学习基础表征','03  /  主干与训练','核心对照使用四个残差块，每块3层卷积；通道 [8,16,32,64]。')
    stages=[('84×84','RGB输入'),('Block 1','8通道'),('Block 2','16通道'),('Block 3','32通道'),('Block 4','64通道'),('64维','全局表征')]
    for i,(a,b) in enumerate(stages):
        x=.67+i*2.12
        box(s,x,2.5,1.78,1.05,PALE if i in [1,2,3,4] else WHITE,LINE)
        txt(s,a,x+.12,2.66,1.54,.35,17,TEAL if i in [1,2,3,4] else INK,True,PP_ALIGN.CENTER)
        txt(s,b,x+.12,3.08,1.54,.27,12,MUTED,align=PP_ALIGN.CENTER)
        if i<5:chevron(s,x+1.85,2.91,.17,.2)
    box(s,.68,4.04,7.61,1.93,WHITE)
    txt(s,'L = ½ (CE₁ + CE₂) + λ L_align',.96,4.31,7.0,.53,25,INK,True)
    txt(s,'L_align：两种增强视图的均值差＋方差差\nBaseline：λ=0；对齐分支：λ=0.5',.98,5.07,7.0,.7,16,MUTED)
    number(s,'130,160','参数（含64类训练头）',8.92,4.0,w=3.5,size=35)
    txt(s,'GroupNorm(4)\n共享暖启动后，配对训练各3轮',8.96,5.34,3.65,.69,14,INK)
    source(s,'训练增强视图对齐只约束训练表示的一致性，不能据此声称真实跨域偏移已消除。')
    notes(s,'ResNet12由四个残差块组成，每块三层卷积。核心对照采用64维输出和GroupNorm，参数数目含训练头为130160。先监督暖启动40轮，验证选第39轮；随后Baseline与aligned共享同一权重、样本顺序和增强，分别训练3轮，仅改变对齐系数。交叉熵负责类别判别，对齐项约束增强视图的均值和方差。建议用时50秒。','报告第3章、表3；formal_results.model与训练记录')

    # 05 — calibration method
    s=new(prs,'校准支持统计，再更新类别原型','04  /  方法设计','冻结特征提取器；支持标签与无标签查询共同形成任务级决策。')
    blocks=[('01','均值收缩','向相近基础类统计收缩','p̃ = (1−a)p + a m'),('02','方差收缩','支持方差与基础先验融合','v̂ = [(n−1)s² + κν] / (n−1+κ)'),('03','原型自适应','按软分配权重更新中心','p⁺ = [n p̃ + β Σwz] / [n + β Σw]')]
    for i,(n,title,body,formula) in enumerate(blocks):
        x=.68+i*4.22
        box(s,x,2.45,3.93,2.67,WHITE)
        txt(s,n,x+.2,2.66,.7,.55,27,TEAL,True)
        txt(s,title,x+.2,3.4,3.5,.43,21,INK,True)
        txt(s,body,x+.2,4.04,3.52,.4,14,MUTED)
        txt(s,formula,x+.2,4.55,3.55,.4,13.5,TEAL,True)
    box(s,.7,5.52,12, .69,PALE)
    txt(s,'1-shot：a=0.10 / ρ=0.40    ·    5-shot：a=0.05 / ρ=0.10    ·    β=0.15 / 更新4次',.92,5.72,11.6,.31,15,TEAL,True)
    source(s,'完整方案采用均衡转导：使用整批无标签query，并假设各类query数量相等。')
    notes(s,'先用基础类统计帮助估计新类中心，再把少样本方差与基础方差先验融合。1-shot支持集自身不能可靠估计方差，先验提供收缩目标。随后根据无标签query的软分配进行4次原型更新。完整方案启用均衡转导，利用每类query数量相等这一先验。该信息条件要与Baseline和MAML的归纳预测分开解释。公式是方法的简化展示，完整定义和参数见报告第4章。建议用时55秒。','报告第4章、表4；calibration_config')

    # 06 — MAML implementation, explicit budget
    s=new(prs,'MAML 学习可快速适应的初始化','05  /  元学习对照','实现全网络二阶 MAML；测试时仅使用支持集标签更新参数。')
    box(s,.69,2.45,7.44,3.8,WHITE)
    txt(s,'初始化 θ',1.02,2.85,2.7,.6,26,INK,True)
    txt(s,'θ′ = θ − α∇L_support',1.02,3.84,6.64,.57,29,TEAL,True)
    txt(s,'外循环：根据 query 损失优化初始化',1.04,4.89,6.5,.5,19,INK)
    txt(s,'元训练保留二阶梯度  ·  create_graph=True',1.04,5.62,6.4,.33,13,MUTED)
    for y,a,b in [(2.6,'4,000','元训练任务 / meta-batch 4'),(3.9,'1步','元训练内循环'),(5.2,'5步','测试支持集适应')]:
        number(s,a,b,8.85,y,w=3.7,size=34)
    source(s,'MAML有额外元训练预算；本次结果不代表该范式的普遍能力上限。')
    notes(s,'MAML采用与核心对照相同通道配置的ResNet12，从Baseline编码器初始化并重设五类头。元训练4000任务，meta-batch为4，1-shot与5-shot交替；内循环1步，外循环保留二阶梯度。测试时仅用支持标签适应5步，1-shot学习率0.025，5-shot为0.05。query预测不参与测试适应。建议用时40秒。','报告3.2；maml_training.json与maml_adaptation')

    # 07 — paired formal scores, editable bars and CI
    s=new(prs,'64维骨干：基础校准方法对比','06  /  基础校准对照 · 64维骨干','本页为64维基础校准；网站256维局部匹配方案的5-shot为82.64%，见第10页。')
    labels=[('baseline','Baseline',BLUE),('maml','MAML',GOLD),('full','均值方差校准＋原型',TEAL)]
    for shot,x in [(1,.73),(5,7.0)]:
        txt(s,f'{shot}-shot',x,2.36,5.5,.43,23,INK,True)
        barx=x+1.95;scale=3.1/100
        for i,(method,label,color) in enumerate(labels):
            y=3.25+i*.79;row=core[method,shot];a=row['accuracy']*100;ci=row['ci95']*100
            txt(s,label,x,y-.02,1.85,.56,13.5,INK,method=='full')
            box(s,barx,y+.02,3.1,.31,PALEBLUE)
            box(s,barx,y+.02,a*scale,.31,color)
            lo=barx+(a-ci)*scale;hi=barx+(a+ci)*scale
            line(s,lo,y+.175,hi,y+.175,INK,1.3)
            line(s,lo,y+.09,lo,y+.26,INK,1.1);line(s,hi,y+.09,hi,y+.26,INK,1.1)
            txt(s,f'{a:.2f}%',barx+3.23,y-.03,.95,.38,16,color,True)
        gain=100*(core['full',shot]['accuracy']-core['baseline',shot]['accuracy'])
        txt(s,f'+{gain:.2f} 个百分点',x,5.85,5.0,.52,27,TEAL,True)
    source(s,'Baseline与MAML为归纳；完整校准使用无标签query与均衡先验。表6保留信息条件说明。')
    notes(s,'Baseline在1-shot和5-shot为45.87%、61.70%；MAML为41.88%、54.89%；完整校准为51.41%、64.50%。核心校准相对Baseline提高5.54和2.81个百分点。这里的误差线表示任务均值不确定性，不是所有任务的分数范围。完整方案是转导方式，信息条件强于Baseline和MAML，需要结合下一页消融判断模块贡献。建议用时45秒。','报告表6；formal_results.rows')

    # 08 — ablation, direct values derived from frozen rows
    s=new(prs,'64维骨干：基础校准模块消融','07  /  基础校准消融 · 64维骨干','消融均基于64维骨干；64.50%属于本组完整校准，网站局部匹配方案另见第9—11页。')
    select=[('baseline','Baseline'),('alignment_only','仅分布对齐'),('mean_only','均值校准'),('mean_variance','均值＋方差'),('prototype_only','原型更新＋均衡'),('full','完整基础校准'),('unbalanced_full','基础校准去均衡')]
    rows=[[label,*[f"{core[key,shot]['accuracy']*100:.2f}%" for shot in [1,5]]] for key,label in select]
    table(s,['配置','1-shot','5-shot'],rows,.7,2.38,[3.65,1.35,1.35],.48,14,highlight=(5,))
    txt(s,'对齐项',7.75,2.59,4.8,.4,21,INK,True)
    txt(s,'移除对齐后，基础校准的\n两种shot均值保持不变。',7.77,3.12,4.8,.83,17,MUTED)
    txt(s,'方差项',7.75,4.21,4.8,.4,21,INK,True)
    txt(s,'相对均值校准的配对区间跨零，\n尚未确认其独立增益。',7.77,4.74,4.8,.83,17,MUTED)
    source(s,'逐任务配对统计；区间未作多重比较校正。原型更新＋均衡为组合项，不能把整项提升只归因于原型。')
    notes(s,'消融表表明，仅分布对齐几乎没有准确率增益。均值校准有小幅改善，但再加入方差后增益的配对区间跨零。完整方案去掉对齐，两个shot的均值仍相同。原型更新与均衡组合的改善较明显，而去掉均衡先验后分数下降。这说明必须诚实报告负结果，也说明组合项不能用于证明其中单一模块的全部贡献。建议用时55秒。','报告表8与第7章；formal_results.rows')

    # 09 — separate regional branch, real image and region grid
    s=new(prs,'网站方案：256维ResNet12＋局部匹配','08  /  网站推理方案 · 256维骨干','独立训练256维ResNet12，结合空间统计、多视图与局部匹配；仅使用基础64类训练。')
    item=next(v for v in run['support'] if v['class_id']==run['classes'][1]['id'])
    picture(s,images[item['id']],.75,2.64,2.36,2.36)
    for k in [1,2]:
        line(s,.75+2.36*k/3,2.64,.75+2.36*k/3,5.0,WHITE,2)
        line(s,.75,2.64+2.36*k/3,3.11,2.64+2.36*k/3,WHITE,2)
    txt(s,'3×3 局部区域示意',.73,5.22,2.45,.44,16,MUTED,align=PP_ALIGN.CENTER)
    chevron(s,3.44,3.6,.34,.44)
    box(s,4.11,2.61,3.67,1.27,WHITE)
    txt(s,'全局＋空间统计',4.35,2.82,3.2,.4,21,INK,True)
    txt(s,'多裁剪 / 翻转 / 归一化',4.35,3.37,3.2,.3,14,MUTED)
    box(s,4.11,4.17,3.67,1.27,WHITE)
    txt(s,'图像区域相似核',4.35,4.38,3.2,.4,21,TEAL,True)
    txt(s,'核温度0.2  ·  核权重0.2',4.35,4.92,3.2,.3,14,MUTED)
    chevron(s,8.05,3.6,.34,.44)
    box(s,8.72,2.61,3.84,2.83,PALE)
    txt(s,'多起点原型',9.0,2.95,3.3,.48,23,TEAL,True)
    txt(s,'1-shot：best\n5-shot：average\n均衡容量分配输出类别',9.02,3.78,3.25,1.15,17,INK)
    txt(s,'约249万参数，骨干与空间头共同计入。',.77,6.0,11.9,.44,20,INK,True)
    source(s,'图中样本来自真实支持集；区域网格用于解释匹配结构，不是注意力或可解释性热图。')
    notes(s,'局部匹配方案独立训练，通道为32、64、128、256，采用BatchNorm，包含空间统计头，合计2494208参数。训练仅使用mini-ImageNet基础类，没有加载ImageNet或DINOv2外部预训练权重。它把全局和局部表示组合，采用多视图和多起点任务求解；1-shot选best，5-shot做average，最后进行均衡容量分配。图上3×3网格仅为方法示意，并非热图。建议用时50秒。','报告第5章、表3与表5；regional模型与锁定配置')

    # 10 — regional formal results, not claimed as matched backbone ablation
    s=new(prs,'网站方案：5-shot平均准确率82.64%','09  /  网站方案正式结果 · 256维骨干','ResNet12＋局部匹配：每种shot 600任务均值；单次网页任务得分会波动。',dark=True)
    for shot,x in [(1,.85),(5,6.96)]:
        r=region[shot]
        txt(s,f'{shot}-shot',x,2.43,5.5,.43,23,'D3E2EB',True)
        txt(s,f"{r['accuracy']*100:.2f}%",x,3.19,5.5,1.04,55,'7BCBC5',True)
        txt(s,f"95% CI  ± {r['ci95']*100:.2f} 个百分点",x+.03,4.46,5.5,.42,18,'D3E2EB')
    line(s,.87,5.32,12.45,5.32,'365265',1)
    txt(s,'比较边界',.87,5.71,2.0,.4,20,WHITE,True)
    txt(s,'容量、归一化、训练预算与64维核心对照不同。\n这些成绩体现整套方案的表现，单个区域核的贡献需另做同权重消融。',3.05,5.67,9.25,.78,18,'D3E2EB')
    source(s,'来源：regional固定测试；未使用外部预训练。',dark=True)
    notes(s,'独立扩展的1-shot为74.37%加减1.22个百分点，5-shot为82.64%加减0.63个百分点。它与64维对照共享固定测试任务，但骨干容量、归一化、训练阶段和推理流程均不同，因此不能把大幅提升只归因于局部核或均值方差校准。整套方案性能与模块因果增益分开回答。建议用时40秒。','报告表7；regional_audit.rows与冻结test_predictions')

    # 11 — region-kernel paired increments from report, preserving negative results
    s=new(prs,'同一权重消融：区域核带来小幅增量','10  /  模块贡献复核','对照保持图像增强权重不变，仅比较是否加入区域核。')
    table(s,tables[9][0],tables[9][1:],.72,2.56,[5.1,3.5,3.3],.72,20,highlight=(2,),header_h=.48)
    txt(s,'单位：百分点；数值为配对均值差 ± 95%区间半宽',.76,5.48,11.8,.4,16,MUTED)
    txt(s,'验证与复核中仍存在跨零区间，增益依赖任务与设置。',.76,6.08,11.8,.43,21,TEAL,True)
    source(s,'复核从同一验证类别重抽任务；不能视为跨类别的独立外部验证。')
    notes(s,'固定验证中区域核增量为1-shot加0.26、5-shot加0.03个百分点；同验证类重抽样复核为减0.09和加0.10。固定测试增量为加0.44和加0.46。许多区间跨零，表明局部核的稳定独立收益仍有限。高准确率来自整体表征与推理流程，不应夸大核本身。这是老师追问“你们创新点提升多少”时需要说明的边界。建议用时50秒。','报告表10；验证锁、confirmation与同权重测试配对统计')

    # 12 — all tasks distribution, editable histogram
    s=new(prs,'82.64% 是均值，单次任务仍会波动','11  /  任务分布','以下展示局部匹配方案全部600个5-shot测试任务。')
    scores=np.load(CACHE/'scores.npz')['5']*100
    hist,edges=np.histogram(scores,bins=np.arange(50,105,5))
    x0,y0,cw,ch=.93,5.78,7.55,2.73
    ymax=int(math.ceil(max(hist)/50)*50)
    for tick in range(0,ymax+1,50):
        yy=y0-ch*tick/ymax
        line(s,x0,yy,x0+cw,yy,LINE,.6)
        txt(s,str(tick),.58,yy-.13,.27,.23,10,MUTED,align=PP_ALIGN.RIGHT)
    for i,count in enumerate(hist):
        width=cw/len(hist);height=ch*int(count)/ymax
        box(s,x0+i*width+.04,y0-height,width-.08,max(height,.012),TEAL if edges[i]>=80 else BLUE)
        if count:txt(s,str(count),x0+i*width-.015,y0-height-.3,width+.03,.23,11,MUTED,align=PP_ALIGN.CENTER)
    for v in range(50,101,10):
        xx=x0+(v-50)/50*cw
        txt(s,str(v),xx-.3,5.96,.6,.27,11,MUTED,align=PP_ALIGN.CENTER)
    txt(s,'任务数',.85,2.53,1.2,.3,12,MUTED)
    txt(s,'任务准确率（%）',3.69,6.36,3.0,.3,13,MUTED,align=PP_ALIGN.CENTER)
    diag=e['diagnostics']['5']
    number(s,f"{diag['under_80']}/600",'任务准确率低于80%',9.22,2.76,3.5,size=36)
    txt(s,f"P05 / P95\n{diag['quantiles']['p05']*100:.2f}% / {diag['quantiles']['p95']*100:.2f}%",9.26,4.55,3.45,1.0,20,INK,True)
    txt(s,'支持样本和类别组合\n会影响任务难度。',9.26,5.91,3.45,.66,15,MUTED)
    source(s,'数据：冻结逐任务预测重算；展示全部任务，无高分筛选。')
    notes(s,'网站跑一次并不必然显示82.64%。正式均值由600个任务计算；5-shot任务中有182个低于80%，中位数84%，P05是68%，P95是93.33%。最差任务54.67%，最好100%。抽到不同支持样本和类别组合，就会出现不同难度。网站同时展示本次分数与正式均值，用来避免误解。建议用时45秒。','报告第9章、表11；scores.npz与diagnostics')

    # 13 — actual errors, no causal overclaim
    s=new(prs,'保留误判样本，观察结果的局限','12  /  错误分析','示例取自种子20261124的真实5-shot演示，按记录顺序选取前三个误判。')
    mistakes=[q for q in run['queries'] if q['target_id']!=q['predicted_id']][:3]
    names={c['id']:c['name'] for c in run['classes']}
    for i,q in enumerate(mistakes):
        x=.8+i*4.19
        picture(s,images[q['id']],x+.62,2.54,2.55,2.55)
        truth=names[q['target_id']].replace('阿拉斯加雪橇犬','雪橇犬').replace('金毛寻回犬','金毛犬')
        pred=names[q['predicted_id']].replace('阿拉斯加雪橇犬','雪橇犬').replace('金毛寻回犬','金毛犬')
        txt(s,f'真实：{truth}',x+.12,5.35,3.52,.39,18,INK,True,PP_ALIGN.CENTER)
        txt(s,f'预测：{pred}',x+.12,5.91,3.52,.39,18,RED,True,PP_ALIGN.CENTER)
    source(s,'样本仅作错误描述；相似形状、背景等可能相关，但这些例子不能证明具体错误成因。')
    notes(s,'这里不只展示正确样本，而是取同一演示任务按记录顺序出现的前三个误判。可用来讨论细粒度外观、背景及支持样本代表性。不能仅凭几张图断言模型关注了哪一块，也不能把二维投影当作真实分类边界。正式类别层面分析见报告，其召回率按该类别全部查询出现次数计算。建议用时30秒。','live-evidence.json中queries；报告第9章')

    # 14 — real deployment screenshot plus operational flow
    s=new(prs,'Windows 本机 CPU 完成真实推理','13  /  系统部署','FastAPI 服务＋React 网页；支持任务设置、样本查看、同任务方法比较。')
    picture(s,CACHE/'live-website.png',.73,2.25,6.0,4.5)
    for i,(title,body) in enumerate([('选择任务','5-way / 1-shot或5-shot / 固定种子'),('执行推理','读取已有权重，计算特征与类别决策'),('查看结果','展示准确率、错误样本及方法差异')]):
        yy=2.55+i*1.18
        txt(s,f'0{i+1}',7.28,yy,.64,.43,21,TEAL,True)
        txt(s,title,8.12,yy,4.4,.39,20,INK,True)
        txt(s,body,8.13,yy+.56,4.4,.57,15,MUTED)
    txt(s,'终端：Windows 11  ·  CPU  ·  2线程',7.3,6.31,5.3,.34,14,TEAL,True)
    notes(s,'部署端是Windows 11本机CPU，FastAPI提供推理，React展示任务与结果。图片为真实页面截图，包含固定种子、支持样本、准确率与耗时。若现场演示，可使用5-shot、种子20261124，选择ResNet12加局部匹配并运行；局部匹配在CPU上较慢，应预留等待时间。系统没有手机、ARM、NPU实测，不将本机结果描述为这些平台上的性能。建议用时40秒。','报告第10章、图6；2026-11-27网页实拍')

    # 15 — actual latency, keeping benchmark scopes separate
    s=new(prs,'精度提升伴随更高的 CPU 计算开销','14  /  演示与效率','同一演示任务：5-shot，seed=20261124，支持图像与查询图像ID一致。')
    table(s,tables[11][0],tables[11][1:],.73,2.48,[4.9,2.15,2.0,2.85],.68,19,highlight=(2,),header_h=.47)
    box(s,.75,5.37,11.85,.89,PALE)
    txt(s,'本次85.3%为单任务结果；47.717秒为一次编码＋分类测量。',.98,5.65,11.4,.42,21,TEAL,True)
    source(s,'未包含首次权重加载、HTTP传输及页面渲染。regional尚无与旧方案同轮的20次重复CPU基准。')
    notes(s,'三种方法共享同一任务，Baseline正确51/75，用时0.501秒；MAML正确41/75，用时1.611秒；局部匹配正确64/75，用时47.717秒。这里全部是一次实测，仅含编码与分类，未含首次权重加载、传输及页面渲染。不能将47.717秒与报告里的旧20次中位数基准直接比较成统计结论。正式均值82.64%和本次85.3%的含义不同。建议用时45秒。','报告表12与10.2；live-evidence.json')

    # 16 — limitations matched to actions
    s=new(prs,'下一步围绕可推广性与运行效率','15  /  局限与研究方向','把本次未覆盖的条件转化为后续实验问题。')
    points=[('单训练轨迹','多随机种子独立重训练，估计训练波动'),('公开测试集反复使用','增加隔离保留集与跨域数据验证'),('均衡查询先验','评估不均衡任务及无均衡约束推理'),('局部匹配CPU开销','研究视图裁剪、缓存与蒸馏后的精度代价')]
    for i,(a,b) in enumerate(points):
        y=2.45+i*.94
        txt(s,f'{i+1:02d}',.78,y,.7,.45,23,TEAL,True)
        txt(s,a,1.7,y,3.75,.5,20,INK,True)
        chevron(s,5.62,y+.1,.22,.27)
        txt(s,b,6.22,y+.03,6.1,.59,19,MUTED)
        if i<3:line(s,.79,y+.73,12.56,y+.73,LINE,.6)
    source(s,'上述项目属于后续研究；本次汇报基于已有模型与冻结实验记录，没有新增训练。')
    notes(s,'目前仅有每条训练谱系的一次执行轨迹，任务置信区间不包含训练随机性。公开测试结果曾用于研究过程反馈，因此不称为一次完全盲测。均衡query假设可能不适合真实业务。效率方面，需要按统一硬件、加载边界和重复次数测量，再研究减少多视图或蒸馏的代价。医疗与工业迁移也需专门验证。建议用时45秒。','报告第11章')

    # 17 — conclusion and discussion
    s=new(prs,'结论：校准有效，贡献需要分开解释','16  /  结论',dark=True)
    conclusions=[('已实现','ResNet12、二阶MAML、CE＋分布对齐、\n均值方差校准、原型更新与CPU部署。'),('已验证','核心校准：51.41% / 64.50%；\n独立局部匹配：74.37% / 82.64%。'),('需保留','对齐与方差的独立收益有限，\n均衡先验、训练差异和计算开销影响解释。')]
    for i,(a,b) in enumerate(conclusions):
        y=2.36+i*1.19
        txt(s,a,.84,y,2.0,.5,24,'7BCBC5',True)
        txt(s,b,3.0,y-.02,9.42,.9,22,WHITE)
    txt(s,'谢谢，欢迎提问',.87,6.2,11.8,.49,23,'AFC3D1')
    notes(s,'最后强调三点。第一，课程要求涉及的核心方法、对照、消融和本机部署已实现。第二，核心校准和独立局部匹配分别给出可追溯的正式成绩。第三，贡献解释必须保留负结果、公平比较边界和转导信息假设。老师若追问为什么网站不是固定80%以上，可回到任务分布页；追问区域核贡献，可回到同权重消融页。建议用时30秒。','报告结论与表6、表7、表10')

    # 18 — compact references, all already present in the report
    s=new(prs,'参考文献与结果出处','附页  /  答辩备查','文献解释方法背景；展示分数均来自本项目归档记录。')
    refs=[
        ('[1]','Snell J, Swersky K, Zemel R. Prototypical Networks for Few-shot Learning. NeurIPS, 2017.'),
        ('[2]','Finn C, Abbeel P, Levine S. Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. ICML, 2017.'),
        ('[3]','Yang S, Liu L, Xu M. Free Lunch for Few-shot Learning: Distribution Calibration. ICLR, 2021.'),
        ('[4]','Liu Y, et al. Learning to Propagate Labels: Transductive Propagation Network for Few-shot Learning. ICLR, 2019.'),
        ('[5]','Tian Y, et al. Rethinking Few-Shot Image Classification: a Good Embedding Is All You Need? arXiv:2003.11539.'),
        ('[6]','He K, et al. Deep Residual Learning for Image Recognition. CVPR, 2016.'),
    ]
    for i,(n,r) in enumerate(refs):
        yy=2.37+i*.57
        txt(s,n,.79,yy,.55,.35,14,TEAL,True)
        txt(s,r,1.42,yy,11.0,.45,13.5,INK)
    line(s,.79,5.99,12.55,5.99,LINE)
    txt(s,'结果：源码/outputs/lab04；源码/outputs/lab04_gpu_regional\n对应最终Word报告；训练、配置与逐任务预测保留在项目中。',.81,6.21,11.75,.57,13,MUTED)
    notes(s,'此页用于答辩追溯，不需要逐条朗读。文献编号在PPT内部重新排列，与报告的编号不同但条目对应。所有实验数值取自本项目记录，不引用文献精度充当自己的结果。图中方法示意为可编辑形状，真实样本与网站截图分别来自已保存的HTTP结果和浏览器实拍。','最终Word报告参考文献；项目实验输出目录')

    assert len(prs.slides)==18
    problems=[]
    for i,s in enumerate(prs.slides,1):
        for sh in s.shapes:
            if sh.left<0 or sh.top<0 or sh.left+sh.width>prs.slide_width+Inches(.01) or sh.top+sh.height>prs.slide_height+Inches(.01):
                problems.append((i,sh.name,'outside slide'))
        assert s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip()
    assert not problems,problems
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    prs.save(OUTPUT)
    with zipfile.ZipFile(OUTPUT) as z:assert z.testzip() is None
    AUDIT.update({'slides':len(prs.slides),'shape_bounds':'passed','all_slides_have_speaker_notes':True,
                  'editable_text_shapes':sum(sh.has_text_frame for s in prs.slides for sh in s.shapes),
                  'output_sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
                  'core_results':[{k:r[k] for k in ['method','shots','accuracy','ci95']} for r in core.values() if r['method'] in ['baseline','maml','full']],
                  'regional_results':list(region.values())})
    (WORK/'slide-manifest.json').write_text(json.dumps({'audit':AUDIT,'slides':PAGES},ensure_ascii=False,indent=2),encoding='utf-8')
    (WORK/'讲解提纲.md').write_text('# 实验四汇报讲解提纲\n\n'+'\n\n'.join(f"## {p['slide']:02d} {p['title']}\n\n{p['notes']}\n\n来源：{p['source']}" for p in PAGES),encoding='utf-8')
    print(json.dumps({'pptx':str(OUTPUT),'slides':len(prs.slides),'editable_text_shapes':AUDIT['editable_text_shapes'],'verified_input_files':AUDIT['verified_input_files']},ensure_ascii=False))

if __name__=='__main__':main()
