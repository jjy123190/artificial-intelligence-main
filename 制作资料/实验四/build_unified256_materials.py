"""Final report and editable slides from verified matched-256 results and real CPU runs."""
from pathlib import Path
from io import BytesIO
import base64,copy,hashlib,importlib.util,json,re,shutil,sys,zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from docx import Document
from docx.shared import Pt,Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from pptx import Presentation
from pptx.util import Inches
import build_regional_slides as design
import report_document as word
from build_256_deliverables import set_text
from finalize_regional_report import update_word
ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'源码'
BUNDLE=SOURCE/'outputs/lab04_unified256';WORK=SOURCE/'.local/unified256-materials-20261128';ASSETS=WORK/'assets'
DEST=ROOT/'deliverables/lab4';BASE='第33组_实验四_小样本学习与特征校准'
DOCX=DEST/(BASE+'_实验报告.docx');PPT=DEST/(BASE+'_汇报.pptx')
LABELS={'baseline':'普通监督Baseline','maml':'二阶MAML','full':'均值方差校准＋原型更新','no_alignment':'去分布对齐','no_mean':'去均值校准','no_variance':'去方差校准','no_update':'去原型更新','no_balance':'去均衡约束','full_flip':'完整＋双视图','full_local':'完整＋局部匹配','full_flip_local':'完整＋双视图＋局部匹配','maml_no_adapt':'MAML不适应支持集'}
MAIN=['baseline','maml','full'];ABL=['full','no_alignment','no_mean','no_variance','no_update','no_balance'];EXT=['full','full_flip','full_local','full_flip_local']
def read(p):return json.loads(Path(p).read_bytes())
def save(p,v):Path(p).write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def percent(v):return f'{v*100:.2f}'
def stat(r):return f"{percent(r['accuracy'])} ± {percent(r['ci95'])}"
def pair(r):return f"{r['mean']*100:+.3f} ± {r['ci95']*100:.3f}"
def collect():
    WORK.mkdir(parents=True,exist_ok=True);ASSETS.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(SOURCE))
    from experiments.lab04.unified256_audit import audit
    verified=audit(BUNDLE,SOURCE/'outputs/lab04')
    r=read(BUNDLE/'results.json');live=read(SOURCE/'.local/sync-20261128/browser/live.json')
    for p in [DOCX,PPT]:
        backup=WORK/('input-'+sha(p)[:12]+p.suffix)
        if not backup.exists():shutil.copy2(p,backup)
    scores={};diagnostics={}
    for name in r['methods']:
        scores[name]={}
        for shot in ['1','5']:
            rows=[json.loads(line) for line in (BUNDLE/f'test_{name}_{shot}shot.jsonl').read_text().splitlines()]
            a=np.array([x['accuracy'] for x in rows]);assert abs(a.mean()-r['methods'][name][shot]['accuracy'])<1e-12
            scores[name][shot]=a.tolist()
    for shot in ['1','5']:
        a=np.array(scores['full'][shot]);diagnostics[shot]={'p05':float(np.quantile(a,.05)),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'min':float(a.min()),'max':float(a.max()),'under80':int((a<.8).sum())}
    chosen=next(x for x in live if x['method']=='full')
    for kind in ['support','queries']:
        for i,x in enumerate(chosen[kind]):(ASSETS/f'{kind}-{i:02}.jpg').write_bytes(base64.b64decode(x['image'].split(',',1)[1]))
    # Real browser region (unmodified rendering) and actual task samples.
    browser=SOURCE/'.local/sync-20261128/browser'
    im=Image.open(browser/'live-result.png');im.crop((0,0,im.width,min(im.height,430))).save(ASSETS/'live-result.png')
    shutil.copy2(browser/'evaluation.png',ASSETS/'evaluation.png')
    e={'result':r,'training':read(BUNDLE/'training_plan.json'),'lock':read(BUNDLE/'validation_lock.json'),'plan':read(BUNDLE/'evaluation_plan.json'),'audit':verified,'live':live,'chosen':chosen,'scores':scores,'diagnostics':diagnostics,'cpu_sample':read(SOURCE/'.local/sync-20261128/cpu-replay-sample.json'),'input_hashes':{DOCX.name:sha(DOCX),PPT.name:sha(PPT)},'source_commit':'1c16bdd','bundle_hashes':{p.name:sha(p) for p in BUNDLE.iterdir() if p.is_file()}}
    save(WORK/'evidence.json',e);return e

def figures(e):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    f=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':f.get_name(),'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    r=e['result']['methods'];colors=['#6A85A1','#C79A50','#087F80']
    fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained');x=np.arange(2)
    for i,name in enumerate(MAIN):
        v=[r[name][s]['accuracy']*100 for s in ['1','5']];ci=[r[name][s]['ci95']*100 for s in ['1','5']]
        b=ax.bar(x+(i-1)*.24,v,.23,yerr=ci,capsize=3,color=colors[i],label=LABELS[name]);ax.bar_label(b,labels=[f'{n:.2f}' for n in v],padding=4)
    ax.set_ylim(0,100);ax.set_xticks(x,['1-shot','5-shot']);ax.set_ylabel('准确率（%）');ax.legend(ncol=3,loc='upper left',fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(ASSETS/'main-results.png',dpi=200);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout='constrained',sharey=True)
    for ax,shot in zip(axs,['1','5']):
        names=ABL[1:];v=[e['result']['paired']['full_minus_'+n][shot]['mean']*100 for n in names];ci=[e['result']['paired']['full_minus_'+n][shot]['ci95']*100 for n in names]
        ax.errorbar(v,np.arange(5),xerr=ci,fmt='o',capsize=3,color='#087F80');ax.axvline(0,color='#607487',linestyle='--',lw=1);ax.set_yticks(np.arange(5),[LABELS[n].replace('去','') for n in names]);ax.invert_yaxis();ax.set_title(shot+'-shot');ax.set_xlabel('完整 − 去模块（百分点）');ax.grid(axis='x',alpha=.15)
    fig.savefig(ASSETS/'ablation-pairs.png',dpi=200);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.2),layout='constrained',sharey=True)
    for ax,shot in zip(axs,['1','5']):
        a=np.array(e['scores']['full'][shot])*100;ax.hist(a,bins=np.arange(20,105,5),color='#087F80',edgecolor='white');ax.axvline(a.mean(),color='#B96049',linestyle='--',label=f'均值{a.mean():.2f}%');ax.set_title(shot+'-shot');ax.legend(fontsize=9);ax.set_xlabel('任务准确率（%）')
    axs[0].set_ylabel('任务数');fig.savefig(ASSETS/'task-distribution.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.4),layout='constrained')
    for name,color in [('ce','#6A85A1'),('da','#087F80')]:
        h=read(BUNDLE/(name+'_history.json'));ax.plot([v['epoch'] for v in h],[v['ce'] for v in h],label='纯CE' if name=='ce' else 'CE＋对齐',color=color,lw=2)
    ax.axvline(8,color='#C79A50',linestyle='--',label='第8轮后分叉');ax.set_xlabel('训练轮次');ax.set_ylabel('训练交叉熵');ax.legend();ax.grid(alpha=.15);fig.savefig(ASSETS/'training.png',dpi=200);plt.close(fig)


def report(e):
    doc=Document(DOCX);refs=[p.text for p in doc.paragraphs if re.match(r'^\[[1-8]\]',p.text)]
    for node in list(doc._element.body):
        if node.tag!=qn('w:sectPr'):doc._element.body.remove(node)
    doc.styles['Normal'].paragraph_format.space_after=Pt(0)
    doc.core_properties.title='统一256维ResNet12的小样本学习与特征校准'
    doc.core_properties.subject='实验四：Baseline、二阶MAML、均值方差校准、原型自适应与消融'
    spec=importlib.util.spec_from_file_location('math_helpers',Path(__file__).with_name('build_report.py'));helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    sub,sup,frac=helper.sub,helper.sup,helper.fraction
    ti=0;fi=0
    def p(text):return word.para(doc,text)
    def note(text):return word.para(doc,text,9.4,False,False,6)
    def h(text,level=1):return doc.add_heading(text,level=level)
    def page():doc.add_page_break()
    def eq(*parts):
        pp=helper.equation(doc,*parts);pp.paragraph_format.keep_with_next=False;return pp
    def table(caption,headers,rows,widths):
        nonlocal ti;ti+=1
        pp=word.para(doc,f'表{ti}　{caption}',9.5,True,False,4);pp.paragraph_format.keep_with_next=True
        word.table(doc,headers,rows,widths);word.para(doc,'',4,False,False,0)
    def image(file,caption,width=16.5):
        nonlocal fi;fi+=1
        pp=doc.add_paragraph();pp.alignment=WD_ALIGN_PARAGRAPH.CENTER;pp.paragraph_format.keep_with_next=True;pp.paragraph_format.space_after=Pt(2)
        pp.add_run().add_picture(str(ASSETS/file),width=Cm(width));pp=note(f'图{fi}　{caption}');pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=e['result']['methods'];paired=e['result']['paired'];rule=e['lock']['rule'];diag=e['diagnostics']
    title=word.para(doc,'统一256维ResNet12的小样本学习\n与特征均值方差校准',20,True,False,12);title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for text in ['人工智能课程 · 实验四','第33组　软件工程5班','组长：梁镇贤　组员：陈宗波、温文辉、陈宇冲、刘亦达','报告日期：2026年11月28日']:
        pp=word.para(doc,text,10.5,False,False,6);pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
    h('摘要')
    p('针对标注昂贵的新类别分类问题，本实验统一使用输出256维的ResNet12，在mini-ImageNet上比较普通监督Baseline、全参数二阶MAML以及均值方差校准与原型自适应方案。主干通道为[32,64,128,256]，所有主方法以单视图84×84图像评测；纯交叉熵与交叉熵加分布对齐分支共享初始化、样本顺序、增强和优化预算。训练仅使用基础64类，验证16类、测试20类互不重叠，不使用外部预训练权重。')
    p('每种方法在5-way 1-shot和5-shot条件下分别评估600个固定任务，每类15张查询图像。Baseline准确率为56.36%／73.18%，MAML为49.86%／62.86%，完整校准为67.69%／77.81%。完整方案相对Baseline提高11.33／4.64个百分点，但两者的查询信息条件不同，不能将总增益全部归因于训练对齐。真实去模块消融显示，原型更新和均衡约束具有较明显贡献；分布对齐、均值与方差校准的独立配对区间均跨零，本轮未确认其稳定增益。')
    p('在相同对齐权重上额外开展双视图与局部匹配的2×2对照，组合配置达到68.39%／78.84%，作为扩展结果单独报告。系统已在Windows本机CPU部署，网页展示课程三方法结果并提供多方案真实推理。独立审计重算12种配置共108万次查询预测，验证汇总、任务身份与配对统计；CPU抽查1800个预测与GPU记录有2处差异，部署分数与正式GPU成绩分开披露。')
    p('本报告覆盖小样本范式、CNN特征偏移、训练目标、均值方差校准、原型更新、方法对比、模块消融及端侧演示，并保留负结果。研究局限包括单训练轨迹、MAML预算差异、转导均衡假设和公开基准重复使用；提出多种子重训、不均衡任务和跨域验证等后续方向。')
    note('关键词：小样本学习；ResNet12；MAML；分布对齐；均值方差校准；原型自适应；消融实验')
    page();pp=word.para(doc,'目　录',18,True,False,16);pp.alignment=WD_ALIGN_PARAGRAPH.CENTER;doc.add_paragraph('__REPORT_TOC_PLACEHOLDER__');page()
    h('1　研究背景与小样本学习范式')
    h('1.1　研究动机与特征偏移',2)
    p('医疗影像、工业缺陷及小众物种的样本标注需要专业知识，部分新类别难以获得大规模数据。少量支持样本条件下，传统深度分类网络可能产生过拟合：有限图像中的背景、姿态或偶然纹理被当作判别线索。基础类别学习的特征方向也未必适合未见类别，从而发生表征分布偏移。实验以这些需求作为动机，使用mini-ImageNet验证方法，不宣称已完成医疗或工业业务验证。')
    p('小样本指测试任务只有每类1或5张支持图像，不意味着训练网络只看过这些图片。基础64类用于学习可迁移的表征，新类支持标签用于建立或适应分类器。支持样本均值存在抽样偏差，1-shot无法独立估计类内方差，因此本实验从训练类迁移统计先验，并使用未标注查询改善任务内原型。')
    h('1.2　相关范式与实验设计',2)
    table('学习范式与本实验实现',['范式','思路','本实验对应'],[
        ['监督表征／度量学习','先学习表示，再用支持集构建类别原型','纯CE ResNet12＋余弦最近原型Baseline[1,2,6]'],
        ['优化式元学习','学习能通过少量梯度更新适应新任务的初始化','全参数二阶MAML及不适应对照[3]'],
        ['统计迁移','借用基础类均值与方差缓解少样本估计不稳','近邻基础类先验、均值收缩、方差收缩[4]'],
        ['转导推理','联合利用同任务的无标签查询结构','原型自适应与均衡软分配[5]'],
    ],[3.5,5.6,7.7])
    p('训练对齐约束增强视图的特征矩，任务校准调整新类原型和距离度量，两者分别作用于训练与推理阶段。参考文献提供背景，本项目不直接复用论文精度，也未完整复现分布校准论文中的高斯补样流程。通过同骨干对照和去模块消融检验作用范围，避免仅凭方法名称判断优劣。')
    page();h('2　数据、任务与公平比较条件')
    table('mini-ImageNet划分与评测协议',['项目','设置'],[
        ['训练／验证／测试','64／16／20个互斥类别；每类600张图像'],['训练数据','38,400张基础类图；验证9,600张；测试12,000张'],['测试输入','84×84 RGB单视图；像素归一化采用固定均值与标准差'],['任务规模','5-way；每类1或5张support，15张query；每任务75次预测'],['正式测试','每种shot 600个固定任务，各45,000次预测'],['配对条件','相同任务编号、support ID、query顺序与评分真值'],['标签边界','测试query标签仅在预测结束后评分，不传入分类器'],['查询信息','Baseline／MAML为归纳；完整校准使用无标签query和均衡先验'],
    ],[4.4,12.4])
    h('2.1　准确率与配对置信区间',2)
    p('准确率是600个任务正确率的算术平均。各任务均含75个query，因此也等于正确总数除以45,000；45,000代表预测出现次数，不是不同图片数量。置信区间采用任务层面正态近似：')
    eq('ā = ',frac('1','600'),sub('∑','e'),sub('a','e'),';   ',sub('CI','95'),' = ā ± 1.96 ',frac('s(a)','√600'))
    p('模块比较先计算同任务差值，再对差值求均值与区间，不能以两个独立准确率区间相减代替。准确率以%表示，差值与区间半宽以百分点表示。区间描述任务抽样，不覆盖重新训练的随机性；多项探索性比较未做多重比较校正。')
    h('2.2　选型与训练预算边界',2)
    p('纯CE与对齐分支采用匹配训练，MAML另有384个基础类元任务。校准配置在每种shot600个验证任务上选择，MAML检查点在每种shot60个验证任务上选择。全部测试使用同一批固定任务，但方法的信息条件和训练预算不完全相同，因此不宣称等算力比较。公开测试任务此前多轮使用，结果不属于全新盲测。')
    page();h('3　ResNet12主干与匹配训练')
    h('3.1　结构、参数与初始化',2)
    p('四个残差块各含三层3×3卷积与投影短接，通道为[32,64,128,256]，采用BatchNorm2d、LeakyReLU与最大池化，最终全局池化输出256维。所有主方法采用相同编码器结构。教师未规定“轻量”的参数上限，本报告公开实际参数及部署测量，不另设阈值。')
    table('网络与训练设置',['项目','Baseline／对齐分支','MAML'],[
        ['输出与归一化','256维；BatchNorm','同结构；适应时冻结BN运行统计'],['含训练分类头参数','2,018,048（64类头）','2,002,885（5类头）'],['初始化','随机种子20261128；共享前8轮','纯CE第20轮编码器＋新5类头'],['训练预算','各20轮等效；每轮300步','另加6×64元任务，192次外更新'],
    ],[4.0,6.4,6.4])
    h('3.2　CE与分布对齐的受控训练',2)
    p('前8轮为共享纯CE暖启动，第8轮后复制相同权重及AdamW状态，两分支分别续训12轮。每批16类×8张原图，另选32张独立增强，两支对完全相同的160个视图计算CE。标签平滑0.05、权重衰减0.025，输入尺寸按阶段为48／64／80；学习率、样本顺序与增强随机数均匹配。纯CE的对齐系数为0，对齐支为0.75，不加入元任务辅助损失。')
    eq('L = ',sub('L','CE'),' + λ ',sub('L','align'),';  λ ∈ {0, 0.75}')
    eq(sub('L','align'),' = mean[',sup(['(',sub('μ','1'),'−',sub('μ','2'),')'],'2'),'] + mean[',sup(['(',sub('v','1'),'−',sub('v','2'),')'],'2'),']')
    note('对齐统计使用L2归一化特征乘√256；训练小批次的均值与总体方差仅来自基础类图像。两分支都固定取第20轮，不按各自测试成绩挑选。')
    image('training.png','CE训练曲线与第8轮分叉位置；曲线来自归档训练日志。',14.7)
    page();h('4　二阶MAML与支持集适应')
    h('4.1　元训练实现',2)
    p('MAML从纯CE第20轮编码器与BN缓冲区热启动，重新初始化5类线性头。仅使用基础训练类，1-shot与5-shot交替采样，每类5张训练query且与support不重合。元训练6轮，每轮64任务；每2任务累积一次外循环更新，共384任务、192次更新。训练输入64×64，使用fp32并允许TF32。')
    eq(sub('θ′','τ'),' = θ − 0.06 ',sub('∇','θ'),sub('L','support'),'(θ);   ',sub('min','θ'),sub('∑','τ'),sub('L','query'),'(',sub('θ′','τ'),')')
    p('内循环为1步SGD，作用于全部可训练参数，包括卷积、BN仿射参数和分类头；create_graph=True保留精确二阶梯度。外循环为AdamW，权重衰减0.01，梯度范数裁剪5。BN在支持与query上均使用基础训练运行统计，避免任务之间传递批统计；BN仿射参数仍参与适应。')
    h('4.2　验证选型与任务隔离',2)
    table('MAML检查点验证选择',['检查点','1-shot正确数','5-shot正确数','合计／9,000'],[[str(x['epoch'])+'轮',str(x['correct_by_shot']['1']),str(x['correct_by_shot']['5']),str(x['total'])] for x in e['lock']['meta_validation']],[3.3,4.3,4.3,4.9])
    p('预先只比较第3和第6轮，每种shot使用前60个固定验证任务；按两种shot正确总数选第6轮。正式测试每个任务都从同一初始化重新开始，仅用支持标签适应1步、学习率0.06，再对query预测，不保留前一任务的更新。训练query标签用于外循环，这是基础类元训练目标，不同于测试query仅评分。')
    table('MAML适应与不适应对照（%）',['条件','1-shot','5-shot'],[[LABELS[n],stat(r[n]['1']),stat(r[n]['5'])] for n in ['maml_no_adapt','maml']],[8,4.4,4.4])
    p('支持集适应相对不适应提高30.35／42.76个百分点，说明模型确实通过任务更新改善预测；但最终成绩仍低于监督Baseline。本轮MAML只有384个额外元任务，不能由此断言MAML范式普遍无效。')
    page();h('5　均值方差校准与原型自适应')
    h('5.1　基础统计与均值收缩',2)
    p('分别使用CE和对齐编码器提取全部基础训练图像特征，先L2归一化，再减训练特征中心并归一化，保存64个基础类别的均值和逐维方差。Baseline也保留共同的训练中心化，仅以支持余弦原型预测。完整方案根据支持原型选择3个近邻基础类，使用其统计量构造先验。')
    eq(sub('p̃','c'),' = norm[(1−α)',sub('p','c'),' + α',sub('μ','prior,c'),'];  α = 0.10')
    h('5.2　方差收缩与距离',2)
    p('近邻先验方差包含类内方差和近邻类均值之间的离散。支持残差平方和与4个先验自由度融合，再按0.20向逐维先验靠近，其余0.80使用基础类共享标量方差。逐维下限为基础方差均值的0.1倍，最小值1e−6。1-shot的支持类内自由度为零，由先验提供方差信息。')
    eq(sub('v̂','c'),' = ',frac([sub('∑','s:y=c'),sup(['(',sub('z','s'),'−',sub('p','c'),')'],'2'),' + 4',sub('v','prior,c')],['(',sub('n','c'),'−1)+4']))
    eq(sub('v','c'),' = 0.8 ',sub('v','shared'),' + 0.2 max(',sub('v̂','c'),',',sub('v','floor'),')')
    eq('logit(q,c) = −',frac('1','0.12'),sub('mean','d'),'[',frac(sup(['(',sub('z','q,d'),'−',sub('p','c,d'),')'],'2'),sub('v','c,d')),']')
    h('5.3　原型更新与均衡的独立开关',2)
    p('查询软分配由当前距离计算；完整方案以0.5权重引入无标签查询加权和，并以初始支持原型作锚，迭代8次。均衡开关独立控制每次及最后一次分配中的40轮Sinkhorn归一化：')
    eq(sup(sub('p','c'),'(t+1)'),' = norm[',sub('n','c'),sub('p̃','c'),' + 0.5 ',sub('∑','q'),sup(sub('w','qc'),'(t)'),sub('z','q'),']')
    p('均衡约束控制类别软质量，最终采用argmax，并不强制硬标签各类恰好15张。去原型更新时仍进行最后的均衡分配；去均衡时改为逐query softmax，但保留原型迭代。这样将两个机制分别消融，避免将组合贡献全部归给某一项。')
    page();h('6　统一256维三方法正式结果')
    table('三方法固定测试准确率（%，均值±95%区间半宽）',['方法','1-shot','5-shot','信息条件'],[[LABELS[n],stat(r[n]['1']),stat(r[n]['5']),'转导＋均衡先验' if n=='full' else '归纳；支持标签'] for n in MAIN],[6.0,3.3,3.3,4.2])
    image('main-results.png','同一组固定任务的主方法对比；每种shot600任务。')
    p('完整校准1-shot正确30,462/45,000，5-shot正确35,016/45,000，准确率为67.69%和77.81%。相对Baseline的配对增量为11.33和4.64个百分点；1-shot区间为10.56至12.10，5-shot为4.28至5.00个百分点。')
    p('该差异包含训练、统计校准、原型更新和均衡转导的组合，同时完整方案能利用无标签query，Baseline和MAML不能。因而总增益不能直接解释为均值方差模块或对齐项的独立效果。对齐与纯CE是匹配训练，MAML另有元训练预算，三方法比较不代表训练算力完全相等。')
    p('以往82.64%的局部匹配模型使用不同训练历程、空间投影、局部核和多起点原型，不属于本轮完整方法或等预算消融。本报告统一以此次匹配实验为主，不用历史最高分替换新实测结果。')
    page();h('7　逐模块消融与配对贡献分析')
    table('真实去模块实验（%）',['配置','1-shot','5-shot'],[[LABELS[n],stat(r[n]['1']),stat(r[n]['5'])] for n in ABL],[8.0,4.4,4.4])
    table('完整减去模块：配对均值差±95%半宽（百分点）',['去掉的模块','1-shot','5-shot'],[[LABELS[n],pair(paired['full_minus_'+n]['1']),pair(paired['full_minus_'+n]['5'])] for n in ABL[1:]],[8.0,4.4,4.4])
    image('ablation-pairs.png','按同任务差值估计模块贡献；跨零区间不确认稳定增益。',14.4)
    note('去对齐使用独立CE权重及对应训练先验；其他消融保持DA权重和同一验证规则，只关闭指定步骤。去均值仅取消支持原型收缩，共同的训练中心化仍保留。')
    page();h('8　验证选型、扩展与负结果')
    h('8.1　校准规则锁定',2)
    table('预设校准候选与验证正确总数',['均值权重','方差融合','温度','正确总数／90,000'],[[str(config['mean_weight']),str(config['variance_blend']),str(config['temperature']),str(record['total'])] for config,record in zip(e['plan']['rules'],e['lock']['calibration_validation'])],[3.3,3.3,3.3,6.9])
    p('三组配置均在每种shot600个固定验证任务上比较，两种shot合计正确数最大者为第0组，锁定均值0.10、方差融合0.20、温度0.12。两种shot及所有消融共用该规则，不在测试上重选，也不逐消融单独调参。')
    h('8.2　同DA权重上的2×2扩展',2)
    table('水平翻转与局部匹配对照（%）',['配置','1-shot','5-shot'],[[LABELS[n],stat(r[n]['1']),stat(r[n]['5'])] for n in EXT],[8.0,4.4,4.4])
    p('双视图对原图及水平翻转的全局池化特征求平均，并重新拟合该视图的训练先验；局部匹配取第3残差块3×3池化块，对查询与支持图计算对称最佳块余弦匹配，按支持类别聚合、标准化后以0.15加入全局校准logits。组合配置先对齐翻转的空间位置再平均。全部扩展复用DA权重，不另行训练。')
    p('双视图＋局部匹配为68.39%／78.84%，相对单视图完整校准增加0.69／1.03个百分点。扩展在预设完整方案之外报告，局部匹配也不是此前历史方案的区域核，不能用两者名称相似推断实现等同。')
    h('8.3　负结果及解释',2)
    p('对齐相对去对齐仅多答对16／6次查询，其配对区间跨零；均值和方差的独立区间也跨零。本轮没有充分证据声称三者分别产生稳定增益。原型更新与均衡约束的差异较明显，但均衡条件依赖本实验任务设计。保留这些负结果有助于判断方法适用条件，不以“每项都提升”作为实验完成的标准。')
    page();h('9　任务波动与误判分析')
    image('task-distribution.png','完整校准全部600任务／shot的分数分布。')
    table('完整校准任务分布（%）',['shot','P05','中位数','P95','最低／最高','低于80%'],[[s,percent(diag[s]['p05']),percent(diag[s]['median']),percent(diag[s]['p95']),percent(diag[s]['min'])+'／'+percent(diag[s]['max']),str(diag[s]['under80'])+'/600'] for s in ['1','5']],[1.4,2.2,2.4,2.2,4.3,4.3])
    p('任务难度随类别组合和支持样本变化。77.81%是完整校准的5-shot任务均值，并不保证每个任务达到该数值。P05与P95描述任务分布，而准确率表中的区间描述均值估计，两者不能混用。网站把单次预测、正确数和正式均值并列展示，避免把一次较高或较低成绩当作整体性能。')
    p('错误分析使用真实推理中的误判样本和全部任务的冻结记录，不只挑选正确图像。相似外观、背景和支持样本代表性可能影响结果，但少量可视化不能证明模型的错误成因。类分数是分类流程输出，未独立校准为真实正确概率；目前不据分数高低给出医疗或工业决策承诺。')
    p('MAML额外保存同权重0步适应对照及首层卷积、分类头改变量，用于区分真正的支持集梯度更新与固定分类。消融记录保留每个任务的75个预测和输入顺序指纹，可以定位某一图片的预测，而不只依赖汇总表。')
    page();h('10　Windows CPU部署与真实演示')
    h('10.1　系统与本机实测',2)
    p('FastAPI加载本地权重和先验，React提供图像分类、模型说明和模型对比。网站默认局部匹配模型均值82.64%，与完整校准77.81%具有独立流程。页面保留12个配置，完整校准作为三方法与消融参照，原API可运行该参照；支持与查询图片由固定种子采样，query真值只在预测后评分。')
    image('live-result.png','2026年11月28日三方法部署记录；图表对应当时实测任务。',16.4)
    table('同一5-shot演示任务，seed=20261128',['方法','正确／总数','本次准确率','本次编码＋分类(s)'],[[LABELS[v['method']],f"{v['correct']}/{v['total']}",f"{v['accuracy']*100:.1f}%",f"{v['latency_ms']/1000:.3f}"] for v in e['live']],[6.2,3.0,3.4,4.2])
    p('上述耗时是单次CPU测量，含图像编码与任务分类，不含首次模型加载、HTTP传输与网页渲染，不能作为多次中位数或P95基准。系统部署在Windows 11本地终端，不依赖云端推理；手机、ARM、NPU未实测。正式训练与评测环境为RTX 4050和PyTorch 2.7.1+cu118，本机部署为PyTorch 2.10.0+cpu。')
    h('10.2　跨设备复现范围',2)
    p('独立审计在本地重算全部14,400任务、108万次GPU归档预测；提交记录另包含GPU全量重放一致性。CPU部署抽查12种配置×2种shot的第0号固定任务，共1,800个预测，其中1,798个一致。两处差异分别来自5-shot去对齐和去均衡配置。适配器同时断言展示分数的argmax与原冻结预测函数一致；跨设备与数值环境的具体差异尚未逐层定位，因此不声称CPU与GPU全量逐张相同。正式GPU成绩和CPU现场结果分开保留。')
    page();h('11　局限性、要求核对与结论')
    h('11.1　方法适用范围',2)
    p('每个训练分支只执行一条随机轨迹，任务区间未涵盖重新训练波动。完整校准利用整批无标签query及均衡软质量先验，信息条件强于逐张归纳预测；真实业务类别比例未知时需重新验证。MAML只追加384个元任务，且与监督分支预算不同，不能据一次较低精度概括其普遍性能。公开测试任务有历史使用，也不满足全新保留集的严格独立性。')
    table('教师给定要求与本轮证据',['要求','对应内容与证据'],[
        ['梳理学习范式、分析CNN特征偏移','第1章：背景、过拟合、表征迁移及小样本统计问题'],['轻量ResNet12主干','第3章：四残差块、256维、BN、参数量与实际开销'],['CE＋分布对齐','匹配CE／DA训练、日志与样本增强指纹，真实去对齐权重'],['均值方差校准＋原型自适应','第5章：训练类先验、均值方差公式、8次原型迭代'],['Baseline、MAML、校准比较','第6章：同骨干和任务的三方法结果；第4章二阶MAML'],['消融、策略优劣与局限','第7—9章：五项独立消融、配对区间、扩展与负结果'],['相关端侧部署','第10章：Windows CPU真实网页推理与本机记录'],
    ],[5.5,11.3])
    h('11.2　结论与后续研究',2)
    p('本轮已补齐统一256维的Baseline、二阶MAML、均值方差校准和原型更新，以及真实去对齐、去均值、去方差、去更新、去均衡的实验。完整方案为67.69%／77.81%，同权重扩展为68.39%／78.84%。较明显的增益来自原型更新和均衡约束；对齐、均值、方差的独立收益仍不确定。应继续研究多种子重训、扩大MAML元训练预算、不均衡任务、独立保留集、跨域数据和部署加速。')
    page();h('12　复现、文件与辅助说明')
    p('本轮实验对应Git提交1c16bdd，权重与记录位于源码/outputs/lab04_unified256。数据划分和固定任务继续引用源码/outputs/lab04中的数据清单与continued任务文件；引用该任务目录不代表沿用旧模型成绩。报告由结果JSON、逐任务预测、验证锁及本机HTTP推理记录生成。')
    table('可复现文件与用途',['内容','项目位置或文件'],[
        ['三种权重','lab04_unified256/ce.pt、da.pt、maml.pt'],['训练计划和日志','training_plan.json、ce_history.json、da_history.json、maml_history.json'],['校准先验和规则锁','priors.npz、evaluation_plan.json、validation_lock.json'],['逐任务预测','test_<方法>_<shot>shot.jsonl；每个文件600行'],['审计与全量GPU重放','audit.json、replay_audit.json；本机另存独立核验'],['核心实现','unified256_train.py、unified256_methods.py、unified256_eval.py'],['本地部署','backend/lab_four_product.py；完整校准由lab_four_unified.py部署'],
    ],[4.3,12.5])
    h('12.1　检查与运行',2)
    note('在源码目录执行：')
    for text in ['python -B -X utf8 -m experiments.lab04.unified256_audit','python -B -X utf8 -m unittest tests.test_lab04_unified256 tests.test_lab04_unified_web -v','双击 experiments/lab04/打开网站.cmd，进入实验四现场推理。']:
        word.para(doc,text,9,False,False,5)
    p('标准库审计即可核对所有归档预测、配置指纹、验证选型和配对统计，无需训练。CPU抽查需要本地mini-ImageNet图像；完整GPU重放与重新训练命令见UNIFIED256.md。本次接收更新后未重新训练，保留权重和原始预测文件不变。报告与PPT作为最终交付，预览图、核验数据及备份存放在源码/.local。')
    h('12.2　AI辅助与署名',2)
    p('本项目使用AI辅助代码检查、结果核验、网站适配及报告排版。训练成绩来自队员实际执行的GPU实验，CPU演示来自真实本机推理，不由语言模型生成。组员名单依据项目已有记录列出，本报告不虚构个人分工。')
    page();h('参考文献')
    for text in refs:word.para(doc,text,9.4,False,False,6)
    h('引用边界',2)
    p('参考文献用于说明算法背景和研究范式，不将论文公开精度作为本项目结果。MAML实现保留全网络二阶梯度；分布校准和转导传播借鉴其思想，不声称完整复现所有论文流程。本文实验分数均来自本项目固定任务记录。')
    used={x.get(qn('r:embed')) for x in doc._element.iter() if x.get(qn('r:embed'))}
    for rid,rel in list(doc.part.rels.items()):
        if rel.reltype.endswith('/image') and rid not in used:doc.part.drop_rel(rid)
    candidate=WORK/'report.docx';doc.save(candidate);layout=update_word(candidate,WORK/'report.pdf')
    layout.update({'tables':ti,'figures':fi});save(WORK/'layout.json',layout);return candidate


def deck(e):
    import math
    prs=Presentation(PPT);assert len(prs.slides)==17
    r=e['result']['methods'];paired=e['result']['paired'];chosen=e['chosen']
    def text(slide,old,new):
        found=[sh for sh in slide.shapes if sh.has_text_frame and sh.text==old]
        if not found and any(sh.has_text_frame and sh.text==new for sh in slide.shapes):return
        assert len(found)==1,old
        set_text(found[0],new)
    def body(i,title,kicker,subtitle):
        slide=prs.slides[i-1]
        set_text(slide.shapes[0],kicker);set_text(slide.shapes[1],title);set_text(slide.shapes[2],subtitle)
        for sh in list(slide.shapes)[5:]:sh._element.getparent().remove(sh._element)
        return slide
    s=prs.slides[0]
    for a,b in [('特征统计校准与局部匹配','均值方差校准与原型自适应'),('82.64%','77.81%'),('256维ResNet12＋局部匹配','统一256维ResNet12 · 完整校准'),('mini-ImageNet','MAML 对照')]:text(s,a,b)
    # Keep the user's cover, course identity and original sample photographs.
    s=prs.slides[1]
    text(s,'MAML：相关范式，待同骨干对照','MAML：已完成二阶元训练对照')
    s=body(4,'同一256维骨干，匹配CE与对齐训练','03  /  主干与训练','共享前8轮权重和优化器状态；随后CE与DA各训练12轮，固定取第20轮。')
    for i,(a,b) in enumerate([('84×84','测试RGB输入'),('Block 1','32通道'),('Block 2','64通道'),('Block 3','128通道'),('Block 4','256通道'),('256维','全局表征')]):
        x=.67+i*2.12;design.box(s,x,2.5,1.78,1.05,design.PALE if i in [1,2,3,4] else design.WHITE,design.LINE)
        design.txt(s,a,x+.12,2.66,1.54,.35,17,design.INK,True,design.PP_ALIGN.CENTER);design.txt(s,b,x+.12,3.08,1.54,.27,12,design.MUTED,align=design.PP_ALIGN.CENTER)
        if i<5:design.chevron(s,x+1.85,2.91,.17,.2)
    design.box(s,.68,4.05,7.65,1.92,design.WHITE)
    design.txt(s,'L = CE + λ L_align',.97,4.34,7,.5,28,design.INK,True)
    design.txt(s,'CE：λ=0；DA：λ=0.75\n样本、增强、学习率和训练轮数匹配',.99,5.13,7,.72,18,design.MUTED)
    design.number(s,'2,018,048','参数（含64类训练头）',8.9,4.03,3.7,size=33)
    design.txt(s,'BatchNorm运行统计在推理时冻结\n无外部预训练权重',8.92,5.33,3.68,.7,15,design.INK)
    s=body(5,'均值、方差与原型更新形成完整方案','04  /  方法设计','先验只从基础训练类拟合；query真值只用于预测后的评分。')
    blocks=[('均值收缩','3个近邻基础类先验','p̃ = norm[(1−α)p + αμ]'),('方差收缩','支持残差＋4个先验自由度','v = 0.8v_shared + 0.2v_prior'),('原型自适应','无标签query加权更新8次','p⁺ = norm[n p̃ + 0.5Σwq]')]
    for i,(a,b,c) in enumerate(blocks):
        x=.68+i*4.22;design.box(s,x,2.45,3.93,2.67,design.WHITE)
        design.txt(s,f'{i+1:02d}',x+.2,2.66,.7,.55,27,design.TEAL,True);design.txt(s,a,x+.2,3.4,3.5,.44,21,design.INK,True);design.txt(s,b,x+.2,4.04,3.52,.45,14,design.MUTED);design.txt(s,c,x+.2,4.64,3.55,.38,12.5,design.TEAL,True)
    design.box(s,.7,5.54,12,.7,design.PALE);design.txt(s,'共同验证规则：均值权重0.10，方差融合0.20，温度0.12；均衡分配40轮。',.95,5.77,11.5,.35,17,design.TEAL,True)
    s=body(6,'MAML完成全参数二阶元训练','05  /  元学习对照','从CE骨干初始化，换5类头；测试时每个任务独立适应支持集。')
    design.box(s,.7,2.48,7.45,3.72,design.WHITE)
    design.txt(s,'θ′ = θ − 0.06∇L_support',1.0,2.95,6.8,.65,28,design.TEAL,True)
    design.txt(s,'训练：保留二阶梯度\n外循环由基础类query损失驱动\n推理：query标签不参与适应',1.04,4.06,6.45,1.42,21,design.INK)
    for y,a,b in [(2.6,'384','额外元训练任务'),(3.91,'1步','测试支持集适应'),(5.2,'6轮','验证选中的元训练检查点')]:design.number(s,a,b,8.85,y,3.7,size=34)
    s=body(7,'统一256维的三方法正式对比','06  /  正式结果','每种shot 600个共同任务；误差线为任务均值95%区间。')
    for shot,x in [(1,.73),(5,7.0)]:
        design.txt(s,f'{shot}-shot',x,2.36,5.5,.43,23,design.INK,True);bx=x+1.95;scale=3.1/100
        for i,(name,label,color) in enumerate([('baseline','Baseline',design.BLUE),('maml','MAML',design.GOLD),('full','均值方差校准＋原型',design.TEAL)]):
            y=3.25+i*.79;row=r[name][str(shot)];a=100*row['accuracy'];ci=100*row['ci95'];design.txt(s,label,x,y-.02,1.85,.56,13,design.INK,name=='full')
            design.box(s,bx,y+.02,3.1,.31,design.PALEBLUE);design.box(s,bx,y+.02,a*scale,.31,color)
            lo=bx+(a-ci)*scale;hi=bx+(a+ci)*scale;design.line(s,lo,y+.175,hi,y+.175,design.INK,1.3);design.line(s,lo,y+.09,lo,y+.26,design.INK,1.1);design.line(s,hi,y+.09,hi,y+.26,design.INK,1.1)
            design.txt(s,f'{a:.2f}%',bx+3.23,y-.03,.95,.38,16,color,True)
        gain=paired['full_minus_baseline'][str(shot)]['mean']*100;design.txt(s,f'+{gain:.2f} 个百分点',x,5.84,5.7,.52,27,design.TEAL,True)
    design.txt(s,'完整校准使用无标签query与均衡先验；总增益不能全部归因于训练对齐。',.77,6.56,11.8,.3,13,design.MUTED)
    s=body(8,'五项消融全部使用同一256维骨干','07  /  逐模块消融','去对齐为匹配CE权重；其余仅关闭指定步骤，共享校准规则。')
    rows=[[LABELS[n].replace('均值方差校准＋原型更新','完整校准'),*[percent(r[n][s]['accuracy'])+'%' for s in ['1','5']]] for n in ABL]
    design.table(s,['配置','1-shot','5-shot'],rows,.7,2.48,[3.65,1.35,1.35],.53,14,highlight=(0,))
    design.txt(s,'原型更新与均衡',7.72,2.69,4.8,.45,22,design.INK,True);design.txt(s,'两个开关独立控制。\n去更新仍保留最后均衡分配。',7.75,3.33,4.8,.9,18,design.MUTED)
    design.txt(s,'对齐、均值、方差',7.72,4.71,4.8,.45,22,design.INK,True);design.txt(s,'独立配对区间跨零，\n本轮未确认稳定增益。',7.75,5.36,4.8,.86,18,design.MUTED)
    s=body(9,'主增益来自原型更新和均衡约束','08  /  配对贡献','完整方案减去模块；区间按同任务差值计算，单位为百分点。')
    design.table(s,['去掉的模块','1-shot差值','5-shot差值'],[[LABELS[n],pair(paired['full_minus_'+n]['1']),pair(paired['full_minus_'+n]['5'])] for n in ABL[1:]],.72,2.5,[5.0,3.5,3.4],.58,18,highlight=(3,4))
    design.txt(s,'保留负结果：实现了模块，不等于证明该模块具有稳定收益。',.82,6.31,11.9,.46,21,design.TEAL,True)
    s=body(10,'完整校准：5-shot均值77.81%','09  /  主方案结果','同一骨干、单视图84×84输入；以本轮固定测试成绩作为主结果。')
    # This page retains the user's dark background; apply high contrast text.
    for sh in s.shapes:
        if sh.has_text_frame:
            for pp in sh.text_frame.paragraphs:
                for rr in pp.runs:rr.font.color.rgb=design.col('D3E2EB')
    for shot,x in [(1,.85),(5,6.96)]:
        row=r['full'][str(shot)];design.txt(s,f'{shot}-shot',x,2.43,5.5,.43,23,'D3E2EB',True);design.txt(s,percent(row['accuracy'])+'%',x,3.19,5.5,1.04,55,'7BCBC5',True);design.txt(s,f"95% CI ± {row['ci95']*100:.2f} 个百分点",x+.03,4.46,5.5,.42,18,'D3E2EB')
    design.line(s,.87,5.32,12.45,5.32,'365265');design.txt(s,'实验口径',.87,5.71,2,.4,20,design.WHITE,True);design.txt(s,'网站默认82.64%使用独立训练与推理流程，\n不作为本轮完整校准或某个消融配置的成绩。',3.05,5.67,9.25,.85,20,'D3E2EB')
    s=body(11,'双视图与局部匹配：同权重2×2扩展','10  /  扩展对照','复用DA权重，扩展放在完整校准之外；不以扩展分数替换主方法。')
    design.table(s,['配置','1-shot','5-shot'],[[LABELS[n].replace('均值方差校准＋原型更新','完整（单视图）'),percent(r[n]['1']['accuracy'])+'%',percent(r[n]['5']['accuracy'])+'%'] for n in EXT],.73,2.48,[6.7,2.65,2.65],.65,19,highlight=(3,))
    design.txt(s,'组合扩展相对完整方案：+0.69 / +1.03 个百分点',.81,5.93,11.8,.52,23,design.TEAL,True)
    design.txt(s,'局部匹配采用对称最佳图块余弦，不是历史方案的区域核。',.83,6.55,11.7,.3,14,design.MUTED)
    s=body(12,'正式均值与单次任务分数分开展示','11  /  任务波动','以下展示完整校准全部600个5-shot测试任务。')
    a=np.array(e['scores']['full']['5'])*100;hist,edges=np.histogram(a,bins=np.arange(35,105,5));x0,y0,cw,ch=.95,5.8,7.55,2.77;ymax=math.ceil(max(hist)/50)*50
    for tick in range(0,ymax+1,50):
        yy=y0-ch*tick/ymax;design.line(s,x0,yy,x0+cw,yy,design.LINE,.6);design.txt(s,str(tick),.56,yy-.13,.3,.25,10,design.MUTED,align=design.PP_ALIGN.RIGHT)
    for i,count in enumerate(hist):
        w=cw/len(hist);height=ch*int(count)/ymax;design.box(s,x0+i*w+.03,y0-height,w-.06,max(height,.01),design.TEAL if edges[i]>=80 else design.BLUE)
    for v in range(40,101,10):design.txt(s,str(v),x0+(v-35)/65*cw-.3,5.99,.6,.27,11,design.MUTED,align=design.PP_ALIGN.CENTER)
    design.txt(s,'任务数',.9,2.57,1,.3,12,design.MUTED);design.txt(s,'任务准确率（%）',3.67,6.36,3,.3,13,design.MUTED)
    d=e['diagnostics']['5'];design.number(s,str(d['under80'])+'/600','任务低于80%',9.22,2.78,3.5,size=36);design.txt(s,'P05 / P95\n'+percent(d['p05'])+'% / '+percent(d['p95'])+'%',9.25,4.58,3.45,1.0,20,design.INK,True);design.txt(s,'类别组合和支持样本\n会改变任务难度。',9.25,5.94,3.45,.7,16,design.MUTED)
    s=body(13,'观察真实误判，避免只展示成功样本','12  /  错误分析','完整校准 · 5-shot · seed=20261128，按记录顺序取前三个误判。')
    names={c['id']:c['name'] for c in chosen['classes']};wrong=[(i,q) for i,q in enumerate(chosen['queries']) if not q['correct']][:3]
    for j,(idx,q) in enumerate(wrong):
        x=.8+j*4.19;design.picture(s,ASSETS/f'queries-{idx:02}.jpg',x+.62,2.54,2.55,2.55);design.txt(s,'真实：'+names[q['target_id']],x+.1,5.34,3.55,.45,17,design.INK,True,design.PP_ALIGN.CENTER);design.txt(s,'预测：'+names[q['predicted_id']],x+.1,5.96,3.55,.45,17,design.RED,True,design.PP_ALIGN.CENTER)
    s=body(14,'ResNet12方案已部署到本机CPU','13  /  系统部署','12个配置真实推理；默认82.64%，消融以完整校准为参照。')
    design.picture(s,ASSETS/'live-result.png',.73,2.53,7.32)
    for i,(a,b) in enumerate([('相同任务','同shot、种子共享support与query'),('真实预测','本图为11月28日三方法实测'),('独立评分','预测完成后读取query真值')]):
        y=2.6+i*1.17;design.txt(s,f'0{i+1}',8.37,y,.62,.45,21,design.TEAL,True);design.txt(s,a,9.15,y,3.4,.44,20,design.INK,True);design.txt(s,b,9.17,y+.56,3.4,.64,14,design.MUTED)
    design.txt(s,'Windows 11 · FastAPI＋React · CPU',.85,6.42,11.6,.4,18,design.TEAL,True)
    s=body(15,'同任务本机实测：三种方法分别运行','14  /  推理与复现','5-shot，seed=20261128；单次耗时不等于多次重复基准。')
    rows=[[LABELS[v['method']],f"{v['correct']}/{v['total']}",f"{v['accuracy']*100:.1f}%",f"{v['latency_ms']/1000:.3f}"] for v in e['live']]
    design.table(s,['方法','正确／总数','本次准确率','编码＋分类(s)'],rows,.73,2.5,[4.9,2.15,2.0,2.85],.69,18,highlight=(2,))
    design.box(s,.8,5.5,11.75,.8,design.PALE);design.txt(s,'CPU抽查1,800个预测：1,798个与GPU归档一致，2处差异如实保留。',1.02,5.74,11.3,.4,19,design.TEAL,True)
    design.txt(s,'正式成绩使用GPU固定测试；CPU现场分数单独记录，不宣称全量逐张相同。',.85,6.56,11.6,.3,13,design.MUTED)
    s=body(16,'完成要求后，继续验证可推广性','15  /  局限与后续研究','同骨干三方法和五项消融已补齐；以下是结论的适用边界。')
    for i,(a,b) in enumerate([('单训练轨迹','多种子重训，估计训练随机性'),('MAML预算','增加元训练任务并比较统一预算'),('均衡查询先验','验证不均衡与无均衡约束任务'),('公开测试与CPU差异','独立保留集、数值环境及重复计时')]):
        y=2.45+i*.94;design.txt(s,f'{i+1:02d}',.78,y,.7,.45,23,design.TEAL,True);design.txt(s,a,1.7,y,3.75,.5,20,design.INK,True);design.chevron(s,5.62,y+.1,.22,.27);design.txt(s,b,6.22,y+.03,6.1,.59,19,design.MUTED)
        if i<3:design.line(s,.79,y+.73,12.56,y+.73,design.LINE,.6)
    s=prs.slides[16]
    for sh in list(s.shapes)[4:]:sh._element.getparent().remove(sh._element)
    set_text(s.shapes[0],'16  /  结论');set_text(s.shapes[1],'结论：同骨干对照与消融已完整实测')
    for i,(a,b) in enumerate([('已实现','256维ResNet12、CE＋分布对齐、\n二阶MAML、均值方差校准与原型更新。'),('已验证','完整方案67.69% / 77.81%；\n双视图＋局部匹配扩展68.39% / 78.84%。'),('应保留','原型更新与均衡贡献较明显；\n对齐、均值、方差的独立增益尚不稳定。')]):
        y=2.36+i*1.2;design.txt(s,a,.84,y,2,.5,24,'7BCBC5',True);design.txt(s,b,3,y-.02,9.42,.95,22,design.WHITE)
    design.txt(s,'谢谢，欢迎提问',.88,6.32,11.8,.45,23,'AFC3D1')
    for slide in prs.slides:
        for sh in slide.shapes:
            assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=prs.slide_width+Inches(.02) and sh.top+sh.height<=prs.slide_height+Inches(.02)
        used={x.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed') for x in slide._element.iter() if x.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')}
        for rid,rel in list(slide.part.rels.items()):
            if rel.reltype.endswith('/image') and rid not in used:slide.part.drop_rel(rid)
    candidate=WORK/'slides.pptx';prs.save(candidate);return candidate


def validate():
    import fitz
    doc=Document(WORK/'report.docx');layout=read(WORK/'layout.json')
    text='\n'.join(p.text for p in doc.paragraphs)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    for obsolete in ['64维骨干','尚缺256维','三方法实测尚未','130,160','64.50%','2,494,208','47.717']:
        assert obsolete not in text,obsolete
    toc=[p.text for p in doc.paragraphs if p.style.name.lower() in ['toc 1','toc 2']];heads={r['text']:r['page'] for r in layout['headings']}
    assert len(toc)==len(heads)
    for line in toc:
        label,num=line.rsplit('\t',1);assert heads[label]==int(num)
    with fitz.open(WORK/'report.pdf') as pdf:
        summary=[]
        for i,page in enumerate(pdf):
            t=page.get_text();assert len(t.strip())>65,(i+1,'near-empty page')
            for block in page.get_text('blocks'):
                assert block[0]>=-.5 and block[1]>=-.5 and block[2]<=page.rect.width+.5 and block[3]<=page.rect.height+.5,(i+1,block[:4])
            summary.append({'page':i+1,'characters':len(t),'start':t[:100]})
            page.get_pixmap(matrix=fitz.Matrix(1.15,1.15)).save(WORK/f'page-{i+1:02}.png')
    prs=Presentation(WORK/'slides.pptx');assert len(prs.slides)==17
    for p in [WORK/'report.docx',WORK/'slides.pptx']:
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    save(WORK/'validation.json',{'report_pages':layout['pages'],'tables':len(doc.tables),'figures':len(doc.inline_shapes),'toc_entries':len(toc),'slides':17,'pdf_text_bounds':'passed','pages':summary})
    print(json.dumps({'report_pages':layout['pages'],'tables':len(doc.tables),'figures':len(doc.inline_shapes),'toc_entries':len(toc),'slides':17},ensure_ascii=False))

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['all','report','slides','verify','publish'],default='all');args=ap.parse_args()
    if args.stage in ['all','report','slides']:e=collect()
    else:e=read(WORK/'evidence.json')
    if args.stage in ['all','report']:figures(e);report(e)
    if args.stage in ['all','slides']:deck(e)
    if args.stage in ['all','verify','publish']:validate()
    if args.stage=='publish':
        for p in [DOCX,PPT]:assert sha(p)==e['input_hashes'][p.name],f'User modified {p.name}; integrate before publication.'
        shutil.copyfile(WORK/'report.docx',DOCX);shutil.copyfile(WORK/'slides.pptx',PPT)
        print('Published final DOCX and PPTX')

if __name__=='__main__':main()
