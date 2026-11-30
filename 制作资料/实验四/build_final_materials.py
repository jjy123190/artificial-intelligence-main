"""Build the final lab-4 report and fully editable presentation from recorded evidence."""
from pathlib import Path
from io import BytesIO
import base64,copy,hashlib,importlib.util,json,re,shutil,sys,zipfile,urllib.request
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
from finalize_regional_report import update_word
ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'源码'
BUNDLE=SOURCE/'outputs/lab04_unified256';REGIONAL=SOURCE/'outputs/lab04_gpu_regional'
WORK=SOURCE/'.local/final-materials-20261129';ASSETS=WORK/'assets'
BROWSER=SOURCE/'.local/task-distribution-20261129/browser'
DEST=ROOT/'deliverables/lab4';BASE='实验四_小样本学习与特征校准'
DOCX=DEST/(BASE+'_实验报告.docx');PPT=DEST/(BASE+'_汇报.pptx')
LABELS={'regional':'ResNet12＋局部匹配','baseline':'普通监督Baseline','maml':'二阶MAML','full':'完整特征校准＋原型更新','no_alignment':'去分布对齐','no_mean':'去均值校准','no_variance':'去方差校准','no_update':'去原型更新','no_balance':'去均衡约束','full_flip':'完整＋双视图','full_local':'完整＋局部匹配','full_flip_local':'完整＋双视图＋局部匹配','maml_no_adapt':'MAML不适应支持集'}
MAIN=['baseline','maml','full'];ABL=['full','no_alignment','no_mean','no_variance','no_update','no_balance'];EXT=['full','full_flip','full_local','full_flip_local']
REFS=[
'[1] HE K, ZHANG X, REN S, et al. Deep Residual Learning for Image Recognition[C]//CVPR. 2016: 770-778. arXiv:1512.03385.',
'[2] SNELL J, SWERSKY K, ZEMEL R. Prototypical Networks for Few-shot Learning[C]//NeurIPS. 2017, 30. arXiv:1703.05175.',
'[3] FINN C, ABBEEL P, LEVINE S. Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks[C]//ICML. PMLR, 2017, 70: 1126-1135. arXiv:1703.03400.',
'[4] YANG S, LIU L, XU M. Free Lunch for Few-shot Learning: Distribution Calibration[C]//ICLR. 2021. arXiv:2101.06395.',
'[5] BOUDIAF M, ZIKO I M, RONY J, et al. Transductive Information Maximization for Few-Shot Learning[C]//NeurIPS. 2020, 33: 2445-2457. arXiv:2008.11297.',
'[6] TIAN Y, WANG Y, KRISHNAN D, et al. Rethinking Few-Shot Image Classification: A Good Embedding Is All You Need?[C]//ECCV. 2020: 266-282. arXiv:2003.11539.',
'[7] VINYALS O, BLUNDELL C, LILLICRAP T, et al. Matching Networks for One Shot Learning[C]//NeurIPS. 2016, 29. arXiv:1606.04080.'
]
def read(p):return json.loads(Path(p).read_bytes())
def save(p,v):Path(p).write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def percent(v):return f'{v*100:.2f}'
def stat(r):return f"{percent(r['accuracy'])} ± {percent(r['ci95'])}"
def pair(r):return f"{r['mean']*100:+.3f} ± {r['ci95']*100:.3f}"
def collect():
    WORK.mkdir(parents=True,exist_ok=True);ASSETS.mkdir(parents=True,exist_ok=True)
    input_hashes={p.name:sha(p) for p in [DOCX,PPT]}
    for p in [DOCX,PPT]:
        backup=WORK/('before-'+input_hashes[p.name][:12]+p.suffix)
        if not backup.exists():shutil.copy2(p,backup)
    with urllib.request.urlopen('http://127.0.0.1:8765/api/labs/lab04/product/snapshot',timeout=30) as response:snapshot=json.load(response)
    r=read(BUNDLE/'results.json');rr=read(REGIONAL/'results.json')
    tasks=read(SOURCE/'outputs/lab04/continued_episodes.json')['episodes']
    groups={s:sorted([t for t in tasks if t['shots']==int(s)],key=lambda t:t['episode']) for s in ['1','5']}
    scores={};verified=0
    for name in r['methods']:
        scores[name]={}
        for shot in ['1','5']:
            rows=[json.loads(line) for line in (BUNDLE/f'test_{name}_{shot}shot.jsonl').read_text().splitlines()]
            assert len(rows)==600
            a=[]
            for row,t in zip(rows,groups[shot]):
                assert row['episode']==t['episode']
                n=sum(x==y for x,y in zip(row['predictions'],t['query_labels'],strict=True))
                assert n==row['correct'] and abs(n/75-row['accuracy'])<1e-12
                a.append(n/75)
            assert abs(np.mean(a)-r['methods'][name][shot]['accuracy'])<1e-12
            assert sum(round(x*75) for x in a)==r['methods'][name][shot]['correct']
            assert abs(1.96*np.std(a,ddof=1)/np.sqrt(600)-r['methods'][name][shot]['ci95'])<1e-12
            scores[name][shot]=a;verified+=45000
    scores['regional']={}
    predictions=read(REGIONAL/'test_predictions.json')
    for shot in ['1','5']:
        a=[sum(x==y for x,y in zip(p,t['query_labels'],strict=True))/75 for p,t in zip(predictions[shot],groups[shot],strict=True)]
        assert abs(np.mean(a)-rr['test'][shot]['accuracy'])<1e-12
        assert rr['test'][shot]['correct']==snapshot['metrics'][shot]['correct']
        scores['regional'][shot]=a;verified+=45000
    for key,shot_values in r['paired'].items():
        left,right=key.split('_minus_')
        for shot,value in shot_values.items():
            d=np.array(scores[left][shot])-np.array(scores[right][shot])
            assert abs(d.mean()-value['mean'])<1e-12
            assert abs(1.96*d.std(ddof=1)/np.sqrt(600)-value['ci95'])<1e-12
    diagnostics={}
    for name in ['full','regional']:
        diagnostics[name]={}
        for shot,a in scores[name].items():
            a=np.array(a);diagnostics[name][shot]={'p05':float(np.quantile(a,.05)),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'min':float(a.min()),'max':float(a.max()),'above90':int((a>=.9).sum())}
    live=[read(BROWSER/f'{n}-5shot.json') for n in ['regional','baseline','maml']]
    chosen=live[0]
    for run in live:
        assert run['seed']==20261124 and run['shots']==5
        assert [q['id'] for q in run['queries']]==[q['id'] for q in chosen['queries']]
        assert [q['id'] for q in run['support']]==[q['id'] for q in chosen['support']]
        assert sum(q['correct'] for q in run['queries'])==run['correct']
    for i,q in enumerate(chosen['queries']):
        (ASSETS/f'query-{i:02}.jpg').write_bytes(base64.b64decode(q['image'].split(',',1)[1]))
    im=Image.open(BROWSER/'本次对比-5-1366.png');im.crop((20,105,1340,1325)).save(ASSETS/'website-comparison.png')
    scientific_hashes={str(p.relative_to(SOURCE)):sha(p) for folder in [BUNDLE,REGIONAL] for p in folder.iterdir() if p.is_file()}
    e={'result':r,'regional':rr,'snapshot':snapshot,'training':read(BUNDLE/'training_plan.json'),'lock':read(BUNDLE/'validation_lock.json'),'plan':read(BUNDLE/'evaluation_plan.json'),'live':live,'chosen':chosen,'scores':scores,'diagnostics':diagnostics,'input_hashes':input_hashes,'scientific_hashes':scientific_hashes,'verified_predictions':verified,'verified_tasks':verified//75,'reference_metadata':'verified-references.json','captured_date':'2026-11-29'}
    save(WORK/'evidence.json',e);return e

def figures(e):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'axes.labelcolor':'#172E40','text.color':'#172E40','axes.axisbelow':True})
    def out(fig,name):
        fig.savefig(ASSETS/(name+'.png'),dpi=220,bbox_inches='tight',facecolor='white');fig.savefig(ASSETS/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
    r=e['result']['methods'];colors={'baseline':'#6A85A1','maml':'#C79A50','full':'#087F80','regional':'#9A4825'}
    fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained');x=np.arange(2)
    for i,n in enumerate(MAIN):
        v=[100*r[n][s]['accuracy'] for s in ['1','5']];ci=[100*r[n][s]['ci95'] for s in ['1','5']]
        b=ax.bar(x+(i-1)*.24,v,.22,yerr=ci,capsize=3,color=colors[n],label=LABELS[n]);ax.bar_label(b,labels=[f'{a:.2f}' for a in v],padding=5)
    ax.set_ylim(0,103);ax.set_xticks(x,['5-way 1-shot','5-way 5-shot']);ax.set_ylabel('准确率（%）');ax.legend(ncol=3,loc='upper center',fontsize=9);ax.grid(axis='y',alpha=.15);out(fig,'main-results')
    fig,axs=plt.subplots(1,2,figsize=(9,3.65),layout='constrained')
    for ax,s in zip(axs,['1','5']):
        ns=ABL[1:];v=[e['result']['paired']['full_minus_'+n][s]['mean']*100 for n in ns];ci=[e['result']['paired']['full_minus_'+n][s]['ci95']*100 for n in ns]
        ax.errorbar(v,np.arange(5),xerr=ci,fmt='o',capsize=3,color='#087F80');ax.axvline(0,color='#607487',ls='--',lw=1);ax.set_yticks(np.arange(5),[LABELS[n].removeprefix('去') for n in ns]);ax.invert_yaxis();ax.set_title(s+'-shot');ax.set_xlabel('完整 − 去模块（百分点）');ax.grid(axis='x',alpha=.15)
    out(fig,'ablation-pairs')
    fig,ax=plt.subplots(figsize=(9,3.15),layout='constrained')
    for n,c in [('ce','#6A85A1'),('da','#087F80')]:
        h=read(BUNDLE/(n+'_history.json'));ax.plot([v['epoch'] for v in h],[v['ce'] for v in h],label='纯CE' if n=='ce' else 'CE＋分布对齐',color=c,lw=2)
    ax.axvline(8,color='#C79A50',ls='--',label='第8轮后分支训练');ax.set_xlabel('训练轮次');ax.set_ylabel('训练交叉熵');ax.set_xticks([1,4,8,12,16,20]);ax.legend(fontsize=10);ax.grid(alpha=.15);out(fig,'training')
    fig,axs=plt.subplots(1,2,figsize=(9,3.3),layout='constrained',sharey=True)
    for ax,s in zip(axs,['1','5']):
        for n in ['full','regional']:
            a=np.array(e['scores'][n][s])*100
            ax.hist(a,bins=np.arange(0,101,5),histtype='step',lw=2,color=colors[n],label=f'{"完整校准" if n=="full" else "默认局部匹配"} {a.mean():.2f}%')
        ax.set_title(s+'-shot · 600任务');ax.set_xlabel('单个任务准确率（%）');ax.set_xlim(0,100);ax.legend(fontsize=8.8);ax.grid(alpha=.13)
    axs[0].set_ylabel('任务数');out(fig,'task-distribution')
    cm=np.zeros((5,5),dtype=int);classes=e['chosen']['classes'];ids=[x['id'] for x in classes];names=[x['name'] for x in classes]
    for q in e['chosen']['queries']:cm[ids.index(q['target_id']),ids.index(q['predicted_id'])]+=1
    fig,ax=plt.subplots(figsize=(6.9,4.6),layout='constrained');im=ax.imshow(cm,cmap='Greens',vmin=0,vmax=15)
    ax.set_xticks(range(5),names,fontsize=10,rotation=15);ax.set_yticks(range(5),names,fontsize=10);ax.set_xlabel('预测类别');ax.set_ylabel('真实类别')
    for i in range(5):
        for j in range(5):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>8 else '#172E40',fontsize=13,fontweight='bold')
    ax.set_title('默认方案 · 同一次5-shot任务 · 64/75',fontsize=12);fig.colorbar(im,ax=ax,shrink=.8,label='查询图片数');out(fig,'confusion')
    mistakes=[(i,q) for i,q in enumerate(e['chosen']['queries']) if not q['correct']][:4]
    fig,axs=plt.subplots(1,4,figsize=(9,2.5),layout='constrained')
    for ax,(i,q) in zip(axs,mistakes):
        ax.imshow(Image.open(ASSETS/f'query-{i:02}.jpg'));ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(f"真：{names[ids.index(q['target_id'])]}\n判：{names[ids.index(q['predicted_id'])]}",fontsize=10,color='#9A4825')
        for sp in ax.spines.values():sp.set_visible(False)
    out(fig,'errors')
    for i,(idx,q) in enumerate(mistakes):shutil.copyfile(ASSETS/f'query-{idx:02}.jpg',ASSETS/f'error-{i}.jpg')
    save(WORK/'figure-data.json',{'confusion':cm.tolist(),'classes':names,'errors':[{'id':q['id'],'truth':names[ids.index(q['target_id'])],'predicted':names[ids.index(q['predicted_id'])]} for _,q in mistakes],'diagnostics':e['diagnostics']})

def report(e):
    doc=Document(DOCX);refs=REFS
    for node in list(doc._element.body):
        if node.tag!=qn('w:sectPr'):doc._element.body.remove(node)
    doc.styles['Normal'].paragraph_format.space_after=Pt(0)
    doc.core_properties.title='基于ResNet12的小样本图像分类与特征校准'
    doc.core_properties.author=''
    for sec in doc.sections:
        sec.header.paragraphs[0].text='人工智能课程实验四　｜　小样本图像分类与特征校准'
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
    r=e['result']['methods'];paired=e['result']['paired'];rule=e['lock']['rule'];diag=e['diagnostics']['full']
    title=word.para(doc,'基于ResNet12的小样本图像分类\n与特征均值方差校准',20,True,False,12);title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for text in ['人工智能课程 · 实验四','报告日期：2026年11月29日']:
        pp=word.para(doc,text,10.5,False,False,6);pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
    h('摘要')
    p('针对标注昂贵的新类别分类问题，本实验统一使用输出256维的ResNet12，在mini-ImageNet上比较普通监督Baseline、全参数二阶MAML以及均值方差校准与原型自适应方案。主干通道为[32,64,128,256]，所有主方法以单视图84×84图像评测；纯交叉熵与交叉熵加分布对齐分支共享初始化、样本顺序、增强和优化预算。训练仅使用基础64类，验证16类、测试20类互不重叠，不使用外部预训练权重。')
    p('每种方法在5-way 1-shot和5-shot条件下分别评估600个固定任务，每类15张查询图像。Baseline准确率为56.36%／73.18%，MAML为49.86%／62.86%，完整校准为67.69%／77.81%。完整方案相对Baseline提高11.33／4.64个百分点，但两者的查询信息条件不同，不能将总增益全部归因于训练对齐。真实去模块消融显示，原型更新和均衡约束具有较明显贡献；分布对齐、均值与方差校准的独立配对区间均跨零，本实验未确认其稳定增益。')
    p('同权重双视图与局部匹配组合达到68.39%／78.84%。网站默认的ResNet12＋局部匹配方案采用独立训练与决策流程，取得74.37%／82.64%，作为应用方案单独报告，不用其与去模块配置的差值解释校准贡献。系统在Windows本机CPU部署，支持同任务多方案推理、混淆矩阵、逐图对照和固定任务分布可视化。')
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
    p('支持集适应相对不适应提高30.35／42.76个百分点，说明模型确实通过任务更新改善预测；但最终成绩仍低于监督Baseline。本实验MAML只有384个额外元任务，不能由此断言MAML范式普遍无效。')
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
    page();h('6　方法比较与默认方案结果')
    h('6.1　三方法比较与整体改进收益',2)
    table('三方法固定测试准确率（%，均值±95%区间半宽）',['方法','1-shot','5-shot','信息条件'],[[LABELS[n],stat(r[n]['1']),stat(r[n]['5']),'转导＋均衡先验' if n=='full' else '归纳；支持标签'] for n in MAIN],[6.0,3.3,3.3,4.2])
    image('main-results.png','同一组固定任务的主方法对比；每种shot600任务。')
    p('完整校准1-shot正确30,462/45,000，5-shot正确35,016/45,000，准确率为67.69%和77.81%。相对Baseline的配对增量为11.33和4.64个百分点；1-shot区间为10.56至12.10，5-shot为4.28至5.00个百分点。')
    p('该差异包含训练、统计校准、原型更新和均衡转导的组合，同时完整方案能利用无标签query，Baseline和MAML不能。因而总增益不能直接解释为均值方差模块或对齐项的独立效果。对齐与纯CE是匹配训练，MAML另有元训练预算，三方法比较不代表训练算力完全相等。')
    p('三方法结果用于回答完整改进流程是否有整体收益；五项核心消融用于区分各模块贡献。默认局部匹配方案另列于6.2节，其训练历程与任务决策独立，不视为完整校准流程的单模块变体。')
    page();h('6.2　默认局部匹配方案：整体表现与方法边界',2)
    p('网站默认方案为ResNet12＋局部匹配，编码器同样输出256维，记录的编码器及64类训练头参数为2,018,048，空间度量模块参数为476,160，合计2,494,208。这里的256维指主干全局嵌入；局部核因子在任务内与全局表示拼接，最终任务表示不必仍为256维。空间度量模块的参数统计与局部核功能分别记录，不把它们混同为一个层。')
    table('默认方案固定任务评测（%，均值±95%区间半宽）',['设置','准确率','正确／预测总数','评测任务'],[[s+'-shot',stat(e['regional']['test'][s]),f"{e['regional']['test'][s]['correct']:,}/45,000",'600'] for s in ['1','5']],[2.6,4.8,5.2,4.2])
    p('默认方案的1-shot为74.37%，5-shot为82.64%，在当前展示配置的固定任务均值中最高。它使用验证锁定的图像视图、区域核及多起点原型推理。区域特征来自第三残差块的3×3空间池化，并对水平翻转后的区域位置对齐；区域余弦核温度0.20，局部核权重0.20。分类阶段利用无标签query，并采用均衡容量分配。')
    eq(sub('K','ij'),' = ',frac('1','81'),sub('∑','a,b'),' exp[',frac(['cos(',sub('r','ia'),',',sub('r','jb'),')−1'],'0.20'),']')
    eq(sub('z','i'),' = [√0.8 ',sub('g','i'),', √0.2 ',sub('ℓ','i'),']')
    note('区域特征先按任务中心化并归一化；核矩阵再做对角归一化与特征分解。g为归一化全局表示，ℓ为该任务的核因子，拼接后进入多起点分类器。')
    table('两类局部匹配的区别',['项目','默认局部匹配','校准扩展中的局部匹配'],[
        ['权重与训练','独立权重与训练历程','复用完整校准DA权重'],['局部信息','任务内区域集合核，权重0.20','支持—查询最佳块匹配，logits权重0.15'],['全局分类','多起点原型＋均衡容量分配','均值方差校准＋原型更新'],['用途','评估应用方案整体效果','在完整校准基础上分析扩展增益'],
    ],[3.1,6.85,6.85])
    p('默认方案并非只在完整校准上增加一个模块，因此不能用82.64%减去某个消融成绩解释该模块的贡献。其验证和测试记录、原始逐图预测及权重均独立保存。5-shot均值较高也不表示每个任务都必然优于其他模型。')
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
    p('双视图＋局部匹配为68.39%／78.84%，相对单视图完整校准增加0.69／1.03个百分点。该扩展是在相同DA权重下加入视图与匹配信息，与默认方案的区域集合核不同，具体区别见6.2节。5-shot的组合收益较明确，1-shot的配对区间仍跨零，不应概括为所有设置都稳定提升。')
    h('8.3　负结果及解释',2)
    p('对齐相对去对齐仅多答对16／6次查询，其配对区间跨零；均值和方差的独立区间也跨零。本实验没有充分证据声称三者分别产生稳定增益。原型更新与均衡约束的差异较明显，但均衡条件依赖本实验任务设计。保留这些负结果有助于判断方法适用条件，不以“每项都提升”作为实验完成的标准。')
    page();h('9　任务波动与误判分析')
    image('task-distribution.png','完整校准与默认方案的固定任务分布；每种shot各600任务。')
    table('5-shot任务分布（%）',['方案','P05','中位数','P95','最低／最高'],[[LABELS[n],percent(e['diagnostics'][n]['5']['p05']),percent(e['diagnostics'][n]['5']['median']),percent(e['diagnostics'][n]['5']['p95']),percent(e['diagnostics'][n]['5']['min'])+'／'+percent(e['diagnostics'][n]['5']['max'])] for n in ['full','regional']],[5.2,2.3,2.5,2.3,4.5])
    p('默认方案5-shot的中位数为84.00%，P05/P95为68.00%/93.33%，最低54.67%、最高100%；600个任务中94个达到90%或以上。82.64%是全部固定任务的平均，而不是每一次分类都必须达到的分数。相同模型面对不同类别组合、支持图片和query，单次表现会变化。')
    p('P05/P95刻画单任务分数分布；准确率表中的95%置信区间刻画任务均值估计；二者不能混用。一次抽到容易任务而获得90%以上准确率，不能据此宣布整体性能提高。网页分类按钮加载现有权重完成任务推理，MAML只做任务内支持集适应，不启动新的基础训练。')
    p('网站“模型对比”的“本次任务”视图仅显示已经运行完成的方法，使用与“图像分类”相同的实际结果。固定任务评测另有明确入口。切换shot或任务种子后，原任务的本次结果被清空，避免混合不同图片集的成绩。')
    page();h('9.1　真实任务的类别表现与误判样本',2)
    image('confusion.png','2026年11月29日CPU记录：5-shot，seed=20261124，默认方案64/75。',13.8)
    image('errors.png','同一次任务中的4张真实误判图；按查询顺序选取，不作为总体错误分布。',16.3)
    p('该任务默认方案准确率85.33%，高于固定任务平均82.64%。五类各15张query，混淆矩阵总和为75、对角线之和为64，所有图像标签均来自该次推理记录。相似类别、背景与支持样本代表性可作为后续检查线索，但本图不足以确定模型错误的因果机制。')
    note('默认方案显示的是均衡分配前的模型分数；最终标签还受容量约束影响。分数未经独立概率校准，不应当作实际正确概率。')
    page();h('10　Windows CPU部署与真实演示')
    h('10.1　系统与本机实测',2)
    p('FastAPI加载本地权重和先验，React提供图像分类、模型说明和模型对比。网站默认局部匹配模型均值82.64%，与完整校准77.81%具有独立流程。页面保留12个配置，完整校准作为三方法与消融参照，原API可运行该参照；支持与查询图片由固定种子采样，query真值只在预测后评分。')
    image('website-comparison.png','当前网站的本次任务对比界面；截图记录于2026年11月29日。',9.2)
    table('同一5-shot演示任务，seed=20261124',['方法','正确／总数','本次准确率','本次编码＋分类(s)'],[[LABELS[v['method']],f"{v['correct']}/{v['total']}",f"{v['accuracy']*100:.2f}%",f"{v['latency_ms']/1000:.3f}"] for v in e['live']],[6.2,3.0,3.4,4.2])
    p('上述耗时是单次CPU测量，含图像编码与任务分类，不含首次模型加载、HTTP传输与网页渲染，不能作为多次中位数或P95基准。系统部署在Windows 11本地终端，不依赖云端推理；手机、ARM、NPU未实测。正式训练与评测环境为RTX 4050和PyTorch 2.7.1+cu118，本机部署为PyTorch 2.10.0+cpu。')
    h('10.2　跨设备复现范围',2)
    p('校准对照系列的12种配置包含14,400个任务、108万次GPU归档预测；加上独立默认方案，报告制作时共重核15,600个任务、117万次预测。现有GPU重放记录显示结果一致。CPU对校准对照系列抽查每种配置、每种shot的第0号任务，共1,800次预测，其中1,798次与GPU记录一致，两处差异来自5-shot去对齐和去均衡。具体数值差异尚未逐层定位，因此不宣称CPU与GPU全量逐张相同。校准系列使用argmax标签，默认方案另有容量分配；两者都与各自真实预测流程保持一致。')
    page();h('11　局限性、要求核对与结论')
    h('11.1　方法适用范围',2)
    p('每个训练分支只执行一条随机轨迹，任务区间未涵盖重新训练波动。完整校准利用整批无标签query及均衡软质量先验，信息条件强于逐张归纳预测；真实业务类别比例未知时需重新验证。MAML只追加384个元任务，且与监督分支预算不同，不能据一次较低精度概括其普遍性能。公开测试任务有历史使用，也不满足全新保留集的严格独立性。')
    table('教师给定要求与本实验证据',['要求','对应内容与证据'],[
        ['梳理学习范式、分析CNN特征偏移','第1章：背景、过拟合、表征迁移及小样本统计问题'],['轻量ResNet12主干','第3章：四残差块、256维、BN、参数量与实际开销'],['CE＋分布对齐','匹配CE／DA训练、日志与样本增强指纹，真实去对齐权重'],['均值方差校准＋原型自适应','第5章：训练类先验、均值方差公式、8次原型迭代'],['Baseline、MAML、校准比较','第6章：同骨干和任务的三方法结果；第4章二阶MAML'],['消融、策略优劣与局限','第7—9章：五项独立消融、配对区间、扩展与负结果'],['相关端侧部署','第10章：Windows CPU真实网页推理与本机记录'],
    ],[5.5,11.3])
    h('11.2　结论与后续研究',2)
    p('实验实现了256维ResNet12上的Baseline、二阶MAML、均值方差校准与原型更新，并通过五项去模块消融、多视图／局部匹配组合和MAML适应对照分析效果。完整校准达到67.69%／77.81%，同权重组合为68.39%／78.84%；独立的默认应用方案达到74.37%／82.64%。原型更新与均衡约束贡献较明确，对齐、均值、方差的独立收益仍不确定。后续应开展多种子重训、更充分的MAML训练、不均衡任务和跨域验证，并减少CPU局部匹配开销。')
    page();h('12　复现、文件与辅助说明')
    p('校准对照权重与记录位于源码/outputs/lab04_unified256，默认局部匹配位于源码/outputs/lab04_gpu_regional。数据划分和固定任务由源码/outputs/lab04中的清单定义。报告制作时重新核对13种配置、两种shot，共15,600个任务和1,170,000次预测出现，汇总均值、任务区间和全部校准配对统计与原始记录一致。')
    table('可复现文件与用途',['内容','项目位置或文件'],[
        ['校准对照权重','lab04_unified256/ce.pt、da.pt、maml.pt'],['默认方案权重与结果','lab04_gpu_regional/medium.pt、spatial_metric.pt、results.json'],['训练计划和日志','training_plan.json、ce_history.json、da_history.json、maml_history.json'],['校准先验和规则锁','priors.npz、evaluation_plan.json、validation_lock.json'],['逐任务预测','test_<方法>_<shot>shot.jsonl；每个文件600行'],['审计与全量GPU重放','audit.json、replay_audit.json；本机另存独立核验'],['核心实现','unified256_train.py、unified256_methods.py、unified256_eval.py'],['本地部署','backend/lab_four_product.py；完整校准由lab_four_unified.py部署'],
    ],[4.3,12.5])
    h('12.1　检查与运行',2)
    note('在源码目录执行：')
    for text in ['python -B -X utf8 -m experiments.lab04.unified256_audit','python -B -X utf8 -m unittest tests.test_lab04_unified256 tests.test_lab04_unified_web -v','双击 experiments/lab04/打开网站.cmd，进入实验四现场推理。']:
        word.para(doc,text,9,False,False,5)
    p('标准库审计核对归档预测、配置指纹、验证选型和配对统计。CPU推理需要本地权重与图像；完整GPU重放及训练配置见UNIFIED256.md。正式准确率来自固定GPU评测，现场CPU任务另记，不能将两类成绩混合平均。报告和PPT的表格由原始JSON生成，制作过程不修改权重或原始预测。')
    h('12.2　AI辅助说明',2)
    p('本项目使用AI辅助代码检查、结果核验、网站适配及报告排版。训练成绩来自实际执行的GPU实验，CPU演示来自真实本机推理，不由语言模型生成。')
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
    prs=Presentation();prs.slide_width=Inches(13.333333);prs.slide_height=Inches(7.5)
    prs.core_properties.title='实验四：小样本图像分类与特征校准';prs.core_properties.author=''
    design.PAGES.clear();r=e['result']['methods'];paired=e['result']['paired']
    def slide(title,kicker,subtitle='',dark=False):return design.new(prs,title,kicker,subtitle,dark)
    def txt(s,t,x,y,w,h,sz=20,c=design.INK,b=False):return design.txt(s,t,x,y,w,h,sz,c,b)
    def note(s,t,src='项目固定任务结果与实验报告；2026-11-29核对'):
        design.notes(s,t,src)
    def source(s,t):design.source(s,t)
    def strip(s,t,y=6.0,c=design.TEAL):
        design.box(s,.72,y,11.9,.54,design.PALE);txt(s,t,.94,y+.12,11.42,.34,15.5,c,True)
    def horiz(s,rows,x=4.0,y=2.7,w=6.6,row_h=.75,maxv=100):
        for i,(label,v,color) in enumerate(rows):
            yy=y+i*row_h;txt(s,label,.8,yy,3.05,.5,17,design.INK,True)
            design.box(s,x,yy+.08,w,.27,'E3E9ED');design.box(s,x,yy+.08,w*v/maxv,.27,color)
            txt(s,f'{v:.2f}%',x+w+.18,yy-.02,1.45,.45,20,color,True)
    s=slide('小样本图像分类与特征校准','人工智能课程实验四','ResNet12 · 均值方差校准 · 原型自适应 · MAML对照',True)
    txt(s,'少量标注，如何建立可靠的新类别分类器？',.82,2.4,11.8,.65,25,design.WHITE,True)
    for i,(v,label) in enumerate([('82.64%','默认局部匹配 · 5-shot均值'),('77.81%','完整校准 · 5-shot均值'),('600','每种shot的固定测试任务')]):
        x=.85+i*4.15;txt(s,v,x,3.6,3.8,.9,46,'7BCBC5',True);txt(s,label,x,4.63,3.7,.65,17,'AFC3D1')
    design.source(s,'2026年11月29日　｜　mini-ImageNet　｜　256维ResNet12',dark=True)
    note(s,'本汇报分开说明实验机制和应用效果。默认应用方案5-shot均值82.64%，完整校准对照为77.81%。两套方案都输出256维主干特征，但训练和任务分类流程不同。不能用默认方案减去校准消融解释单个模块的收益。开场约30秒。')
    s=slide('目录','汇报结构','从问题、方法到证据与部署')
    entries=[('01','问题与评测协议','标注成本、特征偏移、固定任务','03—04'),('02','模型与改进方法','ResNet12、训练目标、校准、MAML','05—07'),('03','结果与消融','三方法、默认方案、模块及组合对照','08—13'),('04','结果诊断与部署','任务波动、误判案例、CPU推理','14—17'),('05','局限、结论与文献','适用条件、后续验证、研究依据','18—20')]
    for i,(n,a,b,pg) in enumerate(entries):
        y=2.32+i*.81;txt(s,n,.8,y,.7,.45,23,design.TEAL,True);txt(s,a,1.75,y,3.7,.44,21,design.INK,True);txt(s,b,5.5,y+.04,5.8,.47,16,design.MUTED);txt(s,pg,11.65,y+.05,.9,.35,13,design.MUTED);design.line(s,.8,y+.63,12.5,y+.63)
    note(s,'按五个部分展开。结果部分明确区分三方法整体比较、校准模块消融，以及独立的默认局部匹配方案。建议正文汇报约12至15分钟，方法公式按听众情况简述。')
    s=slide('少样本的困难：表征迁移与统计估计','01 / 研究问题','现实动机：医疗影像、工业缺陷、小众物种的专业标注成本较高。')
    for i,(t,b) in enumerate([('基础类 → 新类别','基础类学到的纹理与形状，未必直接适合未见类别。'),('1张或5张支持图','样本均值易受偶然背景影响；1-shot无法独立估计类内方差。'),('需要验证的改进','借助训练类统计先验，并用无标签查询结构更新类别原型。')]):
        x=.74+i*4.22;design.box(s,x,2.45,3.96,2.0,design.WHITE);txt(s,t,x+.2,2.7,3.56,.5,22,design.TEAL,True);txt(s,b,x+.2,3.43,3.52,.8,17)
    design.table(s,['监督表征／度量','优化式元学习','统计迁移与转导'],[['Baseline＋类别原型','MAML支持集适应','均值方差先验＋原型更新']],.76,4.95,[4.0,4.0,4.0],.66,17)
    source(s,'参考：[2][3][4][5][6]；医疗与工业是应用动机，本实验数据为mini-ImageNet。')
    note(s,'少样本指新类别每类仅有1或5张标注支持图片，不是训练全过程只有几张图片。分析CNN特征偏移与小样本均值方差估计的不稳定。项目没有完成医疗或工业跨域实验，不把动机当成业务验证。')
    s=slide('评测协议：相同任务、明确标签边界','01 / 数据与实验设计','mini-ImageNet；训练、验证、测试类别互不重叠。')
    for i,(value,label) in enumerate([('64 / 16 / 20','训练／验证／测试类别'),('1 / 5','每类支持图片数'),('600 × 75','每shot任务数 × 查询数')]):
        design.number(s,value,label,.85+i*4.15,2.4,3.9,size=35)
    design.table(s,['项目','设置'],[['测试任务','5-way；每类15张query；每任务共75张query'],['主干输入与输出','84×84 RGB测试图像；ResNet12输出256维'],['方法对照','共享任务编号、support ID与query顺序'],['标签使用','support标签参与建模；query真值只用于预测后评分']],.78,4.12,[3.1,8.9],.44,16,header_h=.4)
    source(s,'每个方法每种shot共45,000次预测出现；同一图片可出现在多个任务中。')
    note(s,'强调64、16、20都是类别数。每类600张数据，训练38,400张。所有方法使用相同固定测试任务。置信区间以600个任务为单位计算，不把45,000次预测视为完全独立图像。默认方案的视图与训练流程不同，因此固定任务一致不等于训练预算完全一致。')
    s=slide('ResNet12与受控的CE／对齐训练','02 / 主干与训练目标','4个残差块 × 每块3层3×3卷积；全局池化输出256维。')
    for i,(a,b) in enumerate([('84×84','RGB输入'),('Block 1','32通道'),('Block 2','64通道'),('Block 3','128通道'),('Block 4','256通道'),('256维','全局特征')]):
        x=.73+i*2.1;design.box(s,x,2.45,1.76,1.04,design.PALE if i in [1,2,3,4] else design.WHITE,design.LINE);txt(s,a,x+.12,2.64,1.52,.34,18,design.INK,True);txt(s,b,x+.12,3.09,1.52,.28,12,design.MUTED)
        if i<5:design.chevron(s,x+1.83,2.88,.17,.21)
    txt(s,'L = L_CE + λ L_align',.88,4.06,7.6,.65,29,design.TEAL,True)
    txt(s,'共享前8轮权重和优化器状态\n随后两支各训练12轮，固定取第20轮\nCE：λ=0　　对齐：λ=0.75',.9,5.0,7.4,1.2,18)
    design.number(s,'2,018,048','参数（含64类训练分类头）',9.0,4.05,3.7,size=32)
    txt(s,'相同样本、增强与优化预算\n无外部预训练权重',9.03,5.48,3.5,.8,16,design.MUTED)
    source(s,'训练分支的配对条件由训练计划和逐轮样本／增强指纹核验。')
    note(s,'基础ResNet12采用32、64、128、256通道，包含12个3×3卷积。训练对齐使用成对增强视图的特征均值和对角方差MSE，统计前将归一化特征乘sqrt(256)。这项损失是训练阶段的约束，任务内均值方差校准属于推理阶段，两者不同。')
    s=slide('用统计先验与查询信息更新类别原型','02 / 完整特征校准','基础64类拟合先验；验证集选择一套规则用于两种shot与全部消融。')
    items=[('均值收缩','3个近邻基础类','p̃ = norm[0.9p + 0.1μ]'),('方差收缩','支持残差＋4个先验自由度','v = 0.8v_shared + 0.2v̂'),('原型自适应','无标签query加权迭代8次','p⁺ = norm[n p̃ + 0.5Σwz]')]
    for i,(a,b,c) in enumerate(items):
        x=.73+i*4.22;design.box(s,x,2.44,3.96,2.7,design.WHITE);txt(s,f'0{i+1}',x+.2,2.64,.7,.45,24,design.TEAL,True);txt(s,a,x+.2,3.28,3.5,.5,22,design.INK,True);txt(s,b,x+.2,3.99,3.5,.44,15,design.MUTED);txt(s,c,x+.17,4.64,3.63,.35,13.5,design.TEAL,True)
    strip(s,'温度0.12；40轮均衡软分配；“原型更新”与“均衡”独立控制。',5.62)
    source(s,'v̂表示经先验收缩并加方差下限的逐类方差；完整公式及符号定义见报告第5章。')
    note(s,'先对全局特征中心化和归一化，取3个近邻基础类统计。均值收缩权重0.1，方差混合权重0.2，温度0.12由验证选择。原型更新仅使用无标签查询特征。均衡是已知任务设计先验，不读取query标签；完整校准最后用argmax，默认方案另有硬容量分配，不能混同。')
    s=slide('MAML：学习可快速适应新任务的初始化','02 / 元学习对照','全网络二阶元训练；测试时仅用支持集标签做任务内适应。')
    txt(s,'θ′τ = θ − 0.06 ∇θ L_support(θ)',.93,2.62,11.6,.7,29,design.TEAL,True)
    txt(s,'minθ Στ L_query(θ′τ)',.95,3.57,11.4,.65,29,design.INK,True)
    design.table(s,['初始化','元训练预算','任务内更新'],[['CE编码器＋新5类头','6×64＝384个元任务','1步，全参数参与'],['BN统计冻结','192次外循环更新','各任务独立，不累积适应']],.85,4.65,[4.0,4.0,4.0],.59,17)
    source(s,'参考：[3]；MAML训练预算与监督分支不同，不能据本次排名概括方法普遍优劣。')
    note(s,'内循环create_graph=True，实现精确二阶元梯度，包括卷积与BN仿射参数。测试时支持集适应无需保留二阶计算图。元训练中的query标签属于基础训练类，允许用于元目标；正式测试query标签不进入适应。测试任务结束后丢弃适应参数。')
    s=slide('完整校准在两种shot下均高于Baseline','03 / 三方法结果','每种shot各600个相同固定任务；误差线为任务均值95%区间。')
    # Native PowerPoint bars, labels and error bars are individually editable.
    palette=[design.BLUE,design.GOLD,design.TEAL]
    plot_left,plot_right,base_y,plot_h=1.0,12.1,5.68,2.95
    for tick in [0,20,40,60,80,100]:
        yy=base_y-tick/100*plot_h;design.line(s,plot_left,yy,plot_right,yy,design.LINE,.5);txt(s,str(tick),.55,yy-.12,.4,.25,10,design.MUTED)
    for j,shot in enumerate(['1','5']):
        for i,n in enumerate(MAIN):
            x=1.7+j*5.55+i*1.35;v=r[n][shot]['accuracy']*100;ci=r[n][shot]['ci95']*100
            design.box(s,x,base_y-v/100*plot_h,.92,v/100*plot_h,palette[i]);cx=x+.46;yt=base_y-(v+ci)/100*plot_h;yb=base_y-(v-ci)/100*plot_h
            design.line(s,cx,yt,cx,yb,design.INK,.8);design.line(s,cx-.1,yt,cx+.1,yt,design.INK,.8);design.line(s,cx-.1,yb,cx+.1,yb,design.INK,.8)
            txt(s,f'{v:.2f}',x-.2,yt-.39,1.4,.3,16,palette[i],True)
        txt(s,shot+'-shot',2.57+j*5.55,5.86,2.3,.35,18,design.INK,True)
    for i,n in enumerate(MAIN):
        x=1.2+i*4.02;design.box(s,x,2.16,.2,.2,palette[i]);txt(s,LABELS[n],x+.32,2.1,3.7,.36,14)
    strip(s,'相对Baseline：1-shot +11.33个百分点；5-shot +4.64个百分点。',6.28)
    note(s,'完整校准67.69%和77.81%，Baseline56.36%和73.18%，MAML49.86%和62.86%。增量使用未四舍五入的数据计算。完整校准利用无标签query与均衡先验，Baseline和MAML是归纳预测，因此整体差距不能全部归因于均值方差模块或对齐项。5-shot配对增益95%区间4.28到5.00个百分点。')
    s=slide('默认方案的5-shot均值达到82.64%','03 / 应用方案的整体表现','ResNet12＋局部匹配；独立训练与决策流程，同样使用256维主干。')
    horiz(s,[('默认局部匹配',e['regional']['test']['5']['accuracy']*100,'9A4825'),('双视图校准＋局部匹配',r['full_flip_local']['5']['accuracy']*100,design.TEAL),('完整校准',r['full']['5']['accuracy']*100,design.BLUE)],y=2.63,row_h=.8)
    txt(s,'区域集合核',.9,5.17,3.2,.45,22,'9A4825',True);txt(s,'全局／局部权重 0.8／0.2',.9,5.78,3.65,.45,15,design.MUTED)
    txt(s,'多起点原型',5.0,5.17,3.4,.45,22,'9A4825',True);txt(s,'验证锁定视图与推理规则',5.0,5.78,3.55,.45,15,design.MUTED)
    txt(s,'均衡容量分配',9.0,5.17,3.6,.45,22,'9A4825',True);txt(s,'使用无标签query结构',9.0,5.78,3.5,.45,15,design.MUTED)
    source(s,'此页比较整体效果；82.64%不能作为完整校准消融的参照。1-shot默认方案为74.37%。')
    note(s,'默认模型是当前产品选择，在当前展示的固定任务评测中均值最高。其区域集合核与校准扩展中的最佳块匹配不同。区域特征核因子可令任务表示维度增加，但主干输出仍为256维。整个方案与校准参照的训练预算、视图和决策条件不同，不以整体差距计算模块收益。')
    s=slide('五项核心消融：一次只关闭指定机制','03 / 校准策略消融','参照为完整特征校准；权重、任务与验证规则按消融定义保持一致。')
    design.table(s,['配置','1-shot（%）','5-shot（%）'],[[LABELS[n],percent(r[n]['1']['accuracy']),percent(r[n]['5']['accuracy'])] for n in ABL],.85,2.4,[6.2,2.8,2.8],.5,18,highlight=(0,))
    strip(s,'原型更新与均衡的下降较明显；微小差值需结合配对置信区间。',6.18)
    note(s,'完整67.69/77.81。去对齐67.66/77.80；去均值67.64/77.75；去方差67.58/77.74；去更新58.26/75.07；去均衡65.88/76.63。去对齐切换匹配训练的CE权重及其先验。其他项保留DA权重，分别关闭一个推理机制。去均值仍保留全体方法共同的训练特征中心化。')
    s=slide('配对统计：哪些模块贡献已有证据？','03 / 模块贡献与不确定性','5-shot：完整方案减去对应消融；横线为同任务差值的95%区间。')
    x0=4.25;scale=2.35;y0=2.55
    for tick in [0,1,2,3]:
        xx=x0+tick*scale;design.line(s,xx,2.4,xx,5.86,design.LINE if tick else design.MUTED,.8);txt(s,str(tick),xx-.12,5.99,.5,.3,12,design.MUTED)
    for i,n in enumerate(ABL[1:]):
        v=paired['full_minus_'+n]['5'];a=v['mean']*100;ci=v['ci95']*100;y=y0+i*.66;clear=a-ci>0;c=design.TEAL if clear else design.MUTED
        txt(s,LABELS[n].removeprefix('去'),.85,y-.11,2.7,.4,19,design.INK,True);design.line(s,x0+(a-ci)*scale,y+.1,x0+(a+ci)*scale,y+.1,c,2);design.dot(s,x0+a*scale,y+.1,.065,c)
        txt(s,f'{a:+.3f}',11.7,y-.1,.9,.35,15,c,True)
    txt(s,'贡献（百分点）',6.2,6.0,3.2,.35,14,design.MUTED)
    source(s,'对齐、均值、方差的区间跨零：尚不能确认稳定独立收益；未做多重比较校正。')
    note(s,'5-shot原型更新贡献2.742个百分点，区间2.443至3.041；均衡贡献1.180，区间0.910至1.450。对齐0.013、均值0.062、方差0.069的区间都跨零。诚实保留这些不确定性，避免把小幅正数当成稳定提升。1-shot的原型更新贡献约9.43个百分点，详见报告。')
    s=slide('双视图与局部匹配：同权重2×2扩展','03 / 组合实验','所有格子复用完整校准DA权重；格内为1-shot / 5-shot准确率。')
    txt(s,'不加局部匹配',4.15,2.38,3.6,.45,20,design.INK,True);txt(s,'加入局部匹配',8.48,2.38,3.6,.45,20,design.INK,True)
    for i,(label,ns) in enumerate([('单视图',['full','full_local']),('双视图',['full_flip','full_flip_local'])]):
        yy=3.12+i*1.35;txt(s,label,.92,yy+.38,2.5,.5,23,design.INK,True)
        for j,n in enumerate(ns):
            xx=3.6+j*4.4;design.box(s,xx,yy,4.05,1.1,design.PALE if n=='full_flip_local' else design.WHITE,design.LINE);txt(s,percent(r[n]['1']['accuracy'])+' / '+percent(r[n]['5']['accuracy']),xx+.24,yy+.34,3.65,.6,29,design.TEAL,True)
    strip(s,'组合配置5-shot为78.84%，比完整校准提高1.03个百分点。',6.06)
    source(s,'水平翻转视图；第三残差块局部最佳块匹配；不等同于默认方案的区域核。')
    note(s,'单视图完整67.69/77.81，双视图67.86/78.28，局部匹配68.32/78.35，组合68.39/78.84。这里没有新训练权重。组合5-shot有正向配对区间；1-shot组合差值的区间跨零，不泛化为两个设置都稳定提升。')
    s=slide('MAML适应对照：支持集更新确实起作用','03 / 元学习适应消融','相同元训练初始化，比较0步与1步支持集适应。')
    design.table(s,['设置','不适应（%）','适应1步（%）','提升（百分点）'],[[shot+'-shot',percent(r['maml_no_adapt'][shot]['accuracy']),percent(r['maml'][shot]['accuracy']),f"{paired['maml_minus_maml_no_adapt'][shot]['mean']*100:+.2f}"] for shot in ['1','5']],.85,2.55,[2.3,3.2,3.3,3.1],.85,23,highlight=(1,))
    txt(s,'验证了任务内适应的必要性',.94,5.16,11.5,.54,25,design.TEAL,True)
    txt(s,'384个元训练任务的预算有限；当前MAML低于Baseline，不能据此判定方法普遍较弱。',.96,5.91,11.4,.55,18,design.MUTED)
    note(s,'0步约20%，接近5类随机预测的参考水平；任务内更新后分别49.86%和62.86%。首层卷积与分类头均有真实参数变化。低于Baseline是当前配置和训练预算下的实测结果，不能更改或省略。后续可以在同预算下扩大元训练任务并做多种子。')
    s=slide('单次高分与固定均值可以同时成立','04 / 任务波动','600个任务的分布说明：模型相同，任务难度仍会变化。')
    design.picture(s,ASSETS/'task-distribution.png',.78,2.37,11.77,3.33)
    txt(s,'82.64%',.9,5.94,3.7,.54,29,'9A4825',True);txt(s,'默认方案5-shot均值',3.25,6.02,3.8,.4,17,design.MUTED)
    txt(s,'68.00%—93.33%',7.42,5.96,4.8,.52,27,design.TEAL,True)
    source(s,'默认5-shot的P05—P95；这是任务分布范围，不是均值95%置信区间。')
    note(s,'默认方案5-shot中位数84%，任务范围54.67%到100%，600个中94个达到90%以上。单次92%与正式均值82.64%不矛盾。一次重新采样得到更高分不表示训练变好了。正式平均应始终来自固定任务。')
    s=slide('从总分追溯到类别与每一张误判','04 / 结果诊断','同一次CPU任务：5-shot，seed=20261124；默认方案64/75＝85.33%。')
    design.picture(s,ASSETS/'confusion.png',.7,2.25,6.55,4.15)
    fd=read(WORK/'figure-data.json')
    for i,row in enumerate(fd['errors']):
        xx=7.65+(i%2)*2.37;yy=2.47+(i//2)*1.95;design.picture(s,ASSETS/f'error-{i}.jpg',xx,yy,1.23,1.23)
        txt(s,'真：'+row['truth']+'\n判：'+row['predicted'],xx,yy+1.3,2.17,.6,11.3,design.MUTED)
    source(s,'矩阵总计75、对角线64；右侧为按查询顺序选取的4张真实误判样例。')
    note(s,'每类15张，混淆矩阵与该次分类返回的数据逐条一致。图片展示帮助发现问题，不足以证明错误原因。原始图像仅84×84，放大后细节有限。模型分数未经独立校准，默认容量分配还可能改变分数argmax的标签。')
    s=slide('网站把运行结果与评测结果清楚区分','04 / Windows CPU部署','FastAPI加载本地权重，React提供分类、说明与模型对比。')
    design.picture(s,ASSETS/'website-comparison.png',.9,2.32,4.44,4.10)
    for i,(a,b) in enumerate([('图像分类','未运行时无成绩；完成后显示真实预测。'),('本次任务对比','共享同一批图片与已完成结果。'),('固定任务评测','均值、置信区间、消融与任务分布。')]):
        y=2.48+i*1.17;txt(s,f'0{i+1}',6.55,y,.65,.5,24,design.TEAL,True);txt(s,a,7.44,y,4.9,.45,22,design.INK,True);txt(s,b,7.46,y+.56,4.85,.63,16,design.MUTED)
    source(s,'界面记录日期：2026年11月29日；12个可运行配置，完整校准保留研究接口与评测参照。')
    note(s,'用户选择shot、种子、方案，后端在CPU真实编码和分类。图像分类与本次任务比较共享数据；切换任务时清空原结果。页面显示12个配置，但不意味着12个独立网络。完整校准是正式三方法和消融参照，也有真实CPU接口。')
    s=slide('本地CPU实测：准确率与耗时一起报告','04 / 部署测量','5-shot，seed=20261124；同一组25张support与75张query。')
    design.table(s,['方法','正确／总数','本次准确率','编码＋分类(s)'],[[LABELS[v['method']],f"{v['correct']}/{v['total']}",percent(v['accuracy'])+'%',f"{v['latency_ms']/1000:.2f}"] for v in e['live']],.84,2.5,[4.75,2.15,2.2,2.85],.75,20,highlight=(0,))
    txt(s,'默认方案精度较高，CPU推理开销也较大。',.98,5.53,11.4,.55,24,design.TEAL,True)
    txt(s,'单次记录不能代表稳定时延；后续应重复计时并分析缓存、视图与核计算成本。',1.0,6.12,11.4,.45,16,design.MUTED)
    source(s,'耗时包含图像编码和任务分类，不含首次模型加载、HTTP与渲染；未做手机／ARM／NPU实测。')
    note(s,'默认64/75=85.33%，约35.63秒；Baseline57/75=76%，约2.28秒；MAML48/75=64%，约4.63秒。只是同任务一次测量，不是平均、P95或严格性能基准。GPU正式评测与CPU现场分数分开；既有CPU抽查1800个预测有2处差异，尚未逐层定位，不能声称跨设备逐张完全一致。')
    s=slide('结论的适用范围与后续验证','05 / 局限与研究方向','完整校准整体有效；部分模块独立增益与跨场景推广性仍需验证。')
    for i,(a,b) in enumerate([('单训练轨迹','增加随机种子，覆盖重新训练的波动'),('无标签query与均衡先验','验证不均衡类别比例及逐张预测条件'),('MAML元训练预算','增加任务数，并进行等预算对照'),('公开基准与部署平台','独立保留集、跨域数据、CPU重复计时')]):
        y=2.44+i*.92;txt(s,f'{i+1:02d}',.82,y,.75,.45,24,design.TEAL,True);txt(s,a,1.83,y,4.2,.52,20,design.INK,True);design.chevron(s,6.1,y+.1,.22,.26);txt(s,b,6.7,y+.04,5.8,.65,18,design.MUTED);design.line(s,.82,y+.74,12.5,y+.74)
    source(s,'任务置信区间不涵盖重训随机性；测试任务存在复用，不能视为完全独立盲测。')
    note(s,'必须保留四类局限。额外强调分布对齐约束增强视图的统计，当前尚无独立跨域漂移实验；医学与工业应用只是动机。默认模型高分不保证每一个任务第一。课程要求的端侧在本项目中对应Windows本地CPU，不扩大为已完成嵌入式部署。')
    s=slide('结论：整体改进有效，模块贡献如实报告','05 / 实验结论','实验要求对应的方法、对照、消融、分析与本地部署均有记录。',True)
    items=[('方法','256维ResNet12、CE＋对齐、二阶MAML、\n均值方差校准与原型自适应。'),('结果','完整校准67.69% / 77.81%；\n默认局部匹配74.37% / 82.64%。'),('证据','原型更新和均衡贡献较明确；\n对齐、均值、方差的独立收益仍不确定。')]
    for i,(a,b) in enumerate(items):
        yy=2.45+i*1.14;txt(s,a,.88,yy,1.9,.48,25,'7BCBC5',True);txt(s,b,3.0,yy-.02,9.2,.95,23,design.WHITE)
    txt(s,'谢谢，欢迎提问',.9,6.24,11.6,.5,24,'AFC3D1')
    note(s,'总结时同时给出默认方案和完整校准方案，避免只念最高分。完整流程相对Baseline有整体收益；贡献主要来自原型更新和均衡，不能声称各模块都有显著独立收益。项目已经形成真实推理、可视化诊断、固定评测和可复核报告的完整链路。')
    s=slide('参考文献与数据来源','研究依据','论文用于说明研究范式；所有实验数值均来自本项目原始记录。')
    short=[('[1]','He et al.','Deep Residual Learning for Image Recognition. CVPR 2016.'),('[2]','Snell et al.','Prototypical Networks for Few-shot Learning. NeurIPS 2017.'),('[3]','Finn et al.','Model-Agnostic Meta-Learning. ICML 2017.'),('[4]','Yang et al.','Free Lunch for Few-shot Learning: Distribution Calibration. ICLR 2021.'),('[5]','Boudiaf et al.','Transductive Information Maximization for Few-Shot Learning. NeurIPS 2020.'),('[6]','Tian et al.','Rethinking Few-Shot Image Classification. ECCV 2020.'),('[7]','Vinyals et al.','Matching Networks for One Shot Learning. NeurIPS 2016.')]
    for i,(n,author,t) in enumerate(short):
        yy=2.33+i*.51;txt(s,n,.88,yy,.6,.32,14,design.TEAL,True);txt(s,author,1.6,yy,2.45,.35,14,design.INK,True);txt(s,t,4.1,yy,8.43,.4,12.5,design.MUTED)
    txt(s,'数据：固定任务逐图预测、训练日志、验证锁与真实CPU推理记录。',.91,6.25,11.5,.42,16,design.TEAL,True)
    note(s,'完整参考文献与arXiv标识见报告。未借用任何论文公开准确率作为项目结果。分布校准借鉴统计迁移思想，没有宣称完整复现高斯补样流程。报告与本PPT由同一组已核对数据生成。', '\n'.join(REFS))
    for sl in prs.slides:
        for sh in sl.shapes:
            assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=prs.slide_width+Inches(.02) and sh.top+sh.height<=prs.slide_height+Inches(.02)
    out=WORK/'slides.pptx';prs.save(out);save(WORK/'slides-outline.json',design.PAGES);return out

def validate():
    import fitz
    doc=Document(WORK/'report.docx');layout=read(WORK/'layout.json');prs=Presentation(WORK/'slides.pptx')
    text='\n'.join(p.text for p in doc.paragraphs)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    for number in ['82.64','77.81','74.37','67.69','78.84','56.36','73.18','49.86','62.86']:
        assert number in text,number
    for term in ['64维骨干','待补跑','尚缺256维','旧模型','新模型','增强模型','__REPORT_TOC_PLACEHOLDER__']:
        assert term not in text,term
    assert len(prs.slides)==20
    assert all(len(sl.notes_slide.notes_text_frame.text.strip())>50 for sl in prs.slides)
    assert len(doc.tables)>=15 and len(doc.inline_shapes)>=6
    toc=[p.text for p in doc.paragraphs if p.style.name.lower() in ['toc 1','toc 2']];heads={r['text']:r['page'] for r in layout['headings']}
    assert len(toc)==len(heads),(len(toc),len(heads))
    for t in toc:
        label,num=t.rsplit('\t',1);assert heads[label]==int(num),(label,num,heads.get(label))
    pages=[]
    with fitz.open(WORK/'report.pdf') as pdf:
        for i,page in enumerate(pdf):
            content=page.get_text();assert len(content.strip())>50,(i+1,'nearly empty')
            pages.append({'page':i+1,'characters':len(content),'beginning':content[:160]})
            for block in page.get_text('blocks'):
                assert block[0]>=-.5 and block[1]>=-.5 and block[2]<=page.rect.width+.5 and block[3]<=page.rect.height+.5,(i+1,block[:4])
            page.get_pixmap(matrix=fitz.Matrix(1.2,1.2)).save(WORK/f'report-{i+1:02}.png')
    e=read(WORK/'evidence.json')
    for relative,h in e['scientific_hashes'].items():assert sha(SOURCE/relative)==h,relative
    for p in [WORK/'report.docx',WORK/'slides.pptx']:
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    summary={'report_pages':len(pages),'report_tables':len(doc.tables),'report_figures':len(doc.inline_shapes),'toc_entries':len(toc),'slides':len(prs.slides),'all_slides_have_notes':True,'verified_tasks':e['verified_tasks'],'verified_predictions':e['verified_predictions'],'scientific_files_unchanged':len(e['scientific_hashes']),'pages':pages}
    save(WORK/'validation.json',summary);print(json.dumps(summary,ensure_ascii=False))
    return summary

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['all','collect','report','slides','verify','publish'],default='all');args=ap.parse_args()
    if args.stage in ['all','collect']:e=collect();figures(e)
    else:e=read(WORK/'evidence.json')
    if args.stage in ['all','report']:report(e)
    if args.stage in ['all','slides']:deck(e)
    if args.stage in ['all','verify','publish']:validate()
    if args.stage=='publish':
        assert read(WORK/'cross-material-check.json')['powerpoint_text_overflows']==0
        assert read(WORK/'slides-render/overflow.json')==[]
        for p in [DOCX,PPT]:assert sha(p)==e['input_hashes'][p.name],f'Input changed: {p.name}'
        shutil.copy2(WORK/'report.docx',DOCX);shutil.copy2(WORK/'slides.pptx',PPT)
        save(WORK/'published.json',{'files':[{'path':str(p),'sha256':sha(p)} for p in [DOCX,PPT]],'validation':read(WORK/'validation.json')})
        print('Published DOCX and PPTX')
if __name__=='__main__':main()
