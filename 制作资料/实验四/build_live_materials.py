"""Build report and editable slides exclusively from recorded website CPU runs."""
from pathlib import Path
import base64, json, hashlib, shutil, zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.shared import Cm,Pt
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx import Presentation
from pptx.util import Inches
from PIL import Image
import report_document as word
import build_regional_slides as d
from finalize_regional_report import update_word
from live_workspace import ROOT, MATERIALS as WORK
DEST=WORK/'candidates';DEST.mkdir(exist_ok=True,parents=True);PUBLIC=ROOT/'deliverables/lab4'
BASE='实验四_小样本学习与特征校准';DOCX=DEST/(BASE+'_实验报告.docx');PPT=DEST/(BASE+'_汇报_实时推理.pptx')
IDS=['regional','baseline','maml','full','no_alignment','no_mean','no_variance','no_update','no_balance','full_flip','full_local','full_flip_local','maml_no_adapt']
NAMES=['ResNet12＋局部匹配','Baseline','MAML','完整特征校准','去分布对齐','去均值校准','去方差校准','去原型更新','去查询均衡','双视图校准','校准＋局部匹配','双视图校准＋局部匹配','MAML无任务适应'];LABEL=dict(zip(IDS,NAMES))
RUN={shot:{m:json.loads((WORK/f'builtin-{shot}-{m}.json').read_bytes()) for m in IDS} for shot in [1,5]}
UPLOAD={m:json.loads((WORK/f'upload-exact-{m}.json').read_bytes()) for m in IDS}
SHIFT=json.loads((WORK.parent/'feature-shift.json').read_bytes())
def pc(x):return f'{x*100:.2f}%'
def delta(m,ref,shot):return (RUN[shot][m]['accuracy']-RUN[shot][ref]['accuracy'])*100
def verify():
 assert SHIFT['base']['images']==38400 and SHIFT['novel']['images']==12000 and SHIFT['dimensions']==256
 assert SHIFT['base']['classes']==64 and SHIFT['novel']['classes']==20
 assert all(np.isfinite(SHIFT[k]) and SHIFT[k]>=0 for k in ('mean_gap_l2','variance_gap_rms'))
 for shot,runs in RUN.items():
  a=runs['regional']
  for m,r in runs.items():
   assert r['compute']=='live' and r['seed']==20261124 and r['shots']==shot and r['total']==75
   assert [x['id'] for x in r['support']]==[x['id'] for x in a['support']]
   assert [x['id'] for x in r['queries']]==[x['id'] for x in a['queries']]
   assert r['correct']==sum(q['correct'] for q in r['queries']) and r['accuracy']==r['correct']/75
 for m,u in UPLOAD.items():
  b=RUN[5][m]
  assert u['accuracy']==b['accuracy'] and u['checkpoint_sha256']==b['checkpoint_sha256']
  assert [u['classes'].index(next(c for c in u['classes'] if c['id']==q['predicted_id'])) for q in u['queries']]==[b['classes'].index(next(c for c in b['classes'] if c['id']==q['predicted_id'])) for q in b['queries']]

def figures():
 plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'figure.dpi':180})
 fig,ax=plt.subplots(figsize=(11,6));y=np.arange(len(IDS));a=[RUN[1][m]['accuracy']*100 for m in IDS];b=[RUN[5][m]['accuracy']*100 for m in IDS]
 ax.barh(y-.18,a,.34,color='#91b5c3',label='本次1-shot');ax.barh(y+.18,b,.34,color='#177c77',label='本次5-shot');ax.set_yticks(y,NAMES);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('准确率（%）');ax.legend();ax.spines[['top','right']].set_visible(False)
 for i,(x,z) in enumerate(zip(a,b)):ax.text(x+.5,i-.18,f'{x:.2f}',va='center',fontsize=7);ax.text(z+.5,i+.18,f'{z:.2f}',va='center',fontsize=7)
 fig.tight_layout();fig.savefig(WORK/'live-results-chart.png');plt.close(fig)
 pairs=[('no_alignment','full'),('no_mean','full'),('no_variance','full'),('no_update','full'),('no_balance','full'),('full_flip','full'),('full_local','full'),('full_flip_local','full'),('maml_no_adapt','maml')]
 fig,ax=plt.subplots(figsize=(10,5));y=np.arange(len(pairs))
 for sh,offset,color in [(1,-.18,'#91b5c3'),(5,.18,'#177c77')]:ax.barh(y+offset,[delta(m,r,sh) for m,r in pairs],.34,label=f'本次{sh}-shot',color=color)
 ax.set_yticks(y,[LABEL[m] for m,r in pairs]);ax.invert_yaxis();ax.axvline(0,color='#888',lw=.8);ax.set_xlabel('变体减参照（百分点）；一次任务实测');ax.legend();ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(WORK/'live-delta-chart.png');plt.close(fig)
 r=RUN[5]['regional'];ids=[c['id'] for c in r['classes']];mat=np.zeros((5,5),int)
 for q in r['queries']:mat[ids.index(q['target_id']),ids.index(q['predicted_id'])]+=1
 fig,ax=plt.subplots(figsize=(7,5));ax.imshow(mat,cmap='Blues');ax.set_xticks(range(5),[c['name'] for c in r['classes']],rotation=25,ha='right');ax.set_yticks(range(5),[c['name'] for c in r['classes']]);ax.set_xlabel('预测类别');ax.set_ylabel('真实类别')
 for i in range(5):
  for j in range(5):ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>8 else '#123')
 fig.tight_layout();fig.savefig(WORK/'matrix.png');plt.close(fig)
 errors=[q for q in r['queries'] if not q['correct']][:4]
 for i,q in enumerate(errors):(WORK/f'error-{i}.jpg').write_bytes(base64.b64decode(q['image'].split(',')[1]))

REFS=['He K, et al. Deep Residual Learning for Image Recognition. CVPR, 2016.','Snell J, et al. Prototypical Networks for Few-shot Learning. NeurIPS, 2017.','Finn C, et al. Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. ICML, 2017.','Yang S, et al. Free Lunch for Few-shot Learning: Distribution Calibration. ICLR, 2021.','Boudiaf M, et al. Transductive Information Maximization for Few-Shot Learning. NeurIPS, 2020.']

def report():
 doc=Document(PUBLIC/DOCX.name)
 for node in list(doc._element.body):
  if node.tag!=qn('w:sectPr'):doc._element.body.remove(node)
 doc.core_properties.author='';doc.core_properties.last_modified_by='';doc.core_properties.title='小样本图像分类与特征校准：网站实时推理实验'
 def p(t):return word.para(doc,t)
 def h(t):return doc.add_heading(t,1)
 def table(title,heads,rows,widths):word.para(doc,title,10,True,False);word.table(doc,heads,rows,widths)
 def image(file,caption,width=16):
  pp=doc.add_paragraph();pp.alignment=WD_ALIGN_PARAGRAPH.CENTER;pp.add_run().add_picture(str(WORK/file),width=Cm(width));word.para(doc,caption,9,False,False)
 def page():doc.add_page_break()
 title=word.para(doc,'小样本图像分类与特征校准',22,True,False,16);title.alignment=WD_ALIGN_PARAGRAPH.CENTER
 for t in ['人工智能课程实验四','网站实时推理与上传图片分类','2026年11月30日']:
  pp=word.para(doc,t,12,False,False,10);pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
 h('摘要')
 p('本实验围绕标注样本不足时的特征偏移、统计估计不稳定和过拟合问题，使用输出256维特征的ResNet12，比较监督Baseline、二阶MAML以及特征均值方差校准与原型自适应方案。通过交叉熵与分布对齐训练、推理阶段统计先验和无标签查询信息，构建可运行的分类系统；同时实现去模块消融、双视图与局部匹配组合以及任务适应对照。')
 p('分类成绩全部取自网站真实CPU推理：任务编号20261124，在1-shot与5-shot下各运行一次，所有13个方案在同一shot内共享支持图片与75张查询图片。默认局部匹配方案本次准确率分别为74.67%和85.33%，完整特征校准分别为77.33%和76.00%，Baseline分别为69.33%和76.00%，MAML分别为56.00%和64.00%。这些数值描述所记录任务，不能作为总体平均准确率。')
 p('网站支持自定义5类名称、每类1张或5张参考图片、1至75张待分类图片及可选真实标签。未提供标签时只输出预测；标注后才计算评分。上传同一组原始PNG图像后，13个方案的预测与内置输入逐张一致。系统部署于Windows本地CPU，结果包含类别分数、混淆矩阵、误判案例、实时方案比较及消融差值。')
 p('关键词：小样本学习；ResNet12；特征校准；原型更新；实时推理；上传图片')
 page();pp=word.para(doc,'目　录',18,True,False,16);pp.alignment=WD_ALIGN_PARAGRAPH.CENTER;p('__REPORT_TOC_PLACEHOLDER__');page()
 h('1　研究背景与学习范式')
 p('医疗影像、工业缺陷和小众物种的标注需要专业人员，难以为每个新类别收集大量样本。上述应用为本实验的现实动机，实测数据采用mini-ImageNet；本实验并未完成这些专业领域的验证。目标是在仅提供每类少量带标签参考图片的条件下识别新类别，并把预测过程部署成可操作的网站。')
 table('表1　相关小样本学习范式',['范式','核心思路','本实验对应'],[['监督迁移与度量','基础类学习表征；支持集构造类别原型','Baseline'],['优化式元学习','通过多任务训练学习便于适应的初始化','MAML与无适应对照'],['统计校准与转导推断','迁移基础类统计并利用无标签查询结构','均值、方差校准与原型更新']],[3.5,8,5])
 p(f"冻结分布对齐主干，比较训练64类（38,400张）的统计先验与测试20类全部12,000张图像。两侧均对全局特征归一化、减训练中心、再归一化；训练总体方差同时计入类内方差和类间均值差。在同一256维坐标下，均值L2距离为{SHIFT['mean_gap_l2']:.4f}，逐维总体方差差的均方根为{SHIFT['variance_gap_rms']:.6f}。这是同一数据集不同类别混合分布的描述，不是跨域性能测试，也不能证明过拟合。")
 p('另一种偏差来自有限支持图：少量图片的均值可能偏离类中心，1-shot不能独立估计类内方差。第4节用本次支持集和查询集的差异观察这一问题；模块是否改善分类另由同任务消融检验。')
 h('2　数据与实时实验协议')
 p('mini-ImageNet按64个训练类别、16个验证类别、20个测试类别划分。主干和统计先验仅来自训练类；推理规则由验证过程选择。测试真实标签仅用于预测完成后的评分，不参与特征提取、原型更新或MAML任务适应。')
 table('表2　本次实验设置',['项目','实际设置'],[['任务编号','20261124；未按本轮结果重新挑选任务'],['任务规模','5-way；每类15张查询图片，共75张'],['支持样本','1-shot为5张；5-shot为25张'],['比较范围','每种shot均运行13个方案；同shot内图片顺序一致'],['输入','84×84 RGB；主干输出256维'],['计算设备','Windows本地CPU；使用已有权重进行实际推理'],['结果口径','每种shot一次任务；准确率=正确张数/75'],['计时','图像编码与分类；不含首次加载、HTTP传输、渲染']],[4,12.5])
 p('实时推理指接收到当前图片后现场计算预测，不保证每帧或毫秒级响应。运行网站不会重新训练主干；MAML会按其方法定义在支持集执行任务内适应。一次任务的表现可能随类别组合、支持图片和查询图片变化。')
 page();h('3　ResNet12与训练目标')
 p('骨干由4个残差块构成，每块包含3层3×3卷积，通道为32、64、128、256，全局池化得到256维向量。Baseline与校准网络含64类训练头共2,018,048个参数；MAML替换为5类头后为2,002,885个参数。默认局部匹配另含476,160个空间头参数，合计2,494,208个。这里的256是输出特征维数，并非参数量。')
 p('训练损失由交叉熵分类损失与分布对齐正则构成：')
 word.math_eq(doc,'','L = L_CE + λL_align',__import__('build_report'))
 p('L_align为同一训练批两种增强视图的归一化特征均值和逐维方差的均方差之和。纯CE分支λ=0，对齐分支λ=0.75。两支共享前8轮权重与优化器状态，再分别训练12轮，保持样本顺序、增强和预算匹配，固定采用第20轮权重。实验未使用外部预训练权重。')
 h('4　均值方差校准与原型更新')
 p('先对全局特征作L2归一化，减去训练类特征中心，再归一化。支持集按类平均构成初始原型p。选取3个邻近基础类，其均值形成迁移先验μ，按0.10的权重收缩支持原型，再归一化。方差采用支持残差和4个先验自由度联合估计，并以0.20权重与共享尺度混合，加入逐维下限以避免极小尺度。')
 p('均值校准可表示为p̃=norm(0.9p+0.1μ)。用校准方差计算距离，并以温度0.12形成软分配。原型按p⁺=norm(n p̃+0.5Σwz)迭代更新8步。均衡版本执行40轮软分配归一化，利用已知各类查询数量相同的条件；关闭均衡后采用普通逐查询softmax。')
 t1,t5=[RUN[n]['full']['calibration_trace'] for n in (1,5)]
 p(f"任务20261124的完整校准实测：参考图与查询图的特征均值L2距离在1-shot、5-shot分别为{t1['mean_gap_l2']:.4f}、{t5['mean_gap_l2']:.4f}；逐维总体方差差的均方根分别为{t1['variance_gap_rms']:.6f}、{t5['variance_gap_rms']:.6f}。5-shot中，8步更新后各类原型相对初值的位移为{min(x['update_shift_l2'] for x in t5['classes']):.3f}–{max(x['update_shift_l2'] for x in t5['classes']):.3f}。这些量直接取自推理张量，不使用查询真值；它们描述任务内两批图像，不等同于训练域到测试域的漂移，也不能单独证明过拟合或准确率增益。")
 p('完整特征校准使用单视图、不加入局部匹配，作为去分布对齐、去均值、去方差、去原型更新和去查询均衡的参照。双视图与局部匹配扩展也和该完整方案比较。默认局部匹配具有独立训练与区域核决策流程，其分数不用于计算校准模块的贡献。')
 h('5　MAML与默认局部匹配')
 p('MAML从CE骨干和新5类头出发，完成6×64个元训练任务和192次外循环更新，训练保留二阶梯度；测试时用支持标签对全参数执行1步更新，学习率0.06，冻结BatchNorm统计。每个任务重新从同一初始化开始，不累积适应。“MAML无任务适应”直接使用该初始化，用于检验适应步骤。其元训练预算与监督分支不同，不能把一次排名解释为方法普遍优劣。')
 p('默认方案使用多视图全局描述、区域集合核与多初值原型。均衡任务最终采用硬容量分配，每类预测数量相同；上传普通任务关闭均衡软分配与硬容量分配，用同一骨干和核描述进行无均衡原型更新并取最大分。这个推理设置变化会明确显示，不把均衡任务的效果承诺给任意上传图像。')
 page();h('6　网站实时主方法比较')
 rows=[[LABEL[m],pc(RUN[1][m]['accuracy']),f"{RUN[1][m]['correct']}/75",pc(RUN[5][m]['accuracy']),f"{RUN[5][m]['correct']}/75"] for m in ['baseline','maml','full','regional']]
 table('表3　相同任务编号下的实际分类结果',['方案','1-shot','正确数','5-shot','正确数'],rows,[5,2.7,2,2.7,2.1])
 p('1-shot下，完整校准比Baseline高8.00个百分点，默认局部匹配比Baseline高5.33个百分点；5-shot下，完整校准与Baseline均为57/75，未体现净提升，默认局部匹配为64/75，比Baseline高9.33个百分点。MAML两种shot均低于Baseline。这些对照是真实运行结果，不能保证默认模型在每个任务都最高。')
 image('live-results-chart.png','图1　13个方案在网站当前任务上的1-shot与5-shot准确率')
 p('查询信息并不完全相同：Baseline与MAML为归纳式预测，完整校准和默认方案利用无标签查询，均衡模式还使用类别数量先验。默认模型的训练与推理预算也独立。因此总体差异是系统方案差异，不等价于单一模块的因果收益。')
 page();h('7　消融与组合实验')
 pairs=[('no_alignment','full'),('no_mean','full'),('no_variance','full'),('no_update','full'),('no_balance','full'),('full_flip','full'),('full_local','full'),('full_flip_local','full'),('full_flip_local','full_flip'),('full_flip_local','full_local'),('maml_no_adapt','maml')]
 table('表4　变体减参照的本次差值',['变体','参照','1-shot差值','5-shot差值'],[[LABEL[m],LABEL[r],f'{delta(m,r,1):+.2f} pp',f'{delta(m,r,5):+.2f} pp'] for m,r in pairs],[5.4,5,3,3.1])
 p('去掉原型更新后，1-shot少识别5张、5-shot少识别2张，分别下降6.67和2.67个百分点。去掉分布对齐后分别少识别1张和2张。去均值在1-shot不变，5-shot反而多识别1张；去方差在两种shot均未改变正确总数。去查询均衡仅在1-shot少识别1张，5-shot不变。由此不能宣称均值、方差、均衡在每次任务都带来提升。')
 p('双视图在5-shot增加1张正确预测，但在1-shot减少1张；局部匹配扩展和双视图组合也未在这两次任务中表现出一致收益。MAML无适应对照分别为19/75与21/75，任务适应分别增加23张和27张正确预测。上述差值没有跨任务置信区间，不做统计显著性结论。')
 image('live-delta-chart.png','图2　同任务实时消融差值；负值表示变体低于参照')
 page();h('8　逐类诊断与误判分析')
 image('matrix.png','图3　默认模型本次5-shot混淆矩阵：64/75，85.33%',13)
 p('木箱、花瓶、记分牌、金毛寻回犬和阿拉斯加雪橇犬分别识别正确12、13、14、13、12张，各类查询均为15张。矩阵对角线合计64，误判共11张，可与页面逐张预测核对。犬类间存在相互混淆，也有记分牌被识别为木箱的情况。图像仅84×84，背景或局部相似性可能影响预测，但这些案例不足以证明具体误差机制。')
 table('表5　本次5-shot的CPU耗时',['方案','准确率','编码与分类耗时'],[[LABEL[m],pc(RUN[5][m]['accuracy']),f"{RUN[5][m]['latency_ms']/1000:.2f}秒"] for m in ['regional','full','baseline','maml']],[7,4,5.5])
 p('计时仅为本次测量，不是平均延迟或P95。缓存、模型加载、设备负载和多视图处理均会影响用户实际等待；网站展示的编码与分类耗时不含网络和渲染。')
 page();h('9　自定义图片推理与Windows部署')
 p('系统采用React前端、FastAPI接口与本地PyTorch模型，推理不调用云端模型。用户可选内置图片或上传图片，填写5个类别名称，每类提供1张或5张示例，再上传1至75张查询图片。浏览器将图像缩放至84×84，服务器重新校验格式、维度、重复图像与支持样本数量。')
 table('表6　上传任务的处理规则',['输入条件','系统行为'],[['真实类别未知','只输出预测类别、分数和耗时，不计算准确率'],['部分图片有标签','仅以已标注图片为分母评分，标明评分数量'],['全部图片有标签','显示准确率、混淆矩阵、方案对比与实时消融'],['普通上传／单张输入','默认关闭均衡，不强制各预测类别数量相同'],['已知每类查询数相同','显式开启均衡，总查询数须为5的倍数'],['重复或损坏图片','不添加本批图片；已完成的结果仍可查看'],['切换1/5-shot','只提交当前张数；保留其余参考图，重算分类结果']],[5.8,10.7])
 p('上传同一组25张支持与75张查询原始PNG图片，并选择5-shot与均衡模式，13个方案的逐张预测与内置输入完全一致；默认方案仍为64/75。另对5张支持、1张无标签查询进行了真实CPU测试：返回预测和类别分数，准确率字段为空；该测试验证功能，不评价无标签图片的识别正确性。')
 p('由于这是闭集五分类模型，任意上传图片仍会被分到所提供的5类之一，尚未实现可靠的未知类别拒识。来源不同、分辨率改变或类别比例不均衡时，需要独立验证效果。当前实测端侧平台仅为Windows CPU（Windows 11专业版、Intel Core i5-13500H），不声称已验证移动端、ARM或NPU。')
 h('10　局限、结论与后续方向')
 p('本实验以256维ResNet12完成特征均值方差校准、原型更新、Baseline与MAML对照、模块消融和终端部署，分类成绩均来自网站实时运行。实验结论的证据范围为同一编号下各一个1-shot与5-shot任务，样本量较小，不能估计总体平均或稳定提升。')
 p('本次1-shot中完整校准高于Baseline；5-shot中二者持平，默认局部匹配最高。不同模块可能正向、无变化或负向，体现任务依赖性。后续可在保持实时执行方式的前提下，增加多组新任务与多训练种子，扩充MAML预算，评估不均衡输入、跨域图像、未知类别拒识和多设备计时。')
 p('复现方式：启动网站，选择内置图片，任务编号20261124，分别选择1-shot与5-shot，全选13个方案运行并导出；结果带模型指纹和逐张预测。自定义上传任务通过图片内容指纹确认对比输入一致，真实标签不进入预测函数。本文图表由这些返回数据计算，没有手工指定准确率。')
 h('参考文献')
 for i,ref in enumerate(REFS,1):word.para(doc,f'[{i}] {ref}',9,False,False,2)
 doc.save(WORK/'live-report.docx');update_word(WORK/'live-report.docx',WORK/'live-report.pdf');shutil.copy2(WORK/'live-report.docx',DOCX)

def deck():
 prs=Presentation();prs.slide_width=Inches(d.SW);prs.slide_height=Inches(d.SH);prs.core_properties.author='';prs.core_properties.last_modified_by='';d.PAGES.clear()
 def slide(title,kicker,sub='',note=''):
  s=d.new(prs,title,kicker,sub);d.notes(s,note or title,'网站实际CPU推理，2026-11-30；任务20261124');return s
 def lines(s,values,y=2.4):
  for i,(head,body) in enumerate(values):d.txt(s,head,.7,y+i*1.2,3,.45,21,d.TEAL,True);d.txt(s,body,3.8,y+i*1.2,8.5,.95,18)
 def table(s,heads,rows,widths,fs=16,row=.52):d.table(s,heads,rows,.65,2.3,widths,row_h=row,fs=fs)
 s=d.new(prs,'小样本图像分类与特征校准','人工智能课程实验四','ResNet12 · 均值方差校准 · 原型更新 · MAML · 上传图片实时推理',True)
 d.txt(s,'从参考图片到预测结果，全流程实际运行',.8,2.6,11.8,.7,28,d.WHITE,True)
 for x,value,label in [(0.9,'85.33%','默认方案 · 本次5-shot · 64/75'),(5,'13项','同一批图片上的方案与消融'),(9.2,'可上传','1至75张待分类图片')]:d.number(s,value,label,x,3.8,w=3.8,color='7BCBC5',size=38)
 d.source(s,'任务20261124 · Windows CPU · 所有准确率均为本次任务实测',True);d.notes(s,'首页85.33%是本次5-shot的64/75，不是总体平均。1-shot默认方案74.67%，完整校准77.33%，排名会随任务变化。','网站实际运行记录')
 s=slide('目录','汇报结构','问题 → 方法 → 真实运行 → 消融 → 上传与部署')
 table(s,['章节','内容','页码'],[['01','问题、数据与主干','03—05'],['02','校准、原型与MAML','06—07'],['03','13项实时结果与消融','08—13'],['04','诊断、上传与部署','14—17'],['05','局限、结论与文献','18—20']],[1.1,9,1.8],17,.7)
 s=slide('小样本的困难：特征偏移与统计估计','01 / 研究动机','医疗影像、工业缺陷、小众物种是应用动机；实测数据为mini-ImageNet',f"冻结DA的256维主干。训练64类、每类600张，由类均值和总体方差合并计算（同时包含类内和类间项）；对测试20类、每类600张逐图提取同坐标的特征。均值L2距离{SHIFT['mean_gap_l2']:.4f}，逐维总体方差差的均方根{SHIFT['variance_gap_rms']:.6f}。这只是类混合分布差异，不能证明过拟合或净增益；第6页的支持–查询诊断是另一项测量。")
 lines(s,[('训练类 → 未见类',f"64类对20类：均值距离 {SHIFT['mean_gap_l2']:.4f}，方差差异 RMS {SHIFT['variance_gap_rms']:.6f}。"),('支持样本不足','1-shot无法估计类内方差；单次任务的偏差不等于训练到测试的偏移。'),('方法对照','Baseline度量分类、MAML任务适应、统计校准与原型更新。')])
 s=slide('用网站当前输入完成真实比较','01 / 实验协议','任务20261124；1-shot与5-shot各运行一次，不作总体均值解释')
 table(s,['项目','设置'],[['类别划分','训练64 / 验证16 / 测试20'],['同任务比较','每种shot下13个方案共享图片与顺序'],['输入规模','5类；每类1或5张支持图；每类15张查询图'],['统计','每任务75张查询；正确数/75'],['标签边界','支持标签参与预测，查询真值仅在预测后评分']],[3.1,8.8],17,.65)
 s=slide('ResNet12与交叉熵＋分布对齐','02 / 模型设计','4个残差块 × 3层卷积；通道32 → 64 → 128 → 256')
 d.txt(s,'L = L_CE + λ L_align',.8,2.6,10,.8,33,d.TEAL,True)
 lines(s,[('训练控制','共享前8轮，再各训练12轮；样本、增强与预算匹配。'),('对齐项','两种增强视图的特征均值、方差MSE；λ=0或0.75。'),('模型规模','Baseline/校准 2,018,048（含训练头）；MAML 2,002,885；默认方案含空间头 2,494,208。')],3.65)
 t1,t5=[RUN[n]['full']['calibration_trace'] for n in (1,5)]
 s=slide('均值、方差与原型自适应','02 / 完整特征校准','单视图完整校准是模块消融的实时参照', f"比较当前参考图与无标签查询图；不是训练域和测试域。两组任务的方差差异均方根分别为 {t1['variance_gap_rms']:.6f}、{t5['variance_gap_rms']:.6f}。5-shot各类原型的更新位移为0.214至0.384；这些距离不是准确率。")
 lines(s,[('均值收缩','3个邻近基础类；p̃ = norm(0.9p + 0.1μ)。'),('方差校准','4个先验自由度；共享尺度与类内估计按0.20融合。'),('原型更新','无标签query加权8步；温度0.12；均衡可独立关闭。')])
 d.txt(s,f"本次支持–查询均值距离（L2）：1-shot {t1['mean_gap_l2']:.4f}　｜　5-shot {t5['mean_gap_l2']:.4f}",.72,6.04,11.9,.47,17,d.TEAL,True)
 s=slide('MAML与默认局部匹配','02 / 对照方案','同为256维骨干，训练与决策条件分别说明')
 lines(s,[('MAML','384个元任务，二阶训练；支持集1步全参数适应。'),('默认局部匹配','多视图、区域集合核与多初值原型；均衡任务按容量分配。'),('可比边界','Baseline/MAML归纳预测；校准利用查询特征；预算不同。')])
 s=slide('本次主方法结果','03 / 真实CPU推理','同shot内使用相同支持与查询图片；每项75张查询')
 table(s,['方案','1-shot','5-shot'],[[LABEL[m],pc(RUN[1][m]['accuracy']),pc(RUN[5][m]['accuracy'])] for m in ['baseline','maml','full','regional']],[6.1,2.9,2.9],20,.75)
 d.source(s,'1-shot完整校准与去均值、去方差并列最高；5-shot默认局部匹配最高。不能保证同一方案每次领先。')
 s=slide('完整13项方案都实际运行','03 / 全部对比','准确率只对应当前任务，支持导出逐张预测')
 d.picture(s,WORK/'live-results-chart.png',1.45,2.12,10.3,4.55)
 s=slide('校准消融：去模块后是否改变预测','03 / 校准策略','参照：完整特征校准；差值为变体减参照')
 table(s,['关闭模块','1-shot差值','5-shot差值'],[[LABEL[m],f'{delta(m,"full",1):+.2f} pp',f'{delta(m,"full",5):+.2f} pp'] for m in ['no_alignment','no_mean','no_variance','no_update','no_balance']],[6.1,2.9,2.9],18,.65)
 d.source(s,'原型更新在本次两种shot都有贡献；均值、方差、均衡并非每次都提升。')
 s=slide('多视图与局部匹配的组合','03 / 组合消融','以同权重完整校准为参照，不以默认模型计算模块贡献')
 table(s,['配置','1-shot','5-shot'],[[LABEL[m],pc(RUN[1][m]['accuracy']),pc(RUN[5][m]['accuracy'])] for m in ['full','full_flip','full_local','full_flip_local']],[6.1,2.9,2.9],19,.75)
 d.source(s,'本次双视图在5-shot多对1张，在1-shot少对1张；组合没有稳定增益结论。')
 s=slide('MAML任务适应产生了什么变化','03 / 元学习对照','使用相同元训练初始化，比较是否执行支持集更新')
 table(s,['条件','1-shot','5-shot'],[['执行1步任务适应','42/75 · 56.00%','48/75 · 64.00%'],['不进行任务适应','19/75 · 25.33%','21/75 · 28.00%'],['正确图片增加','23张','27张']],[5.3,3.3,3.3],19,.9)
 d.source(s,'预算较小且仅当前任务，不把MAML低于Baseline概括为方法本身无效。')
 s=slide('实时消融的解释范围','03 / 差值诊断','本次差值没有跨任务置信区间，不作显著性结论')
 d.picture(s,WORK/'live-delta-chart.png',1,2.2,11.2,4.4)
 s=slide('从85.33%追溯到具体误判','04 / 结果诊断','本次5-shot：64张正确、11张错误')
 d.picture(s,WORK/'matrix.png',.6,2.1,6.6,4.5)
 r=RUN[5]['regional'];names={c['id']:c['name'] for c in r['classes']}
 for i,q in enumerate([q for q in r['queries'] if not q['correct']][:4]):
  x=7.5+(i%2)*2.4;y=2.25+(i//2)*2.1;d.picture(s,WORK/f'error-{i}.jpg',x,y,1.2,1.2);d.txt(s,'真：'+names[q['target_id']]+'\n判：'+names[q['predicted_id']],x,y+1.25,2.3,.75,11)
 s=slide('上传图片，建立自己的五分类任务','04 / 操作流程','每类1或5张参考图，1至75张待分类图；支持单张预测')
 lines(s,[('① 定义类别','填写5类名称，按类上传参考图片。'),('② 提交查询','选择待分类图片；真实类别可不填。'),('③ 查看结果','实际推理后展示预测分数；有标签才计算准确率。')])
 d.source(s,'默认关闭查询均衡；仅在确认每类查询数相同时启用。图片发送到本机服务。')
 s=slide('上传入口与内置输入逐张一致','04 / 功能验证','同一组原始PNG图片、相同权重、相同均衡设置')
 table(s,['检查','实际结果'],[['25张支持＋75张查询','13个方案逐张预测与内置输入一致'],['默认模型','两条输入路径均为64/75，85.33%'],['无标签单张图片','返回类别与分数；准确率为空'],['损坏／重复图片','拒绝运行并给出原因'],['标签隔离','查询标签不进入预测函数，只用于评分']],[5.5,6.4],17,.65)
 s=slide('Windows CPU部署与实际耗时','04 / 本地终端','Windows 11 专业版 · Intel Core i5-13500H · 本机推理，无云端分类服务')
 table(s,['方案','本次5-shot','编码＋分类'],[[LABEL[m],pc(RUN[5][m]['accuracy']),f"{RUN[5][m]['latency_ms']/1000:.2f}秒"] for m in ['regional','full','baseline','maml']],[6.1,2.9,2.9],19,.75)
 d.source(s,'单次计时；不含首次加载、HTTP和渲染。未做手机、ARM或NPU实测。')
 s=slide('局限与下一步验证','05 / 研究边界','一次任务实测能够验证操作与结果，尚不足以估计泛化水平')
 lines(s,[('任务样本少','两种shot各一次；可继续从网站运行更多新任务。'),('输入假设','普通上传关闭均衡；5类闭集，不支持可靠未知类别拒识。'),('训练与设备','单训练轨迹、MAML预算不同；跨域和多设备效果待验证。')])
 s=slide('完成了什么，观察到了什么','05 / 结论','分类成绩可追溯到网站返回的逐张预测')
 lines(s,[('方案实现','ResNet12、CE＋对齐、均值方差校准、原型更新与MAML。'),('实验观察','1-shot校准优于Baseline；5-shot持平；默认5-shot最高。'),('系统交付','13项实时比较、消融、诊断图、上传输入与本机CPU部署。')])
 s=slide('参考文献与复现','05 / 文献依据','任务20261124 → 分别运行1-shot/5-shot → 全选13项 → 导出结果')
 for i,t in enumerate(REFS,1):d.txt(s,f'[{i}] '+t,.75,2.3+(i-1)*.73,11.8,.65,15)
 d.source(s,'演示与报告均使用实际推理；随机更换任务后，准确率和排名可能变化。')
 prs.save(WORK/'live-deck.pptx');shutil.copy2(WORK/'live-deck.pptx',PPT)
 (WORK/'slide-notes.json').write_text(json.dumps(d.PAGES,ensure_ascii=False,indent=2),encoding='utf-8')

def clean(path):
 temp=path.with_suffix('.clean'+path.suffix)
 with zipfile.ZipFile(path) as a,zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as b:
  for info in a.infolist():
   if 'thumbnail' in info.filename.lower():continue
   data=a.read(info.filename)
   if info.filename.endswith('.rels'):
    import re
    data=re.sub(rb'<Relationship[^>]*thumbnail[^>]*/>',b'',data)
   b.writestr(info,data)
 temp.replace(path)

def main():
 verify();figures();report();deck()
 for path in [DOCX,PPT]:clean(path)
 summary={'report':str(DOCX),'ppt':str(PPT),'slides':20,'source':'live CPU inference only','task':20261124,'methods':13,'shots':[1,5], 'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [DOCX,PPT]}}
 (WORK/'materials.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
