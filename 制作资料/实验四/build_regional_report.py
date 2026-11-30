"""Generate the complete current lab04 report from verified evidence and authored text."""
from pathlib import Path
import json, shutil, hashlib
from report_document import build, DEST, BASENAME, ROOT
SOURCE=ROOT/'源码';DATA=SOURCE/'.local/report-regional-20261127'
E=json.loads((DATA/'evidence.json').read_bytes());L=json.loads((DATA/'live-evidence.json').read_bytes())
R={(r['method'],r['shots']):r for r in E['formal_results']['rows']}
C={(r['method'],r['shot']):r for r in E['snapshot']['comparisons']}
M={(r['id'],r['shot']):r for r in E['snapshot']['module_contrasts']['rows']}
def acc(r):return f"{100*r['accuracy']:.2f} ± {100*r['ci95']:.2f}"
def pp(x):return f'{x*100:+.2f}' if abs(x)>1e-12 else '0.00'
def pair(r,mean='paired_delta',ci='paired_ci95'):return f"{pp(r[mean])} ± {r[ci]*100:.2f}"
def P(x):return ('p',x)
def H(x):return ('h1',x)
def S(x):return ('h2',x)
def N(x):return ('note',x)
def Q(x,key=''):return ('eq',x,key)
def T(title,headers,rows,widths=None):return ('table',title,headers,rows,widths or [16.8/len(headers)]*len(headers))
def I(name,caption):return ('image','figures/'+name,caption)
DEST.mkdir(parents=True,exist_ok=True)
for name in ('live-website.png','live-result.png','live-method-comparison.png'):
    shutil.copy2(DATA/name,DEST/'figures'/name)
formal_table=[[name,acc(R[key,1]),acc(R[key,5]),setting] for key,name,setting in [('baseline','Baseline','归纳；监督表征＋最近原型'),('maml','MAML','归纳；支持集梯度适应'),('full','均值方差校准＋原型更新','转导；使用均衡query先验')]]
ablations=[('alignment_only','仅分布对齐训练'),('transform_only','仅训练类中心化'),('mean_only','均值校准'),('variance_only','方差校准'),('mean_variance','均值＋方差'),('prototype_only','原型更新＋均衡'),('full','完整校准'),('no_alignment_full','完整校准去对齐训练'),('no_transform_full','完整校准去中心化'),('unbalanced_full','完整校准去均衡先验')]
module_ids=[('alignment','对齐训练：full－无对齐'),('mean','均值：mean－中心化'),('variance','方差：mean+variance－mean'),('prototype_balanced','原型＋均衡：full－mean+variance'),('statistics_on_prototype','统计校准：full－prototype'),('balance','均衡：full－不均衡full')]
method_rows=[('graph','64维白化＋图传播'),('multiview','64维双视图校准'),('wide','128维＋度量训练'),('wideview','128维＋双视图'),('continued','128维＋续训双视图'),('regional','ResNet12＋局部匹配')]
regional=E['regional_results'];confirmation=E['confirmation']['scores']
local_pairs=[]
for name,values in [('固定验证',regional['val']),('同验证类重抽样复核',{s:confirmation[s]['winner'] for s in ('1','5')}),('固定测试',regional['test'])]:
    local_pairs.append([name,*[pair(values[s]['paired_vs_augmented'],'mean','ci95') for s in ('1','5')]])
live_by={('regional' if r['calibration']=='regional' else r['method']):r for r in L['runs']}
current_timing=[[name,f"{live_by[k]['correct']}/75",f"{live_by[k]['accuracy']*100:.1f}%",f"{live_by[k]['latency_ms']/1000:.3f}"] for k,name in [('baseline','Baseline'),('maml','MAML'),('regional','ResNet12＋局部匹配')]]
old_time=E['snapshot']['edge_benchmark']['rows']
timing_rows=[]
for key,label in [('baseline','Baseline'),('maml','MAML'),('calibrated','完整校准'),('continued','128维续训双视图')]:
    r=next(x for x in old_time if x['method']==key and x['shots']==5)
    timing_rows.append([label,f"{r['encoding_and_classification_median_ms']:.1f}",f"{r['encoding_and_classification_p95_ms']:.1f}",str(r['repetitions'])])

pages=[
[
 ('title','小样本图像分类中的特征校准与局部匹配'),
 ('meta','人工智能课程 · 实验四'),
 ('meta','第33组　软件工程5班'),
 ('meta','组长：梁镇贤　组员：陈宗波、温文辉、陈宇冲、刘亦达'),
 ('meta','报告日期：2026年11月27日'),
 H('摘要'),
 P('新类别只有少量标注时，深度网络在基础类别上形成的表征可能不适合当前任务，少数支持样本估计的类中心与方差也容易受背景、姿态和个体差异影响。本实验以mini-ImageNet为验证对象，设计轻量ResNet12监督表征基线、全网络二阶MAML以及均值方差校准和原型自适应方案，使用交叉熵与增强视图分布对齐正则训练，并通过模块消融分析不同策略的作用。'),
 P('实验采用64/16/20个互不重叠的训练、验证和测试类别，在5-way 1-shot与5-shot条件下分别评估600个固定任务，每类15张查询图像。64维骨干的Baseline准确率为45.87%和61.70%，完整校准为51.41%和64.50%，相对基线提高5.54和2.81个百分点。对齐项在本次控制实验中未体现平均准确率增益，方差校准的独立收益较小；较明显的改善来自原型更新与均衡转导的组合。'),
 P('进一步采用独立训练的256维ResNet12、空间统计特征、多视图表示和局部区域匹配，固定测试任务上的1-shot与5-shot达到74.37%和82.64%。该方案与原对照的容量、归一化和训练预算不同，因此作为独立扩展研究报告。系统已在Windows本机CPU上部署，网站执行真实推理并支持同任务比较。本报告保留负结果，区分任务平均值与单次演示，讨论均衡查询假设、重复使用公开基准及单训练轨迹的局限。'),
 N('关键词：小样本学习；ResNet12；MAML；均值方差校准；原型自适应；局部匹配；端侧部署'),
 S('报告结构'),
 N('1 研究背景与学习范式　2 数据与评测协议　3 主干网络与训练目标\n4 统计校准与原型更新　5 局部匹配扩展　6 对比结果　7 消融分析\n8 局部匹配验证与复核　9 误判与任务波动　10 部署与演示\n11 局限和后续研究　12 复现与结论　参考文献与证据索引'),
],
[
 H('1　研究背景与小样本学习范式'),
 S('1.1　问题来源与实验目标'),
 P('医疗影像标注需要专业人员，工业缺陷中的异常样本往往稀少，小众物种也难以获得均衡且大规模的标注。这些场景提出了利用少量新类样本建立分类器的需求。本实验以这些需求作为动机，采用mini-ImageNet验证方法；没有采集临床、工业或物种专用数据，也不将自然图像分类成绩直接解释为实际业务可靠性。'),
 P('小样本学习并不意味着整个系统只见过几张图片。本实验首先使用64个基础类别学习表征，测试时仅允许利用每个新类别的1张或5张支持图像及其标签。研究目标是判断训练阶段的表征约束、任务阶段的统计校准和原型更新，能否在相同任务上改善分类，并量化相应开销。'),
 S('1.2　特征分布漂移与统计估计不稳定'),
 P('特征偏移至少包含两个层面。第一，基础类训练得到的判别方向未必适用于未见类别，增强视图之间还可能存在表示不一致。第二，支持集样本极少，其均值与真实新类中心可能存在偏差；1-shot不能独立估计类内方差。因而本实验分别使用训练视图均值方差对齐、基础类统计迁移和无标签查询辅助更新。对齐正则只约束训练增强视图，不等价于已消除真实跨域分布差异。'),
 T('表1　相关学习范式及本实验的位置',['范式','基本思路','本实验采用方式与边界'],[
 ['监督表征＋度量分类','先学编码器，再按支持样本分类','Baseline采用支持均值原型；借鉴原型度量思想[2]，未称完整ProtoNet复现'],
 ['匹配与优化式元学习','跨任务学习相似性或可快速适应的初始化','匹配网络提供背景[1]；实现真正二阶MAML[3]'],
 ['分布统计迁移','借用充分标注基础类的统计量','参考分布校准[4]，实现均值与对角方差收缩；不生成高斯补样'],
 ['转导推理','联合使用整批未标注查询信息','原型更新、图传播及均衡分配；信息条件强于单张归纳预测[5]'],
 ],[3.3,4.5,9]),
 P('不同范式不存在由名称确定的强弱关系。基线用于提供参照，MAML用于比较任务适应机制；模型训练预算、输入信息和任务设定都必须随成绩说明。强表征也可能比复杂任务头更关键[6]，因此本实验同时保留核心校准研究和独立表示训练扩展。'),
],
[
 H('2　数据划分与评测协议'),
 P('采用mini-ImageNet的64/16/20类别划分，每类600张图像。类别集合在训练、验证、测试之间互斥；训练类用于权重优化和基础统计估计，验证类用于检查点与推理配置选择，测试类用于锁定配置后的评估。数据来源和组织方式见[1,7]，实际文件身份以dataset_manifest及抽样ID记录为准。'),
 T('表2　数据与任务设置',['项目','设置'],[
 ['训练 / 验证 / 测试','64 / 16 / 20类；38,400 / 9,600 / 12,000张图像'],
 ['输入与归一化','84×84 RGB；均值[0.485,0.456,0.406]、标准差[0.229,0.224,0.225]'],
 ['分类任务','5-way；每类1或5张支持图像，15张query，共75张query'],
 ['任务数量','每种shot 600个固定任务；各45,000次query预测'],
 ['配对条件','各方法使用相同类别、support ID、query ID与评分真值'],
 ['标签使用','支持标签进入分类；测试query真值只在预测完成后评分'],
 ['选择与存档','验证选择、配置锁、权重SHA256、逐任务预测分别保存'],
 ],[4.1,12.7]),
 S('2.1　指标与区间'),
 P('第e个任务准确率aₑ为正确数除以75，主指标为600个任务准确率的算术平均。各任务query数相同，因此均值也等于正确总数除以45,000；这里是预测出现次数，不能解释为45,000张不同图像。原始记录中的95%区间采用任务层面的正态近似：'),
 Q('ā = (1/E)Σ_e a_e；CI95 = ā ± 1.96 s(a_e)/√E，E=600。','accuracy'),
 P('比较方法A和B时，先计算同任务差dₑ=aₑ(A)−aₑ(B)，再对dₑ求均值和区间。这样使用了任务配对关系，不能用两个独立均值区间相减替代。表中准确率以%表示，区间半宽或差值以百分点表示。'),
 S('2.2　解释范围'),
 P('公开测试任务在多轮研究中已经反复使用，研究方向可能受到此前结果启发。本报告提供可追溯的后续优化结果，不把它称为一次完全盲测。600任务区间描述当前固定模型与图像池的任务抽样变化，不覆盖重复训练、跨域迁移及新硬件带来的不确定性。网页演示池是自包含的测试类图片子集，单次网页任务与正式全测试池均值分别报告。'),
],
[
 H('3　ResNet12主干、训练目标与MAML'),
 P('主干采用四个残差块，每块含三层3×3卷积，配合残差投影、LeakyReLU、最大池化与末端全局平均池化。按ResNet12命名习惯，1×1捷径投影不计入十二层主卷积。残差学习背景参考[8]；本实验自行实现和训练，不引用外部模型成绩替代本地结果。'),
 T('表3　实际模型规模与归一化',['用途','通道／输出维度','归一化','可学习参数'],[
 ['Baseline与核心校准','[8,16,32,64]／64维','GroupNorm(4)','130,160（含64类训练头）'],
 ['MAML','[8,16,32,64]／64维','GroupNorm(4)','126,325（含5类头）'],
 ['中间容量研究','[16,32,64,128]／128维','GroupNorm(4)','509,856'],
 ['局部匹配方案','[32,64,128,256]／256维','BatchNorm2d','骨干含训练头2,018,048；空间头476,160；合计2,494,208'],
 ],[3.2,5,3.2,5.4]),
 P('当前局部匹配骨干替换了归一化层，并使用空间特征头，不能将其视为原骨干仅打开一个推理开关。训练时BatchNorm统计来自基础类；推理时模型置eval，使用冻结统计。GroupNorm核心实验不共享query批次统计。本报告以结构、实际参数规模和CPU运行情况说明轻量化工程选择，模型容量与训练预算分别记录。'),
 S('3.1　交叉熵与分布对齐'),
 Q('L = ½[CE(fθ(a1(x)),y)+CE(fθ(a2(x)),y)] + λLalign','loss'),
 Q('Lalign = mean[(μ1−μ2)²] + mean[(v1−v2)²]。','align'),
 P('μ和v分别是训练小批次增强特征的逐维均值与总体方差。核心监督暖启动40轮，验证选择第39轮；标签平滑0.05、AdamW权重衰减0.0005。随后Baseline和aligned从同一权重各训练3轮，样本、顺序、增强、交叉熵预算一致，仅λ分别为0与0.5，形成可解释的训练对照。'),
 S('3.2　完整二阶MAML'),
 Q('θ′τ = θ − α∇θLsupport(θ)；minθ Στ Lquery(θ′τ)。','maml'),
 P('MAML从Baseline编码器初始化，重设5类头；元训练4,000任务、meta-batch 4，1-shot与5-shot交替，每类5张训练query。内循环1步、学习率0.1，外循环学习率0.0005，保留create_graph=True以计算二阶梯度。测试仅用支持标签适应5步，1/5-shot学习率分别0.025/0.05；预测query不参与适应。MAML额外元训练预算与监督分支不同，不能据本次较低成绩断言该方法普遍无效。'),
],
[
 H('4　均值方差校准与原型自适应'),
 S('4.1　基础类统计与均值收缩'),
 P('首先对编码特征作L2归一化；核心方案按验证配置使用训练类中心化与固定幂变换，本轮幂为1。对每个新类c，用支持集特征均值得到p꜀，再选取最近的K=3个基础类均值。邻域均值m꜀与方差ν꜀均来自基础训练类；ν꜀同时计入邻域类内方差及类中心之间的差异。'),
 Q('p̃_c = (1−a)p_c + a m_c。','mean'),
 S('4.2　对角方差校准'),
 P('设支持数量为n꜀，支持经验方差为s꜀²，先验强度κ=4。1-shot时自由度为0，仅使用基础类方差先验，不伪造新类经验方差。先验下界由训练统计给出，再以ρ将类条件方差向共享标量尺度收缩，抑制少量支持样本下不稳定维度的影响。'),
 Q('v̂_c = [(n_c−1)s_c² + κν_c] / [(n_c−1)+κ]。','variance'),
 Q('v_c = (1−ρ)vshared + ρ max(v̂_c,vfloor)。','blend'),
 Q('logit(q,c) = −mean_d[(z_qd−p_cd)²/v_cd] / T。','distance'),
 P('这是一种对角Mahalanobis距离式分类。本实现借鉴分布校准的统计迁移思路[4]，没有完整复现其高斯补样与逻辑回归流程，也不将“特征校准”称为已经完成概率可靠性校准。'),
 S('4.3　无标签查询辅助原型更新'),
 Q('p_c^(t+1) = [n_c p̃_c + βΣ_q w_qc z_q] / [n_c + βΣ_q w_qc]。','prototype'),
 P('每轮更新以初始校准原型为锚。w来自softmax或均衡软分配；完整流程使用每类15张query的已知均衡设定，属于转导推理。query真实标签没有进入上述计算。核心版本最终预测为分数argmax；与局部匹配版本的硬容量分配不同，均衡软质量不必产生恰好每类15个最终标签。'),
 T('表4　验证锁定的核心校准配置',['shot','均值a','方差ρ','原型β／次数','温度T','均衡'],[['1','0.10','0.40','0.15／4','0.15','是'],['5','0.05','0.10','0.15／4','0.15','是']],[1.5,2.2,2.2,4,3,3.9]),
 N('两种shot均使用K=3、κ=4、置信度阈值0；完整数值由calibration_config.json记录。'),
],
[
 H('5　ResNet12＋局部匹配扩展'),
 S('5.1　训练谱系与表示学习'),
 P('局部匹配使用[32,64,128,256]通道ResNet12，仅使用mini-ImageNet基础64类训练，不加载ImageNet或DINOv2外部预训练权重。归档谱系主要经历独立训练40轮、分类/旋转辅助续训30轮、旋转视图续训24轮及6轮小角度旋转与高斯模糊对照。另有空间度量头训练和未选中的研究分支，因此这些轮数不能作为全部搜索计算量。'),
 P('基础训练保留CE＋0.5Lalign，后期加入episodic度量损失。旋转视图阶段含类别CE、旋转联合分类、旋转预测自蒸馏及任务损失，具体目标为L=CE+0.5CErotation+0.5Ldistill+0.5Lalign+0.2Lepisode。随后control与augmented分支以相同预算续训6轮；后者增加概率0.4、幅度±12°的旋转，以及概率0.2、σ=0.8的模糊。'),
 P('提取器融合训练类内白化后的256维全局池化特征与192维空间度量特征，各占相似度权重0.5。空间描述子来自第2—4残差块的均值、标准差与压缩通道协方差，经2480→192无偏置线性头投影。该头只用基础类任务训练，并非原校准器对新类均值方差的收缩步骤。'),
 S('5.2　图像区域匹配与多起点决策'),
 P('对第三残差块的128通道特征图做3×3池化，将原图与翻转图对齐后平均，得到每张图9个区域向量。任务内区域中心化、归一化后，计算所有区域对的指数相似度并平均为图像核，再做对角归一化与对称矩阵平方根分解。'),
 Q('K_ij = (1/81)Σ_aΣ_b exp[(cos(r_ia,r_jb)−1)/0.2]。','kernel'),
 Q('z_i = [√0.8 g_i，√0.2 ℓ_i]。','fusion'),
 P('g为归一化后的多视图表示，ℓ为局部核的Gram因子；融合后进入任务内近邻平滑和7组起点的原型更新。每组更新12轮、温度0.08，支持锚权重为3；1-shot选择最佳目标值起点，5-shot按目标值加权平均。最终利用每类15个query的协议执行硬容量分配，输出可与单张最高软分数不同。'),
 T('表5　冻结推理设置',['项目','1-shot','5-shot'],[['视图','原图＋70像素中心裁剪及翻转','再加入58像素中心、4个70像素角裁剪及翻转'],['多起点规则','best','average'],['区域核','3×3；温度0.2；权重0.2','同左']],[3.3,5.5,8]),
 N('最终验证赢家为augmented_kernel，即复用图像增强分支权重再加区域匹配；新增局部监督训练分支没有被选中。其额外训练未计为当前选择的性能贡献。'),
],
[
 H('6　正式对比结果'),
 T('表6　课程核心三类方法（均值% ± 95%区间半宽，百分点）',['方法','1-shot','5-shot','推理条件'],formal_table,[4.4,3.5,3.5,5.4]),
 P('完整校准相对Baseline的配对差为'+pair(R['full',1])+'和'+pair(R['full',5])+'个百分点，两种shot的区间均高于零。MAML本次低于监督基线，可能与当前初始化、任务训练规模和适应配置有关；本实验未单独验证每个原因，结论限定在当前预算和配置。'),
 I('01_accuracy.png','图1　核心方法与独立局部匹配研究分别展示；误差线是任务均值95%区间。'),
 T('表7　后续研究方案（均值% ± 95%区间半宽，百分点）',['方案','1-shot','5-shot'],[[name,acc(C[key,1]),acc(C[key,5])] for key,name in method_rows],[7.4,4.7,4.7]),
 P('局部匹配方案在1-shot答对33,467/45,000次，在5-shot答对37,189/45,000次。相对128维续训双视图的配对差为+17.90±1.21和+13.83±0.61个百分点，但容量、归一化、训练配方、空间头与推理均同时变化，不能据此推断某一模块造成全部改善。'),
],
[
 H('7　核心校准消融与贡献分析'),
 T('表8　完整消融结果（准确率%，每种shot 600任务）',['配置','1-shot','5-shot'],[[name,f"{R[key,1]['accuracy']*100:.2f}",f"{R[key,5]['accuracy']*100:.2f}"] for key,name in ablations],[9,3.9,3.9]),
 I('02_module_effects.png','图2　指定对照条件下的模块配对差；误差线为95%区间，虚线表示零改善。'),
 P('均值收缩相对仅中心化的增益为+0.118±0.110和+0.120±0.083个百分点，效果较小。加入对角方差相对均值校准为+0.016±0.225和−0.107±0.131个百分点，区间均跨零，未能确认其独立增益。完整校准去掉训练对齐后，两种shot均值相同，说明本配置下对齐项未带来可辨认的准确率收益。'),
 P('原型更新＋均衡转导相对均值方差组合提高3.88±0.53和2.42±0.31个百分点；但它同时改变了任务内信息与分配规则，属于组合贡献。单独比较完整方案与去均衡方案，增益为1.75±0.49和1.28±0.29个百分点。由此可见，均衡任务先验是当前改善的一部分，不能把这部分收益无条件推广到真实不均衡数据。'),
 N('消融均由同任务差值计算；区间未作多重比较校正。精确数值、配对任务数与胜/平/负见随附report_evidence.json，不把微小正区间解释为普遍因果结论。'),
],
[
 H('8　局部匹配的验证选择与独立增量'),
 S('8.1　固定验证任务选择'),
 P('本轮在同一组验证任务上比较图像增强模型、旋转视图模型、局部监督模型，以及后两类区域核组合。两种shot正确总数之和最大者获选，同分时遵循预先记录的候选顺序；没有逐shot拼装两个不同骨干。结果选择augmented_kernel，验证1/5-shot为76.90%/83.60%。'),
 T('表9　区域匹配候选的固定验证均值（%）',['候选','1-shot','5-shot','结论'],[[name,f"{E['regional_lock']['candidates'][key]['1']['accuracy']*100:.2f}",f"{E['regional_lock']['candidates'][key]['5']['accuracy']*100:.2f}",comment] for key,name,comment in [('augmented','图像增强权重','同权重基准'),('rotation_views','旋转视图权重','前序对照'),('regional','局部监督训练','未选中'),('augmented_kernel','图像增强权重＋区域核','总正确数最高'),('regional_kernel','局部监督权重＋区域核','未选中')]],[7.1,2.9,2.9,3.9]),
 S('8.2　同一权重上的局部核增益'),
 T('表10　加区域核相对图像增强权重的配对差（百分点）',['任务集合','1-shot','5-shot'],local_pairs,[7.3,4.75,4.75]),
 P('在固定测试集上，区域匹配相对同权重无区域核方案提高0.44±0.52和0.46±0.17个百分点。1-shot区间跨零；5-shot区间高于零，多答对208次query。前序旋转视图方案的1-shot均值74.56%仍高于当前74.37%，差值区间跨零，因此当前方案不能表述为在所有条件下均最优。'),
 P('另从相同16个验证类重新抽取600任务/shot作描述性复核，锁定赢家不再更改。局部核增益为−0.09±0.53和+0.10±0.17个百分点，两个区间均跨零。这说明小幅局部匹配收益对任务抽样敏感；验证复核也不构成跨类别独立验证。其选择锁、原始预测和统计已核对，负结果一并报告。'),
 N('图像增强无区域核方案的正式测试为73.94%/82.18%；旋转视图方案为74.56%/82.05%。本节比较控制了区域核前的权重，不能与表7中跨容量的改善混为一谈。'),
],
[
 H('9　任务波动、类别差异与错误分析'),
 I('03_task_distribution.png','图3　ResNet12＋局部匹配的全部600任务/shot分布；没有挑选高分任务。'),
 T('表11　冻结预测的任务分布（%）',['shot','P05','中位数','P95','最低／最高','低于80%任务数'],[[s,*[f"{E['diagnostics'][s]['quantiles'][q]*100:.2f}" for q in ('p05','p50','p95')],f"{E['diagnostics'][s]['min']*100:.2f}／{E['diagnostics'][s]['max']*100:.2f}",str(E['diagnostics'][s]['under_80'])+'/600'] for s in ('1','5')],[1.4,2.1,2.4,2.1,4.5,4.3]),
 P('5-shot平均值82.64%并不保证单个任务达到80%：600任务中有182个低于80%，最低为54.67%。1-shot的任务波动更大，中位数78.67%，但均值74.37%，表明低分任务对整体表现有明显影响。上述分位数按完整固定任务集合计算，没有用于修改模型或排除困难任务。'),
 I('04_class_recall.png','图4　5-shot按query出现次数累计的类别召回率；重复图像出现不视为独立样本。'),
 P('花瓶召回率为70.20%，电吉他为74.41%，校车为93.05%。高频混淆包括沙漏→花瓶136次、花瓶→沙漏129次、胸甲→花瓶127次。相似形状、背景或有限表征可能相关，但仅凭这些计数不能证明具体错误成因。不同类别在任务中的出现次数不同，因而图4使用召回率而不只比较错误数。'),
],
[
 H('10　Windows CPU部署与真实演示'),
 S('10.1　系统组成与推理流程'),
 P('系统在本机运行FastAPI服务，React网页负责设置任务、展示支持样本、查询预测、类别分数和同任务对比。服务从演示图像池按seed采样，校验权重和配置，执行真实图像编码及分类，再读取query标签评分。浏览器未提交query标签；后台串行推理锁避免共享模型状态交错。权重随项目提供，现场运行无需重新训练。'),
 P('端侧平台为Windows 11本机CPU，当前环境Python 3.13.9、PyTorch 2.10.0+cpu，推理线程数2。训练归档来自RTX 4050 Laptop GPU和PyTorch 2.7.1+cu118，属于另一训练环境。骨干权重8,118,157字节，空间头1,926,752字节，统计变换491,433字节，三项合计约10.05 MiB；模型参数存储大小不等于推理峰值内存。'),
 I('live-method-comparison.png','图5　当前网站真实运行的同任务三方法对比；5-shot，seed=20261124。'),
 T('表12　同一网页任务的实测结果与单次编码＋分类耗时',['方法','正确／总数','本次准确率','本次耗时(s)'],current_timing,[6.4,3,3.4,4]),
 P('截图和表12来自本次报告制作时的真实HTTP推理，三种方法的支持和查询ID完全一致。局部匹配64/75，即85.3%，与该任务的命令行逐张预测一致；它不是600任务均值。当前多裁剪、空间描述子和区域核流程在CPU上计算成本明显增加。单次时间受负载和缓存状态影响，不作为稳定延迟或实时性保证。'),
 S('10.2　计时边界与展示约束'),
 P('返回的latency_ms覆盖图像编码、特征处理和分类/适应，排除模型加载与证据校验、HTTP传输、缩略图及浏览器渲染。页面总体等待可能更长。局部匹配返回真实软分数及硬容量分配标签，不把分数改成one-hot；二维PCA只作描述性投影，不冒充多起点分类边界，也不将类分数当作经独立校准的正确概率。'),
],
[
 H('10　部署测量与复现操作（续）'),
 T('表13　既有5-shot CPU基准（2026-11-25，独立于本次单次演示）',['方法','编码＋分类中位ms','P95 ms','重复次数'],timing_rows,[6.2,4.1,3.5,3]),
 P('表13各方法均重新编码图像，比较范围一致，但属于此前测量环境和系统负载。当前regional尚未完成与各对照同轮的20次计时，故没有把表12的单次时间填进表13或推断稳定速度排名。若继续开展性能优化，可单独测量冷启动、重复推理分布和峰值内存；这些是进一步工程测量，不改变当前已完成的本机部署事实。'),
 S('10.3　运行与核验'),
 P('在项目根目录双击“打开网站.cmd”，进入实验四后选择“现场推理”。默认方案为ResNet12＋局部匹配，5-shot、seed=20261124可复现本报告任务。切换Baseline或MAML进行同任务比较，评测页查看600任务均值及消融。两处准确率的统计范围不同。'),
 ('code','cd 源码\npython -B -X utf8 main.py web --port 8765\npython -B -X utf8 main.py lab04 results --track regional\npython -B -X utf8 main.py lab04 demo --track regional --shots 5 --seed 20261124 --device cpu\npython -B -X utf8 main.py lab04 verify'),
 P('命令中的verify核验核心与既有扩展发布；regional的权重、验证选择和逐任务预测由regional_web_audit单独核对。本报告制作脚本同时执行两者，并对图像增强、旋转视图对照和区域核复核的原始预测重算统计。完整数据用于重训练，不是随源码提供全部mini-ImageNet图像的承诺。'),
],
[
 H('10　部署界面与适用范围（续）'),
 I('live-website.png','图6　Windows本机部署的网页实拍；结果区与模型选择使用同一任务记录。'),
 S('10.4　当前平台的适用范围'),
 P('部署成果是本机CPU真实推理与交互展示。本实验以Windows计算机作为本地推理终端，不依赖云端推理服务；未进行手机、ARM或NPU实测。实际医疗、工业等业务还需重新验证类别分布、错误代价和不均衡条件。'),
],
[
 H('11　局限性、适用边界与后续研究'),
 S('11.1　当前结论的边界'),
 P('首先，本实验只有各训练谱系的一条执行轨迹。阶段中使用多个随机种子编号，不等于进行了多次独立重训练。置信区间只反映任务抽样，不覆盖初始化、训练顺序和优化波动。公开测试任务已多轮使用，固定验证类别也参与过多次选择，因而仍存在基准适应和选择偏差。'),
 P('其次，原型更新和局部匹配联合利用整批未标注query，硬容量分配还假设每类恰好15张查询。该条件符合当前5-way协议，但真实工业检测常见类别不均衡、异常率极低或开放集输入，不能直接沿用每类固定容量。Baseline和MAML为归纳对照，比较时必须披露信息条件差异。'),
 P('再次，64维核心对照与256维局部匹配模型在容量、归一化、训练配方和计算预算上不同。82.64%的结果证明当前整体系统在该协议下可用，不能证明均值方差模块单独带来了从61.70%到82.64%的提升。区域核的同权重增量在测试5-shot上有正区间，但在同验证类复核中跨零，也不足以支持无条件的普遍优越性。'),
 P('最后，训练增强视图均值方差一致性、基础类统计收缩和空间统计特征是三个不同机制。报告分别说明其位置；未声称它们已经消除真实跨域漂移。当前没有新的逐次训练不确定性实验或真实行业部署测试，也没有用旧多视图模型的ECE冒充regional的概率可靠性指标。'),
 S('11.2　后续研究方向'),
 P('可先在相同256维骨干、归一化与训练预算下比较普通原型、均值方差校准、多起点和局部核，进一步隔离表征与推理贡献；对新增方案预先登记任务与选择规则，保留未改善的候选。多训练轨迹与独立类别/数据集评测可扩大结论范围，但不能把未来实验写成已完成结果。'),
 P('部署侧可减少裁剪视图数量、评估空间头和区域核的时间开销，采用固定任务检验精度—延迟折中；若引入量化或其他执行平台，应单独核对预测差异。面向实际场景，优先评估不均衡query、未知类别和低置信度拒识，而不是仅追求当前均衡测试上的更高数字。'),
 S('11.3　负结果的研究价值'),
 P('对齐项平均增益接近零、方差模块区间跨零、局部监督分支未选中，均是当前实验结论的一部分。这些结果有助于明确有效条件与计算投入，不影响已经完成课程要求中的实现、比较和消融分析。'),
],
[
 H('12　结论与复现证据'),
 P('本实验完成了基于mini-ImageNet的ResNet12小样本分类、二阶MAML对照、交叉熵与分布对齐训练、均值方差校准和原型自适应，并通过同任务消融分析模块作用。64维核心方案由45.87%/61.70%提高到51.41%/64.50%，主要可辨认收益来自原型更新与均衡转导组合；并非所有模块都产生可确认的独立增益。'),
 P('在独立表示训练与局部匹配扩展中，固定测试达到74.37%/82.64%。网站已在Windows CPU部署并执行真实推理，示例任务5-shot为64/75。报告分别说明算法比较、训练预算、单任务与多任务统计以及部署测量范围；结论限定于当前数据、模型和均衡5-way条件。'),
 T('表14　课程内容与报告位置',['要求','本报告内容'],[
 ['范式梳理、CNN特征漂移与过拟合','第1章：研究动机、学习范式及两层统计问题'],
 ['ResNet12、CE＋分布对齐','第3章：结构、归一化、参数与配对训练目标'],
 ['均值方差校准＋原型更新','第4章：先验、公式、配置与标签隔离'],
 ['Baseline、MAML、校准比较','第6章：600任务均值、区间与信息条件'],
 ['消融、优劣及局限','第7—9、11章：模块配对、复核、任务波动和负结果'],
 ['端侧部署','第10章：Windows CPU服务、实拍界面、启动步骤与计时'],
 ],[6.1,10.7]),
 S('12.1　数据与实现追溯'),
 P('核心结果位于源码/outputs/lab04；regional及其验证锁位于源码/outputs/lab04_gpu_regional。report_evidence.json保存核心与网页版本指纹、输入文件SHA256、参数与图表数据、模块配对统计、重新计算的任务诊断，以及本次实时演示记录。图表来自这些数值，不在报告中手改实验分数。'),
 P('报告制作代码保存在制作资料/实验四：collect_report_evidence.py重算证据，build_report_figures.py生成统计图，build_regional_report.py组织正文，report_document.py生成Word并由同一文档导出PDF。配套Markdown便于审阅，图表保留PNG与矢量PDF。核心权重、训练脚本和冻结实验记录未因写报告而改写。'),
 S('12.2　AI辅助与署名说明'),
 P('本项目使用AI辅助代码检查、界面整理、统计复核和报告写作。实测成绩来自已有模型及实际推理，不由语言模型生成；图表根据归档数据绘制。组员信息依据项目记录列出，本报告不虚构个人分工。'),
],
[
 H('参考文献'),
 N('[1] VINYALS O, BLUNDELL C, LILLICRAP T, et al. Matching Networks for One Shot Learning[C]//Advances in Neural Information Processing Systems. 2016, 29.'),
 N('[2] SNELL J, SWERSKY K, ZEMEL R. Prototypical Networks for Few-shot Learning[C]//Advances in Neural Information Processing Systems. 2017, 30.'),
 N('[3] FINN C, ABBEEL P, LEVINE S. Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks[C]//Proceedings of the 34th International Conference on Machine Learning. PMLR, 2017, 70: 1126–1135.'),
 N('[4] YANG S, LIU L, XU M. Free Lunch for Few-shot Learning: Distribution Calibration[C]//International Conference on Learning Representations. 2021. arXiv:2101.06395.'),
 N('[5] LIU Y, LEE J, PARK M, et al. Learning to Propagate Labels: Transductive Propagation Network for Few-shot Learning[C]//International Conference on Learning Representations. 2019. arXiv:1805.10002.'),
 N('[6] TIAN Y, WANG Y, KRISHNAN D, et al. Rethinking Few-Shot Image Classification: a Good Embedding Is All You Need?[EB/OL]. arXiv:2003.11539, 2020.'),
 N('[7] LIU Y. Tools for mini-ImageNet Dataset[EB/OL]. GitHub: yaoyao-liu/mini-imagenet-tools（现重定向y2l/mini-imagenet-tools）. 访问日期：2026-11-27.'),
 N('[8] HE K, ZHANG X, REN S, et al. Deep Residual Learning for Image Recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 770–778.'),
 S('官方来源与引用边界'),
 N('MAML：proceedings.mlr.press/v70/finn17a.html\nProtoNet：proceedings.neurips.cc/paper_files/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html\nMatching Networks：proceedings.neurips.cc/paper_files/paper/2016/hash/90e1357833654983612fb05e3ec9148c-Abstract.html\n分布校准、TPN与表征研究：arxiv.org/abs/2101.06395、1805.10002、2003.11539\nResNet：openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html\n数据工具：github.com/y2l/mini-imagenet-tools'),
 P('文献用于说明学习范式和算法背景，不将其公布精度作为本项目实验分数。分布校准、ProtoNet、TPN均有各自完整训练与推理流程，本项目只在明确说明的位置借鉴相应思想。mini-ImageNet划分以本项目文件清单与实际类别隔离检查为直接证据。'),
 S('随附文件'),
 N('可编辑Word、同源PDF、Markdown正文、figures图表与真实截图、report_evidence.json数据证据、SHA256.json文件校验。证据文件用于检查数值来源及复现过程，文件校验清单不包含自身。'),
],
]

if __name__=='__main__':
    for relative,identity in E['inputs'].items():
        p=SOURCE/relative
        if hashlib.sha256(p.read_bytes()).hexdigest()!=identity['sha256']:raise ValueError('Report input changed: '+relative)
    if any(r['artifact_revision']!=E['web_revision'] for r in L['runs']):raise ValueError('Live screenshot and report model revisions differ')
    build(pages)
    # Package only report inputs used for reproducibility; exclude image base64 from live records.
    live={'captured_at':L['captured_at'],'kind':L['kind'],'shots':5,'seed':20261124,'errors':L['errors'],
      'runs':[{**r,'support':[{k:v for k,v in q.items() if k!='image'} for q in r['support']],
                    'queries':[{k:v for k,v in q.items() if k!='image'} for q in r['queries']]} for r in L['runs']]}
    evidence={**E,'live_demo':live,'report_source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('report_document.py'),Path(__file__).with_name('build_report_figures.py'),Path(__file__).with_name('collect_report_evidence.py'),Path(__file__).with_name('export_report_pdf.py'),Path(__file__).with_name('capture_report.mjs')]}}
    (DEST/'report_evidence.json').write_bytes((json.dumps(evidence,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
