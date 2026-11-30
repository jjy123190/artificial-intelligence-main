"""Produce a 256-dimensional ResNet12 report and update the user's edited slides.
Only established results are reused. No model training or dataset inference occurs.
Intermediate documents, previews and backups are placed outside deliverables.
"""
from pathlib import Path
from io import BytesIO
import copy,hashlib,importlib.util,json,math,re,shutil,sys,zipfile
import numpy as np
from PIL import Image
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm,Pt
from pptx import Presentation
from pptx.util import Inches
from pptx.dml.color import RGBColor
import report_document as word
import build_regional_slides as slides
from finalize_regional_report import update_word

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'deliverables/lab4'
WORK=ROOT/'源码/.local/deliverables-256-20261127'
ASSETS=WORK/'assets'
BASENAME='第33组_实验四_小样本学习与特征校准'
REPORT=DEST/(BASENAME+'_实验报告.docx')
PPT=DEST/(BASENAME+'_汇报.pptx')
CACHE=ROOT/'源码/.local/report-regional-20261127'
TRACKS=[('medium','初始训练方案'),('rotation','分类／旋转辅助续训'),('multiscale','多尺度视图'),('restarts','多起点原型'),('rotation_views','旋转视图续训'),('image_augmentation','图像增强（无区域核）'),('regional','图像增强＋区域核')]
FORBIDDEN=['64维','64 维','[8,16,32,64]','130,160','GroupNorm','45.87','61.70','41.88','54.89','51.41','64.50','51.21','64.38','49.66','63.22','网站方案','独立扩展方案']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save_json(p,value):Path(p).write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def pct(v):return f'{100*v:.2f}'
def stat(row):return f"{pct(row['accuracy'])} ± {pct(row['ci95'])}"

def collect():
    WORK.mkdir(parents=True,exist_ok=True);ASSETS.mkdir(parents=True,exist_ok=True)
    for p,name in [(REPORT,'report'),(PPT,'slides')]:
        backup=WORK/f'input-{name}-{sha(p)[:12]}{p.suffix}'
        if not backup.exists():shutil.copy2(p,backup)
    old=read(CACHE/'evidence.json');live=read(CACHE/'live-evidence.json')
    taskfile=ROOT/'源码/outputs/lab04/continued_episodes.json'
    tasks=read(taskfile)['episodes']
    truths={str(s):np.asarray([r['query_labels'] for r in sorted((r for r in tasks if r['shots']==s),key=lambda r:r['episode'])]) for s in [1,5]}
    for s,a in truths.items():assert a.shape==(600,75)
    data={'tracks':{},'inputs':{},'diagnostics':old['diagnostics'],'regional_audit':old['regional_audit'],'confirmation':old['confirmation'],'lock':old['regional_lock'],'live':next(r for r in live['runs'] if r['method']=='calibrated')}
    for name,label in TRACKS:
        directory=ROOT/'源码/outputs'/('lab04_gpu_'+name)
        result=read(directory/'results.json');predictions=read(directory/'test_predictions.json')
        assert result.get('external_pretraining') is False,name
        for file,digest in result['files'].items():
            p=directory/file
            assert sha(p)==digest,(name,file)
            data['inputs'][p.relative_to(ROOT).as_posix()]=digest
        plan=read(directory/'plan.json')
        assert plan.get('episode_files',plan.get('episodes',{}))['continued_episodes.json']==sha(taskfile)
        scores={}
        for shot in ['1','5']:
            pred=np.asarray(predictions[shot]);assert pred.shape==truths[shot].shape
            a=(pred==truths[shot]).mean(1);mean=float(a.mean());ci=float(1.96*a.std(ddof=1)/np.sqrt(600))
            row=result['test'][shot]
            assert abs(row['accuracy']-mean)<1e-12 and abs(row['ci95']-ci)<1e-12
            assert row['correct']==int((pred==truths[shot]).sum())
            scores[shot]=a.tolist()
        data['tracks'][name]={'label':label,'test':result['test'],'scores':scores,'result_sha256':sha(directory/'results.json')}
    paired={}
    for shot in ['1','5']:
        diff=np.array(data['tracks']['regional']['scores'][shot])-np.array(data['tracks']['image_augmentation']['scores'][shot])
        paired[shot]={'mean':float(diff.mean()),'ci95':float(1.96*diff.std(ddof=1)/np.sqrt(600)),'wins':int((diff>0).sum()),'ties':int((diff==0).sum()),'losses':int((diff<0).sum())}
        expected=data['tracks']['regional']['test'][shot]['paired_vs_augmented']
        assert all(abs(paired[shot][k]-expected[k])<1e-12 for k in paired[shot])
    data['paired']=paired
    assert data['regional_audit']['model']['parameters']==2494208
    d=ROOT/'源码/outputs/lab04_gpu_regional'
    assert sha(d/'medium.pt')==sha(ROOT/'源码/outputs/lab04_gpu_image_augmentation/medium.pt')
    assert sha(d/'spatial_metric.pt')==sha(ROOT/'源码/outputs/lab04_gpu_image_augmentation/spatial_metric.pt')
    data['same_weight_kernel_comparison']=True
    data['model_files_bytes']=sum((d/f).stat().st_size for f in ['medium.pt','spatial_metric.pt','base_transform.npz'])
    # Only display the result and support regions from the real page; omit unrelated comparison panels.
    image=Image.open(CACHE/'live-website.png')
    image.crop((500,1064,2110,1540)).save(ASSETS/'support-panel.png')
    shutil.copy2(CACHE/'live-result.png',ASSETS/'live-result.png')
    data['input_report_hash']=sha(REPORT);data['input_ppt_hash']=sha(PPT)
    save_json(WORK/'evidence-256.json',data)
    return data


def figures(e):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#6A85A1','#C79A50','#087F80']
    fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained')
    selected=['rotation_views','image_augmentation','regional'];x=np.arange(2)
    for i,name in enumerate(selected):
        r=e['tracks'][name]['test'];v=[100*r[str(s)]['accuracy'] for s in [1,5]];ci=[100*r[str(s)]['ci95'] for s in [1,5]]
        bars=ax.bar(x+(i-1)*.24,v,.23,yerr=ci,label=e['tracks'][name]['label'],color=colors[i],capsize=3)
        ax.bar_label(bars,labels=[f'{a:.2f}' for a in v],padding=5,fontsize=10)
    ax.set_xticks(x,['1-shot','5-shot']);ax.set_ylim(0,100);ax.set_ylabel('任务平均准确率（%）');ax.legend(loc='upper left',ncol=3,fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(ASSETS/'accuracy-256.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
    labels=['固定验证','同验证类重抽样复核','固定测试']
    for i,shot in enumerate(['1','5']):
        rows=[e['lock']['validation'][shot]['paired_vs_augmented'],e['confirmation']['scores'][shot]['winner']['paired_vs_augmented'],e['paired'][shot]]
        mean=[r['mean']*100 for r in rows];ci=[r['ci95']*100 for r in rows];ys=np.arange(3)+(i-.5)*.19
        ax.errorbar(mean,ys,xerr=ci,fmt='o',capsize=4,label=shot+'-shot',color=colors[i*2])
    ax.axvline(0,color='#607487',linestyle='--',linewidth=1);ax.set_yticks(np.arange(3),labels);ax.invert_yaxis();ax.set_xlabel('加入区域核的配对准确率差（百分点，95%区间）');ax.legend();ax.grid(axis='x',alpha=.15)
    fig.savefig(ASSETS/'paired-kernel.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.2),layout='constrained',sharey=True)
    for ax,shot,color in zip(axes,['1','5'],['#6A85A1','#087F80']):
        a=np.array(e['tracks']['regional']['scores'][shot])*100
        ax.hist(a,bins=np.arange(20,105,5),color=color,edgecolor='white')
        ax.axvline(a.mean(),color='#B96049',linestyle='--',label=f'均值{a.mean():.2f}%')
        ax.set_title(shot+'-shot');ax.set_xlabel('任务准确率（%）');ax.legend(fontsize=9);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('任务数');fig.savefig(ASSETS/'distribution-256.png',dpi=200);plt.close(fig)


def set_text(shape,value):
    tf=shape.text_frame
    template=copy.deepcopy(tf.paragraphs[0]._p)
    for p in list(tf._txBody):
        if p.tag.endswith('}p'):tf._txBody.remove(p)
    for text in value.split('\n'):
        para=copy.deepcopy(template)
        runs=para.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}r')
        if not runs:
            raise ValueError('Expected existing editable text run')
        r=runs[0]
        for extra in runs[1:]:para.remove(extra)
        for br in list(para.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}br')):para.remove(br)
        r.find('{http://schemas.openxmlformats.org/drawingml/2006/main}t').text=text
        tf._txBody.append(para)


def update_deck(e):
    prs=Presentation(PPT)
    assert len(prs.slides)==17,'User changed slide ordering; revise mapping before overwriting.'
    originals=[copy.deepcopy(s._element) for s in prs.slides]
    def edit(index,old,new):
        found=[sh for sh in prs.slides[index-1].shapes if sh.has_text_frame and sh.text==old]
        if not found:
            unchanged=[sh for sh in prs.slides[index-1].shapes if sh.has_text_frame and sh.text==new]
            if len(unchanged)==1:return
        assert len(found)==1,(index,old)
        set_text(found[0],new)
    def rebuild(index,title,kicker,subtitle):
        slide=prs.slides[index-1]
        set_text(slide.shapes[0],kicker);set_text(slide.shapes[1],title);set_text(slide.shapes[2],subtitle)
        for sh in list(slide.shapes)[5:]:
            sh._element.getparent().remove(sh._element)
        return slide
    # Preserve the user's typography, palette, remaining slides, layout and deleted footer/notes.
    edit(1,'二阶 MAML','原型更新')
    edit(1,'ResNet12＋局部匹配  /  独立扩展方案','256维ResNet12＋局部匹配')
    edit(1,'特征校准与局部匹配','特征统计校准与局部匹配')
    edit(2,'Baseline：冻结编码器＋原型','监督表征＋原型：基础范式')
    edit(2,'MAML：学习可快速适应的初始化','MAML：相关范式，待同骨干对照')
    s=prs.slides[3]
    updates={
        '用 ResNet12 学习基础表征':'用256维 ResNet12学习基础表征',
        '核心对照使用四个残差块，每块3层卷积；通道 [8,16,32,64]。':'统一使用四个残差块，每块3层卷积；通道 [32,64,128,256]，采用BatchNorm。',
        'L = ½ (CE₁ + CE₂) + λ L_align':'L = CE + 0.5 L_align + L_aux',
        'L_align：两种增强视图的均值差＋方差差\nBaseline：λ=0；对齐分支：λ=0.5':'L_align：训练增强视图的均值差＋方差差\nL_aux：随训练阶段加入任务、旋转及蒸馏损失',
        '130,160':'2,494,208','参数（含64类训练头）':'骨干＋空间头参数（含训练头）',
        'GroupNorm(4)\n共享暖启动后，配对训练各3轮':'骨干2,018,048  ·  空间头476,160\n仅使用mini-ImageNet基础64类训练',
    }
    for sh in s.shapes:
        if sh.has_text_frame and sh.text in updates:set_text(sh,updates[sh.text])
    for index,value in {11:'32通道',15:'64通道',19:'128通道',23:'256通道',26:'256维'}.items():set_text(s.shapes[index],value)
    # Display the statistical transform actually loaded by the 256-dimensional pipeline.
    s=rebuild(5,'从基础统计校准到任务内原型更新','04  /  方法设计','基础类拟合统计变换；任务内联合使用支持样本与无标签查询。')
    for i,(title,body,formula) in enumerate([
        ('中心化与协方差校准','训练类均值＋总／类内协方差','ẑ = norm[(z − μ_base) W]'),
        ('空间统计投影','中间特征均值、标准差与相关性','h = norm[P((d − μ_d) / σ_d)]'),
        ('原型自适应','支持锚点＋查询软分配迭代','c⁺ = norm[3Σs + Σwq]')]):
        x=.68+i*4.22;slides.box(s,x,2.45,3.93,2.67,slides.WHITE)
        slides.txt(s,f'{i+1:02d}',x+.2,2.66,.7,.55,27,slides.TEAL,True)
        slides.txt(s,title,x+.2,3.4,3.5,.5,20,slides.INK,True)
        slides.txt(s,body,x+.2,4.06,3.52,.5,13.5,slides.MUTED)
        slides.txt(s,formula,x+.2,4.65,3.55,.36,13,slides.TEAL,True)
    slides.box(s,.7,5.53,12,.75,slides.PALE)
    slides.txt(s,'原型更新12轮，软分配温度0.08；查询标签仅用于预测后的评分。',.94,5.77,11.5,.36,18,slides.TEAL,True)
    s=rebuild(6,'多起点原型降低初始化的影响','05  /  任务推理','在相同特征上建立多个初始原型，再按任务目标选择或融合。')
    for i,(a,b) in enumerate([('建立支持锚点','按支持标签对齐类别'),('构造多个起点','从查询云的密集区域初始化'),('迭代原型','均衡软分配＋支持先验'),('形成最终预测','best / average＋容量分配')]):
        x=.72+i*3.18;slides.box(s,x,2.6,2.92,2.2,slides.WHITE)
        slides.txt(s,f'{i+1:02d}',x+.18,2.85,.7,.45,24,slides.TEAL,True)
        slides.txt(s,a,x+.18,3.5,2.55,.45,20,slides.INK,True)
        slides.txt(s,b,x+.18,4.15,2.55,.48,13.5,slides.MUTED)
    slides.txt(s,'1-shot：选择最佳起点；5-shot：按任务目标加权融合。',.83,5.36,11.8,.52,23,slides.TEAL,True)
    slides.txt(s,'转导条件：使用整批无标签query，并假设各类查询数量相等。',.85,6.15,11.7,.4,17,slides.MUTED)
    s=rebuild(7,'256维ResNet12：不同配置的正式结果','06  /  实验对比','每种shot 600个固定任务；各阶段权重与训练预算存在差异。')
    variants=[('rotation_views','旋转视图续训',slides.BLUE),('image_augmentation','图像增强',slides.GOLD),('regional','图像增强＋区域核',slides.TEAL)]
    for shot,x in [(1,.73),(5,7.0)]:
        slides.txt(s,f'{shot}-shot',x,2.36,5.5,.43,23,slides.INK,True)
        bx=x+1.95;scale=3.1/100
        for i,(name,label,color) in enumerate(variants):
            y=3.25+i*.79;r=e['tracks'][name]['test'][str(shot)];a=100*r['accuracy'];ci=100*r['ci95']
            slides.txt(s,label,x,y-.02,1.87,.56,13,slides.INK,name=='regional')
            slides.box(s,bx,y+.02,3.1,.31,slides.PALEBLUE);slides.box(s,bx,y+.02,a*scale,.31,color)
            lo=bx+(a-ci)*scale;hi=bx+(a+ci)*scale
            slides.line(s,lo,y+.175,hi,y+.175,slides.INK,1.3)
            slides.line(s,lo,y+.09,lo,y+.26,slides.INK,1.1);slides.line(s,hi,y+.09,hi,y+.26,slides.INK,1.1)
            slides.txt(s,f'{a:.2f}%',bx+3.23,y-.03,.95,.38,16,color,True)
        gain=100*e['paired'][str(shot)]['mean']
        slides.txt(s,f'区域核增量 +{gain:.2f} 个百分点',x,5.75,5.7,.5,22,slides.TEAL,True)
        slides.txt(s,'相对同权重图像增强配置',x,6.34,5.7,.3,13,slides.MUTED)
    s=rebuild(8,'256维ResNet12：阶段配置与结果','07  /  方案演进','所有配置均使用同一组固定测试任务；该表展示阶段结果，单模块证据见第11页。')
    rows=[[label,*[pct(e['tracks'][name]['test'][str(shot)]['accuracy'])+'%' for shot in [1,5]]] for name,label in TRACKS]
    slides.table(s,['配置','1-shot','5-shot'],rows,.7,2.38,[3.65,1.35,1.35],.48,14,highlight=(6,))
    slides.txt(s,'相同骨干结构',7.75,2.6,4.8,.45,21,slides.INK,True)
    slides.txt(s,'各阶段均为256维ResNet12；\n检查点、训练与推理配置不同。',7.77,3.19,4.8,.85,17,slides.MUTED)
    slides.txt(s,'同权重区域核对照',7.75,4.43,4.8,.45,21,slides.INK,True)
    slides.txt(s,'图像增强与加入区域核两行\n复用相同骨干、空间头权重。',7.77,5.02,4.8,.85,17,slides.MUTED)
    edit(9,'08  /  网站推理方案 · 256维骨干','08  /  局部匹配')
    edit(9,'网站方案：256维ResNet12＋局部匹配','256维ResNet12＋局部区域匹配')
    edit(9,'独立训练256维ResNet12，结合空间统计、多视图与局部匹配；仅使用基础64类训练。','在256维骨干上组合空间统计、多视图、局部核与多起点原型。')
    edit(10,'09  /  网站方案正式结果 · 256维骨干','09  /  最终方案正式结果')
    edit(10,'网站方案：5-shot平均准确率82.64%','最终方案：5-shot平均准确率82.64%')
    edit(10,'比较边界','结果解释')
    edit(10,'容量、归一化、训练预算与64维核心对照不同。\n这些成绩体现整套方案的表现，单个区域核的贡献需另做同权重消融。','结果体现256维ResNet12完整流程的表现。\n同权重去区域核的5-shot为82.18%；局部核增量为0.46个百分点。')
    s=rebuild(14,'Windows本机CPU完成真实推理','13  /  系统部署','FastAPI服务＋React网页；展示任务、支持样本与预测结果。')
    slides.picture(s,ASSETS/'live-result.png',.74,2.48,7.02)
    slides.picture(s,ASSETS/'support-panel.png',.74,4.44,7.02)
    for i,(title,body) in enumerate([('选择任务','5-way / 1或5-shot / 固定种子'),('执行推理','加载256维ResNet12与空间头'),('查看结果','核对样本、类别与本次准确率')]):
        y=2.6+i*1.17;slides.txt(s,f'0{i+1}',8.12,y,.65,.45,21,slides.TEAL,True)
        slides.txt(s,title,8.94,y,3.6,.44,20,slides.INK,True);slides.txt(s,body,8.96,y+.58,3.63,.6,14.5,slides.MUTED)
    slides.txt(s,'Windows 11  ·  CPU  ·  2线程',8.16,6.38,4.38,.36,14,slides.TEAL,True)
    s=rebuild(15,'一次真实任务：85.3%与47.717秒','14  /  演示与效率','5-shot，seed=20261124；此页仅记录256维ResNet12＋局部匹配。')
    live=e['live']
    for i,(value,label) in enumerate([(f"{live['correct']}/{live['total']}",'本次正确／总数'),(f"{live['accuracy']*100:.1f}%",'本次任务准确率'),(f"{live['latency_ms']/1000:.3f}s",'本次编码＋分类耗时')]):
        slides.number(s,value,label,.85+i*4.2,2.7,3.8,size=39)
    slides.box(s,.8,4.65,11.75,1.08,slides.PALE)
    slides.txt(s,'600任务正式均值：82.64%\n单次演示分数与平均准确率分别展示。',1.05,4.81,11.25,.91,21,slides.TEAL,True)
    slides.txt(s,'耗时不含首次加载、HTTP和页面渲染；尚缺同硬件多次重复计时。',.88,6.17,11.65,.48,17,slides.MUTED)
    edit(16,'把本次未覆盖的条件转化为后续实验问题。','尚缺256维普通Baseline、MAML及独立去对齐／去统计校准对照。')
    edit(16,'单训练轨迹','同骨干对照')
    edit(16,'多随机种子独立重训练，估计训练波动','补齐Baseline、MAML及关键模块独立消融')
    edit(17,'结论：校准有效，贡献需要分开解释','结论：统一256维ResNet12的实验与部署')
    edit(17,'ResNet12、二阶MAML、CE＋分布对齐、\n均值方差校准、原型更新与CPU部署。','256维ResNet12、CE＋分布对齐、\n统计变换、原型更新、局部核与CPU部署。')
    edit(17,'核心校准：51.41% / 64.50%；\n独立局部匹配：74.37% / 82.64%。','1-shot：74.37%；5-shot：82.64%。\n同权重局部核5-shot增量：+0.46个百分点。')
    edit(17,'需保留','待完善')
    edit(17,'对齐与方差的独立收益有限，\n均衡先验、训练差异和计算开销影响解释。','同骨干Baseline与MAML对照尚缺；\n独立校准消融、训练波动与效率仍需验证。')
    changes=[]
    for i,(before,after) in enumerate(zip(originals,prs.slides),1):
        if before.xml!=after._element.xml:changes.append(i)
    for slide in prs.slides:
        text='\n'.join(s.text for s in slide.shapes if s.has_text_frame)
        assert not [t for t in FORBIDDEN if t in text],text
        assert not slide.notes_slide.notes_text_frame.text.strip(),'Preserve user note deletion; unexpected notes need review.'
        for sh in slide.shapes:
            assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=prs.slide_width+Inches(.02) and sh.top+sh.height<=prs.slide_height+Inches(.02)
    for slide in prs.slides:
        used={node.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed') for node in slide._element.iter() if node.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')}
        for rid,rel in list(slide.part.rels.items()):
            if rel.reltype.endswith('/image') and rid not in used:slide.part.drop_rel(rid)
    candidate=WORK/'slides-256.pptx';prs.save(candidate)
    # Reuse unchanged ZIP members from the user's document byte for byte.
    with zipfile.ZipFile(PPT) as old,zipfile.ZipFile(candidate) as new:
        content={i.filename:old.read(i.filename) for i in old.infolist()};infos={i.filename:i for i in old.infolist()}
        for name in list(content):
            if name.startswith('ppt/media/') and name not in new.namelist():
                del content[name];del infos[name]
        allowed={'[Content_Types].xml'}
        for index in changes:
            allowed|={f'ppt/slides/slide{index}.xml',f'ppt/slides/_rels/slide{index}.xml.rels'}
        for name in new.namelist():
            if name in allowed or name not in content:
                content[name]=new.read(name);infos[name]=new.getinfo(name)
    preserved=WORK/'presentation-256.pptx'
    with zipfile.ZipFile(preserved,'w') as z:
        for name,data in content.items():z.writestr(infos[name],data)
    with zipfile.ZipFile(preserved) as z:assert z.testzip() is None
    save_json(WORK/'ppt-edits.json',{'modified_slides':changes,'preserved_slide_count':len(prs.slides),'input_sha256':e['input_ppt_hash'],'candidate_sha256':sha(preserved)})
    return preserved


def build_report(e):
    doc=Document(REPORT)
    references=[p.text for p in doc.paragraphs if re.match(r'^\[[1-8]\]',p.text)]
    for node in list(doc._element.body):
        if node.tag!=qn('w:sectPr'):doc._element.body.remove(node)
    doc.styles['Normal'].paragraph_format.space_after=Pt(0)
    doc.core_properties.title='基于256维ResNet12的小样本图像分类与特征统计校准'
    doc.core_properties.subject='实验四：特征统计校准、原型自适应、局部匹配与本地部署'
    spec=importlib.util.spec_from_file_location('word_math_helpers',Path(__file__).with_name('build_report.py'))
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    sub,sup,frac=helper.sub,helper.sup,helper.fraction
    captions=[];table_index=0;figure_index=0
    def p(text):return word.para(doc,text)
    def note(text):return word.para(doc,text,9.4,False,False,6)
    def h(text,level=1):return doc.add_heading(text,level=level)
    def page():doc.add_page_break()
    def eq(*parts):
        para=helper.equation(doc,*parts);para.paragraph_format.keep_with_next=False
        return para
    def table(caption,headers,rows,widths):
        nonlocal table_index
        table_index+=1
        label=f'表{table_index}　{caption}'
        cap=word.para(doc,label,9.5,True,False,4);cap.paragraph_format.keep_with_next=True
        word.table(doc,headers,rows,widths);word.para(doc,'',4,False,False,0)
        captions.append(label)
    def image(file,caption,width=16.5):
        nonlocal figure_index
        figure_index+=1
        para=doc.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next=True;para.paragraph_format.space_after=Pt(2)
        para.add_run().add_picture(str(ASSETS/file),width=Cm(width))
        cap=note(f'图{figure_index}　{caption}');cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
    # 1 — title and abstract
    title=word.para(doc,'基于256维ResNet12的小样本图像分类\n与特征统计校准',20,True,False,12)
    title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for text in ['人工智能课程 · 实验四','第33组　软件工程5班','组长：梁镇贤　组员：陈宗波、温文辉、陈宇冲、刘亦达','报告日期：2026年11月27日']:
        para=word.para(doc,text,10.5,False,False,6);para.alignment=WD_ALIGN_PARAGRAPH.CENTER
    h('摘要')
    p('少量标注条件下，新类别的支持样本难以充分表征类内变化，基础类别学习到的特征也可能产生分布偏移。本实验以mini-ImageNet为对象，统一采用通道为[32,64,128,256]的ResNet12，围绕训练增强视图的均值方差对齐、基础类别统计变换、空间统计表示、原型自适应更新和图像局部匹配构建小样本分类流程。网络使用基础64类训练，不加载外部预训练权重；验证与测试类别分别为16类和20类。')
    p('在5-way 1-shot与5-shot条件下，每种设置使用600个固定任务，每类15张查询图像。最终方案的准确率分别为74.37%±1.22和82.64%±0.63，其中±表示任务均值95%置信区间的半宽，单位为百分点。同一图像增强权重在去掉区域核时得到73.94%和82.18%；加入区域核的配对增量分别为0.44±0.52和0.46±0.17个百分点。固定验证及同验证类重抽样复核仍存在跨零区间，表明局部核的稳定收益需要进一步验证。')
    p('系统在Windows本机CPU运行，通过网页展示真实支持样本、查询预测、准确率与耗时。固定种子的一次5-shot演示正确64/75，准确率85.3%，编码与分类耗时47.717秒；单任务结果与正式均值分别解释。报告保留阶段比较、同权重消融和负结果，并讨论均衡查询假设、训练随机性与公开基准重复使用的局限。')
    p('本报告仅使用256维骨干方案的已有记录。普通监督Baseline、MAML及关键统计校准模块的完整同骨干对照尚未建立，不能据现有阶段结果声称已验证这些比较；相应缺项在研究局限和要求核对中明确列出。')
    note('关键词：小样本学习；ResNet12；特征统计校准；均值方差对齐；原型自适应；局部匹配；端侧部署')
    page()
    title=word.para(doc,'目　录',18,True,False,16);title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph('__REPORT_TOC_PLACEHOLDER__');page()
    # 3 — theory and scope
    h('1　研究背景与小样本学习范式')
    h('1.1　任务动机与特征偏移',2)
    p('医疗影像、工业缺陷和小众物种的标注成本较高，新类别通常只有少量示例。小样本学习希望利用基础类别形成的知识，在每个新类别仅有少数标注时建立分类器。本实验以这些场景作为研究动机，使用自然图像基准mini-ImageNet完成验证，没有采集临床或工业专用数据，也不将基准精度直接解释为实际业务可靠性。')
    p('特征偏移可分为基础类表征与新类需求不匹配，以及有限支持集导致统计估计不稳定两个层面。少数样本中的背景、姿态和个体差异可能改变类中心；1-shot也无法依靠单一支持样本可靠估计类内方差。训练视图对齐抑制增强引起的表示变化，训练类统计变换调整特征尺度，转导原型更新利用整批未标注查询的结构。各机制作用不同，需要通过对应对照验证。')
    h('1.2　相关范式与本实验位置',2)
    table('相关小样本学习范式',['范式','主要思想','本报告处理'],[
        ['监督表征／度量学习','学习表示后依据支持样本距离决策','采用ResNet12、统计变换与原型；参考[1,2,6]'],
        ['优化式元学习','通过跨任务训练学习快速适应的初始化','MAML作为相关方法[3]；256维同骨干实测对照待补'],
        ['分布统计迁移','从基础类借用中心、方差或协方差信息','使用训练类中心化、监督协方差变换与空间标准化'],
        ['转导推理','联合利用当前任务的无标签查询结构','图平滑、多起点原型、均衡软分配与容量决策[5]'],
    ],[3.2,5.5,8.1])
    p('原型网络[2]提供由支持样本构造类别表示的基础思路；分布校准研究[4]启发统计迁移，但本项目没有复现该文完整的高斯补样流程。MAML具有独立的元训练和适应机制，仅讨论该范式不能替代其实测对照。表征质量可能显著影响小样本成绩[6]，因此本报告同时分析训练阶段和推理阶段配置，并区分阶段演进与单模块消融。')
    # 4 — protocol
    page();h('2　数据划分与评测协议')
    p('mini-ImageNet按64/16/20个互不重叠的训练、验证和测试类别组织，每类600张图像。训练类用于权重更新与统计量拟合，验证类用于检查点及推理配置选择，测试类用于配置锁定后的评估。实际文件身份、类别隔离和任务样本由数据清单与支持／查询ID记录确定。')
    table('数据和任务设置',['项目','设置'],[
        ['训练／验证／测试','64／16／20类；38,400／9,600／12,000张图像'],
        ['图像输入','84×84 RGB；按固定均值和标准差归一化'],
        ['任务设置','5-way；每类1或5张support，15张query；每任务75张query'],
        ['评测规模','每种shot固定600任务，各45,000次query预测'],
        ['配对比较','共享任务编号、support ID、query ID与评分真值'],
        ['标签隔离','支持标签进入分类；query真值仅在预测结束后用于评分'],
        ['转导先验','联合使用同任务无标签query，假设各类别query数量相同'],
    ],[4.1,12.7])
    h('2.1　准确率与不确定性',2)
    p('主指标为600个任务准确率的平均值。各任务均有75张query，因此均值等于正确预测总数除以45,000；45,000是预测出现次数，并非45,000张不同图片。95%置信区间采用任务层面的正态近似：')
    eq('ā = ',frac('1','600'),sub('∑','e'),sub('a','e'),';   ',sub('CI','95'),' = ā ± 1.96 ',frac('s(a)','√600'))
    p('比较两个配置时，先按同一任务计算准确率差，再计算差值均值及区间。报告以百分数展示准确率，以百分点展示差值与区间半宽。单次演示不替代正式评测；任务置信区间也不包含独立重训练带来的波动。')
    h('2.2　验证选择边界',2)
    p('最终局部匹配配置按两种shot验证任务的正确总数之和选择，同分时遵循预设候选顺序。同验证类重新抽样的复核仅衡量任务变化，不属于跨类别外部验证。公开测试任务在研究中被多轮使用，研究方向可能受先前结果影响，因此本报告不将结果称为一次完全盲测。')
    # 5 — network and training
    page();h('3　256维ResNet12与训练目标')
    h('3.1　模型结构与参数',2)
    p('主干由四个残差块组成，每块包含三层卷积，通道数为[32,64,128,256]，使用BatchNorm2d。全局池化输出256维特征，空间统计分支从中间特征提取均值、标准差和相关性，再通过学习到的空间头形成192维投影。256维描述的是骨干输出；融合后的任务表示包含额外空间与区域核特征，其总维数不固定为256。')
    table('最终方案的参数与组成',['组成','配置','可学习参数'],[
        ['ResNet12骨干及训练头','四残差块；256维输出；64类训练头','2,018,048'],
        ['空间统计头','训练类统计标准化＋192维投影','476,160'],
        ['合计','不含无参数的任务推理操作','2,494,208'],
    ],[4.5,8.3,4.0])
    note('教师要求未规定“轻量”的参数上限。本报告公开参数量、权重体积与CPU实测耗时，不以参数量单独推断实时性能。')
    h('3.2　交叉熵与均值方差对齐',2)
    p('初始40轮训练采用分类交叉熵与增强视图的统计对齐。归一化特征的均值和总体方差在训练小批次内计算，不使用验证或测试图像的标签。对齐系数为0.5；最后约20%的训练进度加入系数为0.2的小样本任务损失。初始交叉熵使用0.06标签平滑。')
    eq('L = ',sub('L','CE'),' + 0.5 ',sub('L','align'),' + ',sub('L','aux'))
    eq(sub('L','align'),' = mean[',sup(['(',sub('μ','1'),' − ',sub('μ','2'),')'],'2'),'] + mean[',sup(['(',sub('v','1'),' − ',sub('v','2'),')'],'2'),']')
    p('后续归档包含30轮分类／旋转辅助续训、24轮旋转视图续训，以及6轮小角度旋转与高斯模糊的匹配训练。续训阶段还包含联合旋转分类与蒸馏等辅助项，不能将所有阶段简化为只优化交叉熵与对齐。另有空间头训练和未选中的分支，因此这些轮数不代表全部搜索预算。训练环境为RTX 4050 Laptop GPU，本次材料整理没有重新训练。')
    p('分布对齐的实现可以核查，但目前没有完整的256维去对齐对照。因而只能说明训练采用该正则，不能把最终精度或阶段增量归因于对齐项本身。')
    # 6 — feature calibration
    page();h('4　特征统计校准与多视图表示')
    h('4.1　基础类中心化与协方差变换',2)
    p('全局特征先进行单位范数归一化，再使用训练类估计的中心和协方差变换。中心为基础训练特征均值；协方差由总协方差与类内残差协方差各占0.5融合，类内项先按迹缩放至相同总方差水平。全部统计量仅从基础类拟合，并以固定文件加载到新类任务。')
    eq(sub('z','g'),' = norm[(',sub('z','raw'),' − ',sub('μ','base'),')W]')
    eq('C = 0.5 ',sub('C','total'),' + 0.5 ',sub('C','within,scaled'),';   W = U diag[',sup('max(λ, ε)','−1/4'),']',sup('U','T'))
    p('当前统计文件的中心化强度为1，白化指数为0.5，在矩阵幂中对应特征值的−1/4次方；特征值下限抑制极小方差方向的过度放大。这是基础类协方差校准，没有在测试支持集上单独执行逐类别高斯方差补样。')
    h('4.2　空间统计标准化与投影',2)
    p('空间分支读取第2至第4残差块的特征图，提取通道空间均值、标准差及压缩通道相关性。描述向量使用训练类均值和尺度逐维标准化，经空间头投影后再归一化：')
    eq('h = norm[P(',frac([sub('d','spatial'),' − ',sub('μ','d')],sub('σ','d')),')]')
    p('全局统计变换特征与空间投影以等权平方根系数拼接，再在不同图像视图间合成。最终局部核之前的表示已经包含这些统计处理。因此，局部匹配方案可解释为在统计校准表示上继续进行任务推理，不能等同于仅改变距离度量。')
    h('4.3　视图配置',2)
    table('冻结的推理视图与规则',['shot','图像视图','原型规则'],[
        ['1-shot','原图及翻转；70像素中心裁剪及翻转','best'],
        ['5-shot','在上述视图上加入58像素中心及4个70像素角裁剪与翻转','average'],
    ],[2.0,11.8,3.0])
    p('裁剪后均缩放至84×84再由同一骨干编码。视图融合增加计算量，也改变背景与目标区域的相对影响；其效果需要与使用相同权重的视图对照一起解释。当前阶段结果不构成每种视图的独立贡献估计。')
    # 7 — prototypes and kernel
    page();h('5　原型自适应与局部区域匹配')
    h('5.1　图平滑与多起点原型',2)
    p('任务特征先归一化并以支持集和查询集合的共同均值中心化，然后构造近邻图。每个样本取最多7个相似邻居，邻居权重温度为0.12，原特征与邻域特征以0.65和0.35融合并归一化。该步骤不读取query标签，但使用整个查询批次，属于转导推理。')
    p('支持类别和提供有标签锚点，初始原型包括支持锚点及从查询密集区域构造的多个起点。每轮根据温度为0.08的相似度计算软分配，再进行32次交替行列归一化，使类别质量与均衡任务匹配。原型使用支持先验和查询加权和更新，共迭代12轮：')
    eq(sup(sub('c','k'),'(t+1)'),' = norm[3 ',sub('∑','s:y=k'),sub('z','s'),' + ',sub('∑','q'),sup(sub('w','qk'),'(t)'),sub('z','q'),']')
    p('1-shot选择熵正则聚类目标与支持项之和最大的起点；5-shot按目标值的软权重融合多起点概率。最后通过均衡容量分配输出类别，每类分配15张query。均衡假设来自任务协议，真实不均衡场景需要另行评测。')
    h('5.2　局部核与全局表示融合',2)
    p('局部描述取主干第3残差块，按3×3自适应平均池化得到9个区域，并对原图与水平翻转图对齐平均。区域在任务内中心化并归一化，用温度为0.2的指数余弦核比较两张图的所有区域对：')
    eq(sub('K','ij'),' = ',frac('1','81'),sub('∑','a'),sub('∑','b'),'exp[',frac(['cos(',sub('r','ia'),',',sub('r','jb'),') − 1'],'0.2'),']')
    p('区域核按自身对角项归一化，对称化后进行特征分解得到Gram因子。全局表示与局部因子按0.8和0.2的权重合成，再进入前述原型推理：')
    eq(sub('z','joint'),' = [√0.8 ',sub('z','global'),', √0.2 ',sub('z','local'),']')
    p('验证选择的最终候选是图像增强权重加区域核。带独立局部监督训练的候选未被选中，因此不能将最终成绩称为“局部监督训练提升”的证据。')
    # 8 — performance
    page();h('6　256维方案的正式对比结果')
    p('表5列出同一骨干结构下各阶段方案的固定测试结果。各阶段共享任务，但训练检查点、训练预算和推理规则存在差异；该表是方案演进记录，不是控制其他条件不变的逐模块消融。初始方案已经包含统计变换、空间头和验证选择的任务规则，不等同于普通监督Baseline。')
    table('同骨干结构的阶段成绩（%，均值±95%区间半宽）',['配置','1-shot','5-shot'],[
        [label,stat(e['tracks'][name]['test']['1']),stat(e['tracks'][name]['test']['5'])] for name,label in TRACKS
    ],[8.0,4.4,4.4])
    image('accuracy-256.png','代表性256维配置的正式成绩；误差线为任务均值区间。')
    p('最终方案在1-shot为33,467/45,000次预测正确，5-shot为37,189/45,000，分别得到74.37%和82.64%。它并非在每个设置都优于所有前序阶段：旋转视图续训的1-shot为74.56%。选择依据是预先定义的验证目标，不能事后按每种测试shot挑选各自最优模型来拼接成绩。')
    # 9 — controlled ablation
    page();h('7　验证选择与同权重区域核消融')
    h('7.1　验证选择与复核',2)
    p('最终候选集合包含图像增强、旋转视图、局部监督训练，以及两种加入区域核的组合。按两种shot的验证正确总数之和选择，图像增强加区域核获选。表6保留全部候选，不只列最终获选项。')
    labels={'augmented':'图像增强','rotation_views':'旋转视图','regional':'局部监督训练','augmented_kernel':'图像增强＋区域核','regional_kernel':'局部监督＋区域核'}
    table('固定验证候选（准确率%）',['候选','1-shot','5-shot'],[[labels[k],pct(v['1']['accuracy']),pct(v['5']['accuracy'])] for k,v in e['lock']['candidates'].items()],[8.0,4.4,4.4])
    h('7.2　区域核的配对增量',2)
    rows=[]
    for label,key in [('固定验证','val'),('同验证类重抽样复核','confirm'),('固定测试','test')]:
        cells=[label]
        for shot in ['1','5']:
            r=e['lock']['validation'][shot]['paired_vs_augmented'] if key=='val' else e['confirmation']['scores'][shot]['winner']['paired_vs_augmented'] if key=='confirm' else e['paired'][shot]
            cells.append(f"{r['mean']*100:+.2f} ± {r['ci95']*100:.2f}")
        rows.append(cells)
    table('保持图像增强权重不变时，加入区域核的增量（百分点）',['任务集合','1-shot','5-shot'],rows,[8.0,4.4,4.4])
    image('paired-kernel.png','区域核配对差及区间；跨零区间说明增益仍不确定。',14.5)
    note('固定测试5-shot多答对208次，配对差为+0.46个百分点；同验证类复核的增益区间跨零。不同任务集合不能合并解释为一个统一保证。')
    # 10 — errors
    page();h('8　任务波动、类别差异与错误分析')
    image('distribution-256.png','全部600任务／shot的准确率分布；不筛选高分任务。')
    table('冻结预测的任务分布（%）',['shot','P05','中位数','P95','最小／最大','低于80%'],[
        [shot,pct(e['diagnostics'][shot]['quantiles']['p05']),pct(e['diagnostics'][shot]['quantiles']['p50']),pct(e['diagnostics'][shot]['quantiles']['p95']),pct(e['diagnostics'][shot]['min'])+'／'+pct(e['diagnostics'][shot]['max']),str(e['diagnostics'][shot]['under_80'])+'/600'] for shot in ['1','5']
    ],[1.4,2.2,2.4,2.2,4.3,4.3])
    p('5-shot虽然均值为82.64%，仍有182/600个任务低于80%，最低任务准确率54.67%。网站每次抽取一组类别、支持图像和查询图像，其难度随样本变化，因此单次结果可能明显偏离正式均值。P05与P95描述任务成绩分布，不是均值置信区间。')
    p('类别层面的统计采用召回率，以该类别全部query出现次数作为分母，避免类别出现频次差异造成误读。归档5-shot预测中，沙漏→花瓶136次、花瓶→沙漏129次、胸甲→花瓶127次是较常见的混淆。形状、背景和有限支持样本可能相关，但计数与少量错误图片本身不足以证明具体原因。')
    p('演示中的类分数由真实模型计算，再由容量约束决定最终标签。二维投影只用于描述特征分布，不等价于高维多起点分类边界；类分数也未经过独立概率校准，不能直接解释为业务上的正确概率。')
    # 11 — deployment
    page();h('9　Windows CPU部署与真实演示')
    h('9.1　推理系统与样本展示',2)
    p('系统由FastAPI本地服务与React网页组成。用户指定shot和种子后，服务从演示池抽取支持与查询图像，加载已保存的ResNet12、空间头和统计变换，执行多视图编码、区域核和原型分类，最后读取query真值评分。网页展示任务样本、预测类别、正确数和实际计时，推理过程不依赖云端模型服务。')
    image('live-result.png','256维ResNet12＋局部匹配的一次真实5-shot结果。')
    image('support-panel.png','同一演示任务的支持样本区域，截取自真实网页。')
    table('归档单次演示',['项目','记录'],[
        ['任务','5-way 5-shot，seed=20261124'],['结果','64/75正确；本次准确率85.3%'],['编码＋分类耗时','47.717秒，单次测量'],['环境','Windows 11；Python 3.13.9；PyTorch 2.10.0+cpu；2线程'],['主要模型文件',f"骨干、空间头与统计变换合计{e['model_files_bytes']/1024/1024:.2f} MiB"],
    ],[5.0,11.8])
    p('计时不含首次权重加载与校验、HTTP传输和浏览器渲染，实际等待可能更长。目前没有该方案在同一硬件上的20次重复计时，因此不报告其稳定中位数或P95。本机CPU构成本次本地终端部署；手机、ARM、NPU及业务现场尚未实测。')
    # 12 — limitations, teacher requirement coverage
    page();h('10　局限性与实验要求核对')
    h('10.1　方法与结论的边界',2)
    p('当前阶段结果包含表征、训练和推理配置的共同变化。只有保持权重、数据与决策配置不变的局部核比较，才能用于估计相应模块增量。均值方差对齐、协方差变换与空间标准化已在流程中实现，但现有256维结果尚未提供这些步骤完整的独立关闭对照，因此不能宣称其各自带来了确定的提升。')
    p('教师要求包含普通ResNet Baseline、MAML与特征校准方案比较。统一到256维后，现有材料没有对应的完整三方法实测结果；阶段表中的初始方案已经含统计处理和空间度量，不能用它冒充普通Baseline，MAML的文献介绍也不能代替其训练及评测。均值方差校准在本实现中体现为训练视图对齐和训练类统计变换，与支持集类别均值、方差收缩并非同一算法。')
    table('按教师给定要求核对256维材料',['要求','当前证据与状态'],[
        ['范式梳理、特征偏移与过拟合','第1章覆盖研究背景及方法范式；实际应用场景仅作动机'],
        ['ResNet12主干与端侧部署','第3、9章给出结构、参数、Windows CPU实际推理'],
        ['CE＋分布对齐','训练代码与记录可核查；缺完整独立去对齐对照'],
        ['均值方差校准＋原型自适应','已实现视图矩对齐、训练类统计变换与原型迭代；支持集类别均值／方差收缩及独立贡献待补'],
        ['Baseline、MAML、特征校准比较','缺256维普通Baseline与MAML的统一预算实测，尚未完整满足'],
        ['相关消融与局限分析','已有同权重局部核配对消融；统计校准和原型模块独立消融仍待完善'],
    ],[5.0,11.8])
    h('10.2　后续实验方向',2)
    p('首先在同一256维骨干和统一任务上补齐普通监督Baseline、MAML及统计校准方案，记录训练预算和信息条件；其次关闭对齐、统计变换、原型更新或均衡约束开展独立消融；再次进行多随机种子训练、类别不均衡与独立保留集评估；最后以统一计时边界重复测量CPU运行，并研究减少视图或蒸馏带来的精度代价。上述项目为待完成工作，本次材料整理未执行新训练或新模型选择。')
    # 13 — conclusion and reproduction
    page();h('11　结论与复现说明')
    p('本报告统一使用256维ResNet12，构建交叉熵与增强视图统计对齐训练、基础类统计变换、空间表示、多起点原型自适应和局部区域匹配的流程。最终固定测试的1-shot与5-shot分别为74.37%和82.64%。同权重图像增强配置的5-shot为82.18%，局部核贡献为+0.46±0.17个百分点；验证复核并未在所有设置中确认稳定增益。')
    p('系统已在Windows CPU完成真实网页推理，单次演示分数与正式均值明确区分。准确率、计算开销和查询先验共同决定方法的适用条件。当前证据支持256维完整方案的表现和局部核对照；普通Baseline、MAML及统计模块独立消融仍需在同一骨干上补齐，不能通过材料整理视为已经完成。')
    h('11.1　文件与流程追溯',2)
    table('主要复现入口',['内容','项目位置'],[
        ['256维训练','源码/experiments/lab04/train_medium_gpu.py；后续rotation、augmentation训练脚本'],
        ['统计与原型推理','supervised_whitening.py、gpu_metric.py、prototype_restarts.py、regional_kernel.py'],
        ['最终权重及冻结结果','源码/outputs/lab04_gpu_regional'],
        ['同权重去区域核对照','源码/outputs/lab04_gpu_image_augmentation'],
        ['任务清单','源码/outputs/lab04/continued_episodes.json；validation任务记录'],
        ['本地演示','源码/experiments/lab04/打开网站.cmd，选择ResNet12＋局部匹配'],
    ],[4.8,12.0])
    p('正式分数由冻结逐任务预测与相同query标签重算，材料生成过程核对记录中的SHA256及任务身份。相同权重对照通过骨干和空间头文件校验确认。可编辑Word中的图表均根据这些记录生成，交付目录仅保留最终报告与汇报PPT，中间核验记录存放在项目本地制作缓存。')
    h('11.2　AI辅助与署名说明',2)
    p('本项目使用AI辅助代码检查、数据复核、材料组织和排版。实验分数来自现有训练记录与实际推理，未由语言模型生成。组员信息依据项目记录列出，不虚构个人实验分工。本轮修改仅统一材料中的研究主线，不改变已有模型权重、正式预测或网页运行逻辑。')
    # 14 — references
    page();h('参考文献')
    for text in references:word.para(doc,text,9.4,False,False,6)
    h('引用说明',2)
    p('文献用于解释学习范式和算法背景，文献公布的准确率不作为本项目成绩。MAML、分布校准和转导传播均有各自完整算法与实验条件，本报告只在明确说明的位置借鉴思想，不能将引用行为视为完成复现。mini-ImageNet的实际划分以本项目数据清单和类别隔离检查为直接证据。')
    used={node.get(qn('r:embed')) for node in doc._element.iter() if node.get(qn('r:embed'))}
    for rid,rel in list(doc.part.rels.items()):
        if rel.reltype.endswith('/image') and rid not in used:doc.part.drop_rel(rid)
    candidate=WORK/'report-256.docx';doc.save(candidate)
    details=update_word(candidate,WORK/'report-256.pdf')
    details.update({'tables':table_index,'figures':figure_index,'table_captions':captions,'candidate_sha256':sha(candidate)})
    save_json(WORK/'report-layout.json',details)
    return candidate


def validate_candidates(e):
    import fitz
    doc=Document(WORK/'report-256.docx')
    text='\n'.join(p.text for p in doc.paragraphs)+'\n'+'\n'.join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    assert not [t for t in FORBIDDEN if t in text],[t for t in FORBIDDEN if t in text]
    assert '尚未完整满足' in text and '82.64' in text
    info=read(WORK/'report-layout.json')
    headings={r['text']:r['page'] for r in info['headings']}
    toc=[p.text for p in doc.paragraphs if p.style.name.lower() in ['toc 1','toc 2']]
    assert len(toc)==len(headings),(len(toc),len(headings))
    for entry in toc:
        label,page=entry.rsplit('\t',1)
        assert headings[label]==int(page),(label,page,headings[label])
    with fitz.open(WORK/'report-256.pdf') as pdf:
        assert len(pdf)==info['pages']
        pages=[];bounds=[]
        for i,page in enumerate(pdf):
            t=page.get_text();pages.append({'page':i+1,'chars':len(t),'start':t[:115]})
            assert len(t.strip())>80,(i+1,'almost empty')
            for block in page.get_text('blocks'):
                if block[0]<0 or block[1]<0 or block[2]>page.rect.width+.5 or block[3]>page.rect.height+.5:bounds.append((i+1,block[:4]))
            if i in [0,1,4,5,6,7,8,10,11,len(pdf)-1]:page.get_pixmap(matrix=fitz.Matrix(1.3,1.3)).save(WORK/f'report-page-{i+1:02}.png')
        assert not bounds,bounds
    prs=Presentation(WORK/'presentation-256.pptx')
    ppttext='\n'.join(sh.text for slide in prs.slides for sh in slide.shapes if sh.has_text_frame)
    assert not [t for t in FORBIDDEN if t in ppttext]
    for p in [WORK/'report-256.docx',WORK/'presentation-256.pptx']:
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    result={'report_pages':info['pages'],'toc_entries':len(toc),'tables':len(doc.tables),'embedded_images':len(doc.inline_shapes),'ppt_slides':len(prs.slides),'obsolete_material_removed':True,'recorded_accuracy_recomputed':True,'pdf_text_bounds':'passed','pages':pages}
    save_json(WORK/'validation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='pages'},ensure_ascii=False))
    return result


def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['all','report','slides','verify','publish'],default='all');args=ap.parse_args()
    if args.stage in ['all','report','slides']:e=collect()
    else:e=read(WORK/'evidence-256.json')
    if args.stage in ['all','report']:figures(e);build_report(e)
    if args.stage in ['all','slides']:update_deck(e)
    if args.stage in ['all','verify','publish']:validate_candidates(e)
    if args.stage=='publish':
        assert sha(REPORT)==e['input_report_hash'],'Report changed since capture; preserve user edits.'
        assert sha(PPT)==e['input_ppt_hash'],'Slides changed since capture; preserve user edits.'
        for src,dst in [(WORK/'report-256.docx',REPORT),(WORK/'presentation-256.pptx',PPT)]:shutil.copyfile(src,dst)
        print(json.dumps({'published':[str(REPORT),str(PPT)]},ensure_ascii=False))

if __name__=='__main__':main()
