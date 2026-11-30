"""Build report figures from audited measurements (never change model outputs)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'源码';DATA=SOURCE/'.local/report-regional-20261127'
DEST=ROOT/'deliverables/lab4/实验报告/figures';DEST.mkdir(parents=True,exist_ok=True)
E=json.loads((DATA/'evidence.json').read_bytes())
FONT=FontProperties(fname='C:/Windows/Fonts/simhei.ttf')
plt.rcParams.update({'font.family':FONT.get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','figure.facecolor':'white','axes.labelcolor':'#253347','text.color':'#253347','xtick.color':'#253347','ytick.color':'#253347'})
BLUE='#335E82';ORANGE='#A85936';GRAY='#728395'
def save(fig,name):
    fig.savefig(DEST/(name+'.png'),dpi=220,bbox_inches='tight')
    fig.savefig(DEST/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)
rows={(r['method'],r['shot']):r for r in E['snapshot']['comparisons']}
# Explicitly separate different capacity/budget experiments.
fig,axes=plt.subplots(1,2,figsize=(10.5,3.2),gridspec_kw={'width_ratios':[3,1.25]},sharey=True)
for ax,methods,labels,title in [(axes[0],['baseline','maml','full'],['Baseline','MAML','均值方差校准\n＋原型更新'],'核心实验：64维骨干'),(axes[1],['regional'],['ResNet12\n＋局部匹配'],'独立扩展：256维骨干')]:
    x=np.arange(len(methods));w=.32
    for offset,shot,color in [(-w/2,1,BLUE),(w/2,5,ORANGE)]:
        vals=[rows[(m,shot)]['accuracy']*100 for m in methods];errs=[rows[(m,shot)]['ci95']*100 for m in methods]
        bars=ax.bar(x+offset,vals,w,color=color,label=f'{shot}-shot',yerr=errs,capsize=3,error_kw={'elinewidth':1})
        for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+2.3,f'{v:.2f}',ha='center',fontsize=10)
    ax.set_xticks(x,labels);ax.set_title(title,fontsize=12,pad=15);ax.set_ylim(0,100);ax.set_yticks(range(0,101,20));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axes[0].set_ylabel('任务平均准确率（%）');axes[0].legend(loc='upper left',frameon=False,ncol=2)
fig.tight_layout();save(fig,'01_accuracy')
# Pairwise module effects; zero line is essential.
fig,ax=plt.subplots(figsize=(10.5,4.4));mods=E['snapshot']['module_contrasts']['rows']
order=['alignment','mean','variance','prototype_balanced','statistics_on_prototype','balance']
labels=['分布对齐：full - 无对齐full','均值收缩：mean - 中心化','方差：mean+variance - mean','原型＋均衡：full - mean+variance','统计校准：full - prototype','均衡先验：full - 不均衡full']
y=np.arange(6)[::-1]
for shot,offset,color in [(1,.10,BLUE),(5,-.10,ORANGE)]:
    values=[next(r for r in mods if r['id']==m and r['shot']==shot) for m in order]
    ax.errorbar([r['paired_delta']*100 for r in values],y+offset,xerr=[r['paired_ci95']*100 for r in values],fmt='o',ms=5,capsize=3,color=color,label=f'{shot}-shot')
ax.axvline(0,color='#59616a',lw=1,ls='--');ax.set_yticks(y,labels);ax.set_xlabel('相同任务的准确率差（百分点，点估计及95%区间）');ax.grid(axis='x',alpha=.18);ax.legend(frameon=False,loc='lower right');fig.tight_layout();save(fig,'02_module_effects')
# Every existing regional task, not selected demonstrations.
with np.load(DATA/'scores.npz') as d:scores={s:d[s]*100 for s in ('1','5')}
fig,axes=plt.subplots(1,2,figsize=(10.5,3.4),sharex=True,sharey=True)
for ax,shot,color in zip(axes,('1','5'),(BLUE,ORANGE)):
    a=scores[shot];ax.hist(a,bins=np.arange(0,105,5),color=color,alpha=.9,edgecolor='white')
    ax.axvline(a.mean(),color='#172638',lw=1.2,ls='--',label=f'均值 {a.mean():.2f}%')
    ax.set_title(f'{shot}-shot · 600个任务');ax.set_xlabel('单任务准确率（%）');ax.set_xlim(0,100);ax.legend(frameon=False,fontsize=10)
axes[0].set_ylabel('任务数量');fig.tight_layout();save(fig,'03_task_distribution')
# Same-class semantic errors, aggregate occurrence counts across tasks.
cn={'nematode':'线虫','king crab':'帝王蟹','golden retriever':'金毛寻回犬','malamute':'阿拉斯加雪橇犬','dalmatian':'斑点狗','African hunting dog':'非洲野犬','lion':'狮子','ant':'蚂蚁','black-footed ferret':'黑足鼬','bookshop':'书店','crate':'木箱','cuirass':'胸甲','electric guitar':'电吉他','hourglass':'沙漏','mixing bowl':'搅拌碗','school bus':'校车','scoreboard':'记分牌','theater curtain':'剧院幕布','vase':'花瓶','trifle':'水果奶油甜点'}
cls=E['diagnostics']['5']['classes'];ordered=sorted(range(len(cls)),key=lambda i:cls[i]['recall'])
fig,ax=plt.subplots(figsize=(10.5,4.4));y=np.arange(len(ordered));ax.barh(y,[cls[i]['recall']*100 for i in ordered],color=BLUE,height=.72)
ax.set_yticks(y,[cn.get(cls[i]['name'],cls[i]['name']) for i in ordered],fontsize=9);ax.set_xlim(0,100);ax.set_xlabel('5-shot 类别召回率（%，按查询出现次数累计）');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for y_,i in zip(y,ordered):ax.text(cls[i]['recall']*100+.7,y_,f"{cls[i]['recall']*100:.1f}",va='center',fontsize=8)
fig.tight_layout();save(fig,'04_class_recall')
print(json.dumps({'figures':4,'directory':str(DEST)},ensure_ascii=False))
