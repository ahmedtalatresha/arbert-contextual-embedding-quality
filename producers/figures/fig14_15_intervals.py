from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':6.5,'axes.linewidth':0.8,'savefig.dpi':1200,'savefig.bbox':'tight','pdf.fonttype':42,'ps.fonttype':42})
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
df=pd.read_csv(ROOT/'producers'/'tables'/'bootstrap_available_configs.csv')
def parse(k):
    p=k.split('|')
    if p[0]=='finetuned': return 'finetuned', p[1], p[2].replace('seed','')
    return p[0], p[-1], None
df['rep']=[parse(k)[0] for k in df.key]; df['clf']=[parse(k)[1] for k in df.key]; df['seed']=[parse(k)[2] for k in df.key]
d=df[df.rep.isin(['tfidf','frozen'])&(~df.clf.isin(['KNN_cosine_l2','ElasticNet_logistic']))].copy()
d=pd.concat([d, df[df.rep=='finetuned'].copy()])
PRETTY={'KNN_euclidean_standardised':'KNN (euclidean)','ElasticNet_regression_rounded':'ElasticNet (regression)',
        'LGBM':'LightGBM','XGB':'XGBoost','HistGradientBoosting':'HistGradientBoosting'}
d['label']=[(PRETTY.get(c,c)+' (seed '+s+')') if s else PRETTY.get(c,c) for c,s in zip(d.clf,d.seed)]
d['order']=d.rep.map({'tfidf':0,'frozen':1,'finetuned':2})
d=d.sort_values(['order','clf','accuracy'],ascending=[True,True,False]).reset_index(drop=True)
COL={'tfidf':'#0072B2','frozen':'#E69F00','finetuned':'#009E73'}
REPL={'tfidf':'TF-IDF','frozen':'Frozen ARBERT','finetuned':'Fine-tuned ARBERT'}
print(len(d),'estimates')
# Figure 14
fig,ax=plt.subplots(figsize=(5.2,4.0))
x=0; xs=[];labels=[]
for rep in ['tfidf','frozen','finetuned']:
    for _,r in d[d.rep==rep].iterrows():
        ax.bar(x,r.accuracy*100,0.8,color=COL[rep],edgecolor='black',linewidth=0.4,
               yerr=[[(r.accuracy-r.ci_low)*100],[(r.ci_high-r.accuracy)*100]],capsize=2.0,
               error_kw=dict(linewidth=0.7,capthick=0.7))
        xs.append(x); labels.append(r.label); x+=1
    x+=1
ax.set_xticks(xs); ax.set_xticklabels(labels,rotation=90,fontsize=6.0,fontweight='bold')
ax.set_ylabel('Test accuracy (%) with 95% CI',fontweight='bold',fontsize=6.5)
ax.set_ylim(0,105); ax.grid(axis='y',linewidth=0.4,alpha=0.4); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(facecolor=COL[k],edgecolor='black',label=REPL[k]) for k in ('tfidf','frozen','finetuned')],
          loc='upper center', bbox_to_anchor=(0.5,1.13), ncol=3, frameon=False, fontsize=6.5)
fig.tight_layout()
for ext in ('png','pdf'): fig.savefig(OUT/('figure14_bootstrap_intervals.%s'%ext))
plt.close(fig)
# Figure 15 forest
fig,ax=plt.subplots(figsize=(5.2,4.6))
y=0; ys=[];ylab=[]
for rep in ['finetuned','frozen','tfidf']:
    for _,r in d[d.rep==rep].iterrows():
        ax.errorbar(r.accuracy*100,y,xerr=[[(r.accuracy-r.ci_low)*100],[(r.ci_high-r.accuracy)*100]],
                    fmt='o',color=COL[rep],markersize=3.0,elinewidth=1.2,capsize=1.8,capthick=0.8)
        ys.append(y); ylab.append(r.label); y+=1
    y+=0.8
ax.set_yticks(ys); ax.set_yticklabels(ylab,fontsize=5.6,fontweight='bold')
ax.set_xlabel('Test accuracy (%) with 95% CI',fontweight='bold',fontsize=6.5)
ax.set_xlim(10,100); ax.grid(axis='x',linewidth=0.4,alpha=0.4); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.legend(handles=[Patch(facecolor=COL[k],edgecolor='black',label=REPL[k]) for k in ('finetuned','frozen','tfidf')],
          loc='upper center', bbox_to_anchor=(0.5,1.06), ncol=3, frameon=False, fontsize=6.5)
fig.tight_layout()
for ext in ('png','pdf'): fig.savefig(OUT/('figure15_forest_plot.%s'%ext))
plt.close(fig)
print('wrote 14 and 15')
print(d[d.rep=='finetuned'][['label','accuracy','ci_low','ci_high']].to_string())
