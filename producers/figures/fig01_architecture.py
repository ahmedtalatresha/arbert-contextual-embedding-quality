import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
BLUE,ORANGE,GREEN,GREY='#0072B2','#E69F00','#009E73','#4D4D4D'
fig,ax=plt.subplots(figsize=(7.4,4.6)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
def box(x,y,w,h,t,fc='white',fs=9,bold=False,tc='black'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.02',facecolor=fc,edgecolor='black',linewidth=1.0))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',color=tc,wrap=True)
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=11,linewidth=1.0,color=GREY,shrinkA=0,shrinkB=0))
box(0.30,0.86,0.40,0.10,'Corpus: 105,526 documents, raw text\n73,868 train / 15,829 validation / 15,829 test',fs=8,bold=True)
x3=[0.03,0.355,0.68]; w=0.29
for x,t,c in zip(x3,['TF-IDF','frozen ARBERT','fine-tuned ARBERT'],[BLUE,ORANGE,GREEN]):
    box(x,0.70,w,0.075,t,fc=c,fs=9.5,bold=True); ax.texts[-1].set_color('white')
    arrow(0.5,0.86,x+w/2,0.775)
steps=[('TF-IDF vectoriser\nfitted on the\ntraining partition','ARBERT encoder,\nweights frozen','ARBERT encoder\nfine-tuned on the\ntraining partition'),
       ('sparse TF-IDF vector,\n5,000 features','pooled vector,\n768 dimensions','pooled vector,\n768 dimensions')]
for i,(row) in enumerate(steps):
    y=0.52 if i==0 else 0.38
    for x,t in zip(x3,row):
        box(x,y,w,0.10,t,fs=7.8)
        arrow(x+w/2,y+0.10,x+w/2,y+0.135) if i==0 else None
    if i==0:
        for x in x3: arrow(x+w/2,0.70,x+w/2,0.62)
for x in x3: arrow(x+w/2,0.38,x+w/2,0.325)
box(0.03,0.20,0.94,0.105,'Bank of sixteen classifiers applied identically to all three representations\nnine classical (XGBoost, LightGBM, HistGradientBoosting, KNN, RandomForest, ExtraTrees, SVM, DecisionTree, ElasticNet)\nand seven deep (GRU, BiGRU, LSTM, BiLSTM, MLP, CNN, Transformer)',fs=7.4)
arrow(0.5,0.20,0.5,0.155)
box(0.18,0.05,0.64,0.10,'Evaluation on the 15,829-document test partition\naccuracy, macro-F1, per-class metrics, bootstrap intervals, McNemar tests',fs=8)
fig.tight_layout(pad=0.2)
for ext in ('png','pdf'):
    fig.savefig('/downloads/figures_final/figure01_architecture.%s'%ext,dpi=1200,bbox_inches='tight',pad_inches=0.03)
print('wrote figure01_architecture')
