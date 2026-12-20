import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.linewidth':0.8,
                     'savefig.dpi':1200,'savefig.bbox':'tight'})
CL=['Culture','Diverse','Economy','Politics','Sports']
KEYS=[('tfidf','TF-IDF + BiLSTM'),('frozen','Frozen ARBERT + BiLSTM'),('finetuned','Fine-tuned ARBERT + LSTM')]
COL=['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9']
ROOT=Path(__file__).resolve().parents[2]
src=ROOT/'producers'/'tables'; out=ROOT/'figures'; out.mkdir(exist_ok=True)
D={k:np.load(src/('fit_%s.npz'%k)) for k,_ in KEYS}

# Figure 16: confusion matrices
fig,axes=plt.subplots(1,3,figsize=(11,3.6))
for ax,(k,label) in zip(axes,KEYS):
    z=D[k]; y=z['y_test'].astype(int); pred=z['pred'].astype(int) if 'pred' in z.files else z['probs'].argmax(1)
    C=np.zeros((5,5),dtype=int)
    for t,q in zip(y,pred): C[t,q]+=1
    im=ax.imshow(C,cmap='Blues',vmin=0,vmax=C.max())
    for i in range(5):
        for j in range(5):
            ax.text(j,i,str(C[i,j]),ha='center',va='center',fontsize=7.5,
                    color='white' if C[i,j]>C.max()*0.55 else 'black')
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(CL,rotation=35,ha='right',fontsize=7.5,fontweight='bold')
    ax.set_yticklabels(CL,fontsize=7.5,fontweight='bold')
    ax.set_xlabel('Predicted',fontweight='bold'); ax.set_ylabel('True',fontweight='bold')
    ax.set_title('%s\naccuracy %.2f%%' % (label, 100*np.trace(C)/C.sum()),fontsize=9,fontweight='bold')
fig.tight_layout()
for ext in ('png','pdf'): fig.savefig(out/('figure16_confusion_matrices.%s'%ext))
plt.close(fig)

# Figure 17: one-vs-rest ROC with class names
fig,axes=plt.subplots(1,3,figsize=(11,3.6))
for ax,(k,label) in zip(axes,KEYS):
    z=D[k]; y=z['y_test'].astype(int); P=z['probs']
    aucs=[]
    for c in range(5):
        pos=(y==c).astype(int); s=P[:,c]
        order=np.argsort(s); ranks=np.empty(len(s),float); ranks[order]=np.arange(1,len(s)+1)
        import pandas as pd
        ranks=pd.DataFrame({'s':s,'r':ranks}).groupby('s')['r'].transform('mean').values
        npos,nneg=pos.sum(),len(pos)-pos.sum()
        a=(ranks[pos==1].sum()-npos*(npos+1)/2)/(npos*nneg); aucs.append(a)
        th=np.sort(np.unique(s))[::-1]
        tpr=[];fpr=[]
        for t in th:
            p=(s>=t).astype(int)
            tpr.append((p&pos).sum()/npos); fpr.append((p&~pos.astype(bool)).sum()/nneg)
        ax.plot([0]+fpr+[1],[0]+tpr+[1],color=COL[c],linewidth=1.2,label='%s %.3f'%(CL[c],a))
    ax.plot([0,1],[0,1],'--',color='0.6',linewidth=0.8)
    ax.set_xlabel('False positive rate',fontweight='bold'); ax.set_ylabel('True positive rate',fontweight='bold')
    ax.set_title('%s\naccuracy %.2f%%, macro AUC %.3f'%(label,100*(z['pred'].astype(int)==y).mean() if 'pred' in z.files else 100*P.argmax(1).__eq__(y).mean(),np.mean(aucs)),fontsize=9,fontweight='bold')
    ax.legend(frameon=False,fontsize=6.5,loc='lower right')
    ax.set_xlim(-0.01,1.01); ax.set_ylim(-0.01,1.02)
fig.tight_layout()
for ext in ('png','pdf'): fig.savefig(out/('figure17_roc_per_class.%s'%ext))
plt.close(fig)
print('drawn')
