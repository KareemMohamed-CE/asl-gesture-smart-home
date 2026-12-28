import json,sys,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
# Draws Fig. 9 and Fig. 10 and prints the per-letter and threshold tables. Usage: python experiments/6_figures_and_tables.py results
R=sys.argv[1]; L=list("ABCDEFGHIKLMNOPQRSTUVWXY")
F=np.array(json.load(open(R+'/confusion_frozen.json'))); G=np.array(json.load(open(R+'/confusion_finetuned.json'))); assert F.shape==(5,24,24) and G.shape==(2,24,24)
ink,mut,grid='#1f1f1e','#5c5b57','#e4e3df'
plt.rcParams.update({'pdf.fonttype':42,'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],'font.size':8,'text.color':ink,'axes.labelcolor':ink,'xtick.color':mut,'ytick.color':mut,'axes.edgecolor':'#b9b8b2','axes.linewidth':.6})
h=pd.read_csv(R+'/history_split0.csv'); e=h.epoch+1
fig,ax=plt.subplots(1,2,figsize=(3.45,1.75))
for a,(t,v),n in zip(ax,(('accuracy','val_accuracy'),('loss','val_loss')),('Accuracy','Loss')):
    a.plot(e,h[t],color='#2a78d6',lw=1.4,marker='o',ms=3,label='Training'); a.plot(e,h[v],color='#d95926',lw=1.4,marker='s',ms=3,ls='--',label='Validation')
    a.set_xlabel('Epoch'); a.set_title(n,fontsize=8); a.set_xticks(e); a.grid(axis='y',color=grid,lw=.5); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ('top','right')]
ax[1].set_ylim(0); fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(.5,-.02)); fig.tight_layout(pad=.3,rect=(0,.1,1,1)); fig.savefig('TrainingCurves.pdf')
cm=LinearSegmentedColormap.from_list('b',['#ffffff','#9ec5f4','#2a78d6','#0d366b'])
fig,ax=plt.subplots(1,2,figsize=(7.1,3.75),sharey=True)
for a,C,n in zip(ax,(F.sum(0),G.sum(0)),('Frozen (five splits)','Fine-tuned (two splits)')):
    P=100*C/C.sum(1,keepdims=True); im=a.pcolormesh(P,cmap=cm,vmin=0,vmax=100,edgecolors='#efeeea',linewidth=.3); a.set_aspect('equal')
    for i in range(24):
        for j in range(24):
            if P[i,j]>=1: a.text(j+.5,i+.53,f'{P[i,j]:.0f}',ha='center',va='center',fontsize=5,color='white' if P[i,j]>50 else ink)
    a.set_xticks(np.arange(24)+.5,L,fontsize=6.5); a.set_yticks(np.arange(24)+.5,L,fontsize=6.5); a.tick_params(length=0); a.set_title(n,fontsize=8.5); a.set_xlabel('Predicted letter')
ax[0].invert_yaxis(); ax[0].set_ylabel("True letter"); fig.tight_layout(pad=.4); c=fig.colorbar(im,ax=ax,fraction=.02,pad=.015); c.set_label('Percent of the true letter'); c.outline.set_visible(False); fig.savefig('ConfusionMatrix.pdf',bbox_inches='tight',pad_inches=.02)
def prf(C): t=np.diag(C); p=t/C.sum(0); r=t/C.sum(1); return p,r,2*p*r/(p+r)
f=np.array([prf(c) for c in F]); g=np.array([prf(c) for c in G])
for i,l in enumerate(L): print(l,*f[:,0:3,i].mean(0).round(3),f[:,2,i].std(ddof=1).round(3),g[:,2,i].mean().round(3),round(F[:,i].sum()/5))
P=100*F.sum(0)/F.sum(0).sum(1,keepdims=True); Q=100*G.sum(0)/G.sum(0).sum(1,keepdims=True)
for n,X in (('frozen',P),('ft',Q)): print(n,sorted([(round(X[i,j],1),L[i]+'->'+L[j]) for i in range(24) for j in range(24) if i!=j])[::-1][:7])
T=pd.read_csv(R+'/thresholds_frozen.csv'); U=pd.read_csv(R+'/thresholds_finetuned.csv')
for t,n in ((T,'frozen'),(U,'ft')): print(n); print((100*t.groupby('tau')[['correct_command','wrong_command','false_activation','unknown']].agg(['mean','std'])).round(2).to_string())
print(h.val_loss.idxmin()+1,len(h),h.val_accuracy.max())
