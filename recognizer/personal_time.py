# How long does retraining both last layers take on this laptop, and is every letter of a signer one run of consecutive frames?
# Environment variables: PERSONAL path of personal.py, OUT folder with its features, CSV and LM as in personal.py
import os,re,sys,time,textwrap,numpy as np
P,OUT,CSV,LM=[os.environ[k] for k in ("PERSONAL","OUT","CSV","LM")]
src=open(P,encoding='utf8').read(); a=src.index('def norm(A)'); b=src.index('if sys.argv[1] == "features"'); exec(src[a:b])
from scipy.optimize import minimize
i=src.index('    def fit('); j=src.index('    H = 2.7764451'); exec(textwrap.dedent(src[i:j]))
LET="ABCDEFGHIKLMNOPQRSTUVWXY"; rows=[r.rstrip("\n").split(",",2) for r in open(CSV,encoding="utf8")][1:]
sg=np.array([r[0] for r in rows]); y=np.array([LET.index(r[1]) for r in rows]); fr=np.array([int(r[2].split("_")[-1].split(".")[0]) for r in rows]); X,hand=norm(np.load(LM))
gaps=[]; n=[]
for s in "ABCDE":
    for c in range(24):
        f=np.sort(fr[(sg==s)&(y==c)]); n.append(len(f)); gaps.append((int(np.diff(f).max()),s,LET[c],len(f),int(f[0]),int(f[-1])))
print("images per recording",min(n),max(n),"largest jumps in frame number",sorted(gaps)[-8:]); print("recordings with a jump above 5:",sum(g[0]>5 for g in gaps),"of",len(gaps),"| one frame number twice:",sum(len(np.unique(fr[(sg==s)&(y==c)]))<((sg==s)&(y==c)).sum() for s in "ABCDE" for c in range(24)))
T=[]
for rep in range(4):
    for s in "ABCDE":
        F=np.load(f"{OUT}/feat_{s}.npz"); q=np.flatnonzero(sg==s); t=y[q]; o=[]
        for c in range(24): z=np.flatnonzero(t==c); z=z[np.argsort(fr[q][z])]; m=len(z)//2; o+=z[np.round(np.linspace(0,m-1,10)).astype(int)].tolist()
        o=np.array(o); H=np.maximum(X[q]@F["h0"]+F["h1"],0).astype("f8"); u=o[hand[q][o]]; Z=F["Z"].astype("f8")
        t0=time.perf_counter(); fit(Z[o],t[o],F["W"].astype("f8"),F["b"].astype("f8"),.0001); t1=time.perf_counter(); fit(H[u],t[u],F["h2"].astype("f8"),F["h3"].astype("f8"),.0001); t2=time.perf_counter()
        if rep: T.append((t2-t0,t1-t0,t2-t1))
T=np.array(T); print("seconds for both branches: median",np.median(T[:,0]).round(2),"max",T[:,0].max().round(2),"| image",np.median(T[:,1]).round(2),"landmark",np.median(T[:,2]).round(2))
