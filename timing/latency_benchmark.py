import os,sys,time,json,ctypes,ctypes.wintypes as w
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
T0=time.time()
import numpy as np,tensorflow as tf
class P(ctypes.Structure): _fields_=[('cb',w.DWORD),('pf',w.DWORD)]+[(n,ctypes.c_size_t) for n in('peak','ws','a','b','c','d','page','ppage')]
def mem():
    k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=w.HANDLE; q=ctypes.WinDLL('psapi').GetProcessMemoryInfo; q.argtypes=[w.HANDLE,ctypes.POINTER(P),w.DWORD]
    p=P(); p.cb=ctypes.sizeof(p); q(k.GetCurrentProcess(),ctypes.byref(p),p.cb); return round(p.ws/1e6)
n=sys.argv[1]; A=tf.keras.applications; B=getattr(A,n); m0=mem()
f=tf.constant(np.random.default_rng(0).integers(0,256,(1080,1920,3),dtype=np.uint8))
i=tf.keras.Input((160,160,3)); x=B(include_top=False,weights=(sys.argv[3] if len(sys.argv)>3 else None),input_shape=(160,160,3))(i,training=False)
x=tf.keras.layers.GlobalAveragePooling2D()(x); x=tf.keras.layers.Dense(128,'relu')(x); x=tf.keras.layers.Dropout(.3)(x); m=tf.keras.Model(i,tf.keras.layers.Dense(24,'softmax')(x))
def pf(f): return tf.image.resize(tf.cast(f,tf.float32)[None],(160,160))/127.5-1
prep=tf.function(pf); inf=tf.function(lambda z: m(z,training=False))
print(n,'built',round(time.time()-T0,1),flush=True)
for _ in range(30): inf(prep(f)).numpy()
print('warm',round(time.time()-T0,1),flush=True)
R={'pre':[],'inf':[],'tot':[]}; t1=time.time()
while len(R['tot'])<500 and time.time()-t1<25:
    t=time.perf_counter(); z=prep(f); z.numpy(); u=time.perf_counter(); inf(z).numpy(); v=time.perf_counter()
    for k,d in(('pre',u-t),('inf',v-u),('tot',v-t)): R[k].append(d*1e3)
json.dump(R,open(f'bench/{n}_{sys.argv[2]}.json','w'))
print('params',m.count_params(),'runs',len(R['tot']),'MB before/after',m0,mem(),'tf',tf.__version__)
for k,a in R.items(): a=np.array(a); print(k,'mean %.1f sd %.1f med %.1f p95 %.1f max %.1f'%(a.mean(),a.std(ddof=1),np.median(a),np.percentile(a,95),a.max()))
