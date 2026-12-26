"""Yuki replay lab. New arithmetic for the public byte MLP only."""
import numpy as np, torch, math, hashlib, json, time, urllib.request, platform
from pathlib import Path
torch.set_num_threads(1)
URL='https://www.gutenberg.org/cache/epub/11/pg11.txt'
SHA='dac87c415602ea2b91efb5506400c94997ef5edb100c5a9fd64712649fe56b93'
def dataset():
    path=Path('pg11.txt')
    if path.is_file(): raw=path.read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=40) as stream: raw=stream.read(140000)
    corpus=raw[10000:140000]
    if hashlib.sha256(corpus).hexdigest()!=SHA: raise ValueError('corpus changed')
    return np.lib.stride_tricks.sliding_window_view(np.frombuffer(corpus,dtype=np.uint8),5)
def digest(arrays):
    h=hashlib.sha256()
    for a in arrays:
        if not np.isfinite(a).all(): raise ValueError('nonfinite')
        h.update(np.ascontiguousarray(a,dtype='<f4').tobytes())
    return h.hexdigest()
def init():
    rng=np.random.RandomState(42)
    return [rng.uniform(-1/math.sqrt(k),1/math.sqrt(k),size=s).astype('f') for k,s in
            [(1024,(128,1024)),(1024,(128,)),(128,(256,128)),(128,(256,))]]
def encode(a):
    peak=float(np.max(np.abs(a)))
    if not math.isfinite(peak): raise ValueError('nonfinite')
    scale=math.ldexp(1.,math.frexp(peak)[1]-21)
    return np.rint(a.astype('d')/scale),scale
def product(a,b,device):
    if a.shape[1]>1024: raise ValueError('dot too long')
    x,s=encode(a); y,t=encode(b)
    # Both operands <= 2**21. Every partial sum <= 2**52 in binary64.
    total=(torch.from_numpy(x).to(device)@torch.from_numpy(y).to(device)).cpu().numpy()
    return (total*(s*t)).astype('f')
def bias(g):
    x,s=encode(g)
    return (x.sum(axis=0)*s).astype('f')
def softmax(logits):
    v=logits.astype('d')
    # Fixed sequence for exp on [-64,0]. Quantize numerator, sum exactly.
    x=1+np.maximum(v-v.max(axis=1,keepdims=True),-64.)*2.**-26
    for _ in range(26): x=x*x
    x=np.rint(x*2.**40)
    return x/x.sum(axis=1,keepdims=True)

def train(device,task,fault='',steps=128):
    def offset_for(step):
        prefix=json.dumps(task,sort_keys=True,separators=(',',':')).encode()
        return int.from_bytes(hashlib.sha256(prefix+step.to_bytes(4,'big')).digest(),'big')%116485
    data=dataset(); eye=np.eye(256,dtype='f')
    p=init(); initial=digest(p)
    m=[np.zeros_like(z) for z in p]; v=[np.zeros_like(z) for z in p]
    def batch(d):
        return eye[d[:,:4]].reshape(len(d),1024),d[:,4].astype('int64')
    def forward(x):
        h=np.maximum(product(x,p[0].T,device)+p[1],0)
        return h,product(h,p[2].T,device)+p[3]
    def validation():
        # Same independent CPU metric on both paths.
        x,y=batch(data[117000:])
        with torch.no_grad():
            w,b,u,c=map(torch.from_numpy,p)
            return torch.nn.functional.cross_entropy((torch.from_numpy(x)@w.T+b).relu()@u.T+c,torch.from_numpy(y)).item()
    before=validation(); trace=[]; start=time.perf_counter()
    for step in range(1,steps+1):
        offset=offset_for(step)
        x,y=batch(data[offset+int(fault=='batch' and step==17):][:512])

        h,z=forward(x); q=softmax(z); ix=np.arange(len(x))
        loss=-math.fsum(math.log(max(float(t),1e-30)) for t in q[ix,y])/len(x)
        q[ix,y]-=1.
        dz=(q/len(x)).astype('f')
        dh=product(dz,p[2],device)*(h>0)
        g=[product(dh.T,x,device),bias(dh),product(dz.T,h,device),bias(dz)]
        if not (fault=='skip' and step==17):
            for i,a in enumerate(g):
                m[i]=m[i]*np.float32(.9)+a*np.float32(.1)
                v[i]=v[i]*np.float32(.999)+(a*a)*np.float32(.001)
                mean=m[i].astype('d')/(1-.9**step)
                var=v[i].astype('d')/(1-.999**step)
                p[i]=(p[i].astype('d')*(1-.005*.01)-.005*mean/(np.sqrt(var)+1e-8)).astype('f')

        if step==17 and fault=='weight': p[0][0,0]+=.001
        if step==17 and fault=='moment': m[0][0,0]+=1e-6
        trace.append([step,offset,np.asarray(loss,dtype='<f4').tobytes().hex(),digest(g),digest(p),digest([np.array([step]),*m,*v])])
    state=b''.join(a.astype('<f4').tobytes() for a in [*p,*m,*v])
    return dict(task=task,initial=initial,trace=trace,state=hashlib.sha256(state).hexdigest()),state,dict(device=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',os=platform.system(),torch=str(torch.__version__),numpy=np.__version__,seconds=time.perf_counter()-start,ce=validation())
