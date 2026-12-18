"""Simulate overlaps and score the product oracle on a random future lead."""
from pathlib import Path
import math
import csv
import numpy as np
from scipy.special import gammaln, xlogy

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
LOG2 = np.log(2.)
SIZES = (256,1024,4096,16384,65536)
SEED = 315922
CJ=(4-2*np.sqrt(2))*LOG2/np.sqrt(np.pi)
CP=(np.arctan(np.sqrt(2))+np.log(1.5)/np.sqrt(2))/(np.pi*np.sqrt(np.pi/2))

def central(n):
    return np.exp(gammaln(2*n+1)-2*gammaln(n+1)-2*n*LOG2)

def mass(t,x):
    return np.exp(gammaln(2*t+1)-gammaln(t+x+1)-gammaln(t-x+1)-2*t*LOG2)

def gain(m):
    return .5*(xlogy(1+m,1+m)+xlogy(1-m,1-m))

def bounds(h):
    # L_h = 1/2 sum_t E[m_t^2]. The error of the fourth-moment upper
    # bound needs no spatial truncation. Central masses are evaluated in
    # floating point. The omitted probability beyond b is <= 2 exp(-b^2/h).
    b=min(h,int(math.ceil(np.sqrt(42*h))))
    x=np.arange(b+1)
    ph=mass(h,x)
    hit=2*np.cumsum(ph[::-1])[::-1]-ph
    hit[0]=1-central(h)
    hit[1:]*=2
    z=0.
    # A two-sided lazy random walk, started at zero.
    pt=np.zeros(b+2)
    pt[0]=1.
    for _ in range(h):
        z += (pt[:-1]**2)@hit
        p0=.5*(pt[0]+pt[1])
        pt[1:-1] = .25*(pt[:-2]+pt[2:])+.5*pt[1:-1]
        pt[0]=p0
    rem=3*(LOG2-.5)*np.sum(central(2*np.arange(h))**2)
    return z/2, z/2+rem+10*h*np.exp(-42.)

def sample(h,n,seed):
    rng=np.random.default_rng(seed)
    jg,pg=[],[]
    # Each row has its own independent history. Relative to the boundary,
    # past positions occur at times 1,...,h on a reversed walk.
    while n:
        b=min(n,96)
        n-=b
        steps=rng.integers(0,4,(b,h),dtype=np.int8)
        walk=np.cumsum((steps&1)+(steps>>1)-1,axis=1,dtype=np.int32)
        left,right=walk.min(1),walk.max(1)
        steps=rng.integers(0,4,(b,h),dtype=np.int8)
        steps[:,0]=1
        future=np.cumsum((steps&1)+(steps>>1)-1,axis=1,dtype=np.int32)
        overlap=np.maximum(0,np.minimum(right,future.max(1))-np.maximum(left,future.min(1))+1)
        jg.extend(LOG2*overlap)
        # One lead sampled with probability proportional to sqrt(t+1)-sqrt(t).
        # Conditional on the past, g(m_t) integrates out the future symbol.
        t=np.floor(h*rng.random(b)**2).astype(int)[:,None]
        xmax=max(int(-min(left)),int(max(right)))
        x=np.arange(-xmax,xmax+1)[None,:]
        marks=2*rng.integers(0,2,(b,2*xmax+1),dtype=np.int8)-1
        known=(x>=left[:,None])&(x<=right[:,None])
        m=np.sum(mass(t,x)*marks*known,axis=1)
        assert np.max(np.abs(m)) <= 1.00000001
        inv=np.sqrt(h)*(np.sqrt(t[:,0]+1)+np.sqrt(t[:,0]))
        pg.extend(gain(np.clip(m,-1.,1.))*inv)
    return np.asarray(jg),np.asarray(pg)

if __name__=="__main__":
    print('limits',CJ,CP,flush=True)
    rows=[]
    for h,seed in zip(SIZES,np.random.SeedSequence(SEED).spawn(len(SIZES))):
        j,p=sample(h,4096,seed)
        lo,hi=bounds(h)
        exact=4*h*(central(h)-central(2*h))*LOG2
        row=dict(h=h,reps=len(j),joint=exact,joint_limit=CJ,product_limit=CP,
                 joint_scaled=exact/np.sqrt(h),lower_scaled=lo/np.sqrt(h),upper_scaled=hi/np.sqrt(h))
        for key,z in [('joint',j),('product',p)]:
            row[key+'_mc_scaled']=z.mean()/np.sqrt(h)
            row[key+'_se_scaled']=z.std(ddof=1)/np.sqrt(len(z)*h)
        print(h,*[round(float(row[k]),5) for k in ('joint_scaled','joint_mc_scaled','lower_scaled','upper_scaled','product_mc_scaled','product_se_scaled')],flush=True)
        rows.append(row)
    with (OUT/"scenery.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
