"""Finite-N predictions and an explicit token-by-token control simulation."""
import csv
from pathlib import Path
import math
import numpy as np
from scipy.special import comb
from coding import project, div, log_ratio
from scenery import LOG2, central, mass, gain, bounds

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"

def quadratic(n,h,alpha):
    # Unclipped second-moment recursion. 1/h is the finite binomial variance
    # adjustment. Exact KL and clipping are retained in the simulations.
    a=b=c=1.
    A=K=0.
    for t in range(1,n+1):
        g=t**(-alpha)
        r=1-g
        A += a/2
        K += (a+c-2*b)/2
        a,b,c=(r*r*a+g*g,r*r*b+r*g*a,
               r*r*c+2*r*g*b+g*g*(1+a-a/h))
    return A-n*a/2,K

def verify_tiny():
    # Enumerate the nearest-neighbor path law and independent site marks.
    import itertools
    for h in range(1,6):
        paths=[]
        for d in itertools.product((-1,0,1),repeat=h):
            prob=2.**(-h-sum(x!=0 for x in d))
            past=set(np.cumsum(d))
            future=set([0,*np.cumsum(d[:-1])])
            paths.append((prob,past,future))
        w=0.
        for prob,A,_ in paths:
            for signs in itertools.product((-1,1),repeat=len(A)):
                for t in range(h):
                    x=np.asarray(sorted(A))
                    m=np.dot(signs,mass(t,x))
                    w+=prob * gain(np.clip(m,-1.,1.))/2**len(A)
        j=LOG2*sum(pa*pb*len(A&B) for pa,A,_ in paths for pb,_,B in paths)
        exact=4*h*(central(h)-central(2*h))*LOG2
        assert abs(j-exact)<1.e-10
        lo,hi=bounds(h)
        assert lo-1.e-10<=w<=hi+1.e-10
        yield dict(h=h,joint_enum=j,joint_formula=exact,product_enum=w,lower=lo,upper=hi)

def raw_windows():
    # Backward and forward paths are explicitly sampled. Random signs are
    # integrated out because -log P charges log(2) for each new site whatever
    # its sign. The number of such sites is sampled from the actual walk.
    rng=np.random.default_rng(907531)
    h,n,reps=16,1024,4096
    H=(1.5*h+4*h*central(2*h)-2*h*central(h))*LOG2
    raw=np.zeros(reps)
    paired=np.zeros(reps)
    for t in range(1,n+1):
        past=rng.integers(0,4,(reps,h),dtype=np.int8)
        fwd=rng.integers(0,4,(reps,h),dtype=np.int8)
        d=(fwd&1)+(fwd>>1)-1
        e=(past&1)+(past>>1)-1
        A=np.cumsum(e,axis=1)
        B=np.zeros_like(A)
        B[:,1:]=np.cumsum(d[:,:-1],axis=1)
        a,b=A.min(1),A.max(1)
        c,l=B.min(1),B.max(1)
        new=(l-c+1)-np.maximum(0,np.minimum(b,l)-np.maximum(a,c)+1)
        if t==1:
            state=np.mean(e!=0,axis=1)
        q=project(state)
        k=np.count_nonzero(d,axis=1)
        raw+= -k*np.log(q/2)-(h-k)*np.log1p(-q)+new*LOG2-H
        paired+=log_ratio(k,h,.5,q)
        state+=t**(-.5)*(k/h-state)
    raw-=n*h*div(.5,project(state))
    paired-=n*h*div(.5,project(state))
    for label,values in [('raw',raw),('paired',paired),('difference',raw-paired)]:
        yield dict(label=label,N=n,h=h,reps=reps,mean=values.mean(),
                   se=values.std(ddof=1)/np.sqrt(reps),sd=values.std(ddof=1))

def save(name,rows):
    rows=list(rows)
    with (OUT/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def finite_comparison():
    with (OUT/'coding.csv').open() as fp:
        for row in csv.DictReader(fp):
            n=int(row["N"]);h=int(row["h"]);a=float(row["alpha"])
            A,K=quadratic(n,h,a)
            out=dict(scenario=row["scenario"],alpha=a,N=n,h=h)
            for k,calc in [('pre',A),('kl',K)]:
                out[k+'_quad']=calc
                out[k+'_mc']=float(row[k])
                out[k+'_se']=float(row[k+'_se'])
                out[k+'_scaled']=calc/np.sqrt(n) if a==.5 else calc/np.log(n)
            yield out

if __name__=="__main__":
    save('enumeration.csv',verify_tiny())
    save('finite.csv',finite_comparison())
    save('raw_control.csv',raw_windows())
    print('Exact checks passed for h = 1,...,5. Finite comparison and raw control saved.')
