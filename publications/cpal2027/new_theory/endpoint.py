"""Independent follow-up for the distributional limit of the raw area.

The fixed 17-bit shift has one fresh sign per window. Here we compute
the area from the signed innovations rather than the bit/count API.
"""
from pathlib import Path
import math
import csv
import numpy as np
from scipy.special import ndtr
OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(exist_ok=True)
SEED=803472911
R=8192
LIMIT=2*ndtr(-math.sqrt(2.))
T=2**18

def wilson(c,n,z=1.959963984540054):
    p=c/n
    h=1+z*z/n
    center=(p+z*z/(2*n))/h
    radius=z/h*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return center-radius, center+radius

def trial():
    rng=np.random.default_rng(SEED)
    u=np.full(R,-.5)
    running=np.zeros(R)
    grid={int(round(2.**(k/4))) for k in range(16,73)}
    rows=[]
    for t in range(1,T+1):
        sign=rng.integers(0,2,size=R,dtype=np.int8)*2-1
        z=np.clip(u,-.75,.75)
        running-=np.log1p(sign*z)
        u+=(sign-u)/math.sqrt(t)
        if t in grid:
            scaled=(running+.5*t*np.log1p(-np.clip(u,-.75,.75)**2))/math.sqrt(t)
            c=np.count_nonzero(scaled<0)
            lo,hi=wilson(c,R)
            rows.append(dict(N=t,reps=R,negative_count=c,negative=c/R,lo=lo,hi=hi,
                limit=LIMIT,average=scaled.mean(),se=scaled.std(ddof=1)/math.sqrt(R),
                median=np.median(scaled)))
    with (OUT/'endpoint.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savetxt(OUT/'endpoint_paths.csv',scaled,fmt='%.17g',header='pre_scaled',comments='')
    print('Independent replication',rows[-1])

if __name__=='__main__':
    trial()
