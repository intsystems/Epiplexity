"""Dense learning curves and an intervention with paired Bernoulli innovations.

The shift always has 17-bit observations. Cancelling the known prefix leaves
one Bernoulli bit per window. For the walk h=64 is fixed at all checkpoints.
The baseline streams replay shift.py and coding.py without extra random calls.
"""
from pathlib import Path
import math
import csv
import numpy as np
from coding import project, div, log_ratio, record, SIZES, SEED as WALK_SEED
from shift import SEED as SHIFT_SEED

OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(exist_ok=True)
GRID=sorted({int(round(2.**(k/4))) for k in range(0,65)}.union(SIZES))
GSET=frozenset(GRID)
MODES=(1.0, .5)
NMAX=max(GRID)
assert NMAX==65536 and 16384 in GSET

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def init(initial):
    return [initial.copy(),initial.copy()]+[np.zeros_like(initial) for _ in range(3)]

def step(state, t, s, alpha, m, rng=None, common_u=None):
    x,y,a,k,kh=state
    q,r=project(x),project(y)
    m2=(common_u<q) if common_u is not None else rng.binomial(s,q)
    a+=log_ratio(m,s,.5,q)
    k+=s*div(q,r)
    kh+=log_ratio(m2,s,q,r)
    if s==1 and alpha==1.:
        x+=(m-x)/t
        y+=(m2-y)/t
    else:
        eta=t**(-alpha)
        x+=eta*(m/s-x)
        y+=eta*(m2/s-y)

def scores(state, s, n):
    x,y,a,k,kh=state
    q,r=project(x),project(y)
    # Post-update risks on a fresh count. The t+1 KL charge is evaluated
    # conditionally on the state at t. No extra sample is used for these.
    et=s*div(.5,q)
    es=s*div(.5,r)
    d=s*div(q,r)
    return dict(teacher=et,student=es,next_kl=d,pre=a-n*et,kl=k.copy(),sampled=kh.copy())

def summarize(source,n,alpha,reps,s,values,old):
    row=dict(source=source,N=n,alpha=alpha,reps=reps,s=s)
    for name,val in values.items():
        record(row,name,val)
    for name in ('pre','kl','sampled'):
        key=name+'_slope'
        row[key]=row[key+'_se']=''
        if n in SIZES and n//4 in old:
            norm=np.log(4.) if alpha==1 else np.sqrt(n)-np.sqrt(n//4)
            record(row,key,(values[name]-old[n//4][name])/norm)
    if n in SIZES:
        old[n]=values
    return row

def shift_traces():
    reps=4096
    data,synth=[np.random.default_rng(s) for s in np.random.SeedSequence(SHIFT_SEED).spawn(2)]
    states={alpha:init(np.full(reps,.25)) for alpha in MODES}
    old={a:{} for a in MODES}
    traces,paired,paths=[],[],[]
    for t in range(1,NMAX+1):
        m=data.integers(0,2,size=reps,dtype=np.int8)
        u=synth.random(reps)
        for alpha in MODES:
            step(states[alpha],t,1,alpha,m,common_u=u)
        if t not in GSET:
            continue
        vals={alpha:scores(states[alpha],1,t) for alpha in MODES}
        for alpha in MODES:
            traces.append(summarize('shift',t,alpha,reps,1,vals[alpha],old[alpha]))
        diff=dict(N=t,reps=reps)
        for name,val in vals[.5].items():
            record(diff,name,val-vals[1.][name])
        record(diff,'negative_half',(vals[.5]['pre']<0.).astype(float))
        record(diff,'negative_one',(vals[1.]['pre']<0.).astype(float))
        paired.append(diff)
        if t==NMAX:
            for i in range(reps):
                paths.append(dict(replicate=i+1,N=t,pre_one=vals[1.]['pre'][i],
                    pre_half=vals[.5]['pre'][i],kl_one=vals[1.]['kl'][i],kl_half=vals[.5]['kl'][i],
                    teacher_one=vals[1.]['teacher'][i],teacher_half=vals[.5]['teacher'][i]))
    write('shift_paths.csv',paths)
    write('shift_paired.csv',paired)
    return traces

def walk_traces():
    reps=1024
    seeds=np.random.SeedSequence(WALK_SEED).spawn(len(SIZES)+2)
    traces=[]
    s=64
    for alpha,seed in zip((.5,1.),seeds[-2:]):
        data,synth,_,_=[np.random.default_rng(j) for j in seed.spawn(4)]
        state=init(data.binomial(s,.5,reps)/s)
        old={}
        for t in range(1,NMAX+1):
            step(state,t,s,alpha,data.binomial(s,.5,reps),rng=synth)
            if t in GSET:
                traces.append(summarize('walk',t,alpha,reps,s,scores(state,s,t),old))
    return traces

def validate(traces):
    ref={}
    for name in ('coding','shift'):
        with (OUT/(name+'.csv')).open() as f:
            for r in csv.DictReader(f):
                if r.get('scenario')=='diagonal':
                    continue
                ref[('shift' if name=='shift' else 'walk',float(r.get('alpha',1)),int(r["N"]))]=r
    checks=0
    for row in traces:
        k=row['source'],row['alpha'],row['N']
        if k not in ref:continue
        r=ref.pop(k)
        for name,old in [('pre','pre'),('kl','kl'),('sampled','logratio')]:
            for suf in ('','_se','_slope','_slope_se'):
                if not r[old+suf]:continue
                a,b=float(row[name+suf]),float(r[old+suf])
                assert math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-11),(k,name+suf,a,b)
                checks+=1
    assert not ref
    print('Replayed',checks,'saved statistics across the original 15 checkpoint rows.',flush=True)

if __name__=='__main__':
    trajectories=shift_traces()+walk_traces()
    validate(trajectories)
    write('learning.csv',trajectories)
