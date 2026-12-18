"""One future symbol. The b-bit shift has only one unpredictable bit."""
from pathlib import Path
import numpy as np
import csv
from coding import project, div, log_ratio
OUT = Path(__file__).resolve().parent/"results"
OUT.mkdir(exist_ok=True)
LOG2=np.log(2.)
SIZES=(256,1024,4096,16384,65536)
SEED=2315519

def bit_check():
    for b in range(1,11):
        z=np.arange(1<<(b+1))
        C=z>>1
        Y=z% (1<<b)
        assert np.all(Y==((2*C)%(1<<b))+(z&1))
        assert np.all(np.bincount(Y)==2)
        assert np.all(Y[1::2]-Y[::2]==1)
        # Exact pointwise information from the one-bit conditional atom.
        assert np.isclose(np.log(.5/(2.**(-b))), (b-1)*LOG2)

def run(reps=4096):
    data,synth=[np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    q=np.full(reps,.25)
    r=q.copy()
    work=np.zeros(reps)
    teach=np.zeros(reps)
    acct=np.zeros(reps)
    old=0
    prev={}
    # The random b-1 copied bits cancel identically in all log ratios.
    # The observation process is simulated exactly via its independent new bit.
    for t in range(1,max(SIZES)+1):
        p,v=project(q),project(r)
        k=data.integers(0,2,size=reps,dtype=np.int8)
        j=synth.random(reps)<p
        work+=log_ratio(k,1,.5,p)
        teach+=div(p,v)
        acct+=log_ratio(j,1,p,v)
        q+=(k-q)/t
        r+=(j-r)/t
        if t in SIZES:
            b=1+int(np.log2(t))
            vals=dict(pre=work-t*div(.5,project(q)),kl=teach,logratio=acct)
            row=dict(N=t,b=b,reps=reps,info=(b-1)*LOG2)
            for key,x in vals.items():
                row[key]=x.mean()
                row[key+'_se']=x.std(ddof=1)/np.sqrt(reps)
                row[key+'_ratio']=x.mean()/np.log(t)
                if old:
                    u=(x-prev[key])/np.log(t/old)
                    row[key+'_slope']=u.mean()
                    row[key+'_slope_se']=u.std(ddof=1)/np.sqrt(reps)
                prev[key]=x.copy()
            old=t
            print(t, *(round(float(row[k]),5) for k in ('pre','kl','logratio','info')),flush=True)
            yield row

if __name__=="__main__":
    bit_check()
    rows=list(run())
    with (OUT/"shift.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[-1].keys());w.writeheader();w.writerows(rows)
