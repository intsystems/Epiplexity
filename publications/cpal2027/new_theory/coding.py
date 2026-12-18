"""Finite-sample checks with exact binomial sufficient statistics. No fitted inputs."""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SIZES = (256, 1024, 4096, 16384, 65536)
P = .5
SEED = 486163

def project(u):
    return np.clip(u, .125, .875)

def div(u, v):
    return u*np.log(u/v)+(1-u)*np.log((1-u)/(1-v))

def log_ratio(k, h, u, v):
    return k*np.log(u/v)+(h-k)*np.log((1-u)/(1-v))

def record(res, key, z):
    res[key] = z.mean()
    res[key+'_se'] = z.std(ddof=1)/np.sqrt(len(z))

def run(h, alpha, reps, scenario, sizes, seed):
    data, synth, proj, extra = [np.random.default_rng(s) for s in seed.spawn(4)]
    raw = data.binomial(h,P,reps)/h    # known first history
    student = raw.copy()
    reset_teacher, reset_student = raw.copy(), raw.copy()
    keys = ('pre','pre_risk','kl','logratio','reset_kl','reset_logratio')
    z = {k:np.zeros(reps) for k in keys}
    old = {k:v.copy() for k,v in z.items()}
    oldn = 0
    accepted = np.zeros(reps)
    recovery = np.zeros(reps)
    scheduled = 0
    rows = []
    for t in range(1,max(sizes)+1):
        eta = t**(-alpha)
        q,r = project(raw), project(student)
        b = data.binomial(h,P,reps)
        z['pre'] += log_ratio(b,h,P,q)
        z['pre_risk'] += h*div(P,q)
        k = synth.binomial(h,q)
        z['kl'] += h*div(q,r)
        z['logratio'] += log_ratio(k,h,q,r)
        raw += eta*(b/h - raw)
        student += eta*(k/h - student)
        if scenario=="diagonal":
            u,v = project(reset_teacher), project(reset_student)
            j = proj.binomial(h,u)
            z["reset_kl"] += h*div(u,v)
            z["reset_logratio"] += log_ratio(j,h,u,v)
            reset_teacher += eta*(b/h - reset_teacher)
            reset_student += eta*(j/h - reset_student)
            # At 1,2,4,..., copy the student. Accept the first recovery
            # that matches or beats the previous balanced validation loss.
            # Otherwise roll back to the original raw state after eight trials.
            if t & (t-1) == 0 and t < max(sizes):
                scheduled += 1
                bound = np.abs(project(reset_teacher)-P)
                cand = reset_student.copy()
                ok = np.abs(project(cand)-P) <= bound
                for _ in range(8):
                    idx = np.flatnonzero(~ok)
                    if len(idx)==0:
                        break
                    recovery[idx] += 1
                    cand[idx] += eta*(extra.binomial(h,P,len(idx))/h-cand[idx])
                    ok[idx] = np.abs(project(cand[idx])-P) <= bound[idx]
                accepted += ok
                reset_teacher[ok] = project(cand[ok])
                assert (np.abs(project(reset_teacher)-P) <= bound+1.e-14).all()
        if t not in sizes:
            continue
        endpoint = t*h*div(P,project(raw))
        row = dict(scenario=scenario,alpha=alpha,N=t,h=h,reps=reps)
        for key in keys:
            if key.startswith("reset") and scenario!="diagonal":
                continue
            val = z[key]-endpoint if key.startswith("pre") else z[key].copy()
            record(row,key,val)
            if alpha == .5:
                record(row,key+"_scaled",val/np.sqrt(t))
            if oldn:
                norm = (np.log(t/oldn) if alpha==1 else np.sqrt(t)-np.sqrt(oldn))
                record(row,key+"_slope",(val-old[key])/norm)
            old[key] = val
        if scenario=="diagonal":
            row.update(resets=scheduled,mean_accepted=accepted.mean(),
                       mean_recovery_updates=recovery.mean())
        rows.append(row)
        oldn = t
    return rows

if __name__=="__main__":
    seeds = np.random.SeedSequence(SEED).spawn(len(SIZES)+2)
    rows = []
    for n,seed in zip(SIZES,seeds[:len(SIZES)]):
        rows += run(n,.5,1024,"diagonal",(n,),seed)
        print(n, {k:round(rows[-1][k],5) for k in ('pre_scaled','kl_scaled','reset_kl_scaled','reset_logratio_scaled')},flush=True)
    for alpha,seed in zip((.5,1.),seeds[-2:]):
        rows += run(64,alpha,1024,"fixed",SIZES,seed)
        print("fixed",alpha,{k:round(rows[-1][k],5) for k in ('pre_slope','kl_slope')},flush=True)
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/"coding.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
