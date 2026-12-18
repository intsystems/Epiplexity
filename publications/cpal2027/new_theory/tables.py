"""Generate the LaTeX tables and plot data from the saved simulation output."""
from pathlib import Path
import math
import csv

base=Path(__file__).resolve().parent
res=base/'results'
def rows(name):
    with (res/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def pair(x,key,se=None):
    if se is None: se=key+'_se'
    return ("$%.3f"%float(x[key]))+r'\,\pm\,'+("%.3f$"%float(x[se]))
def put(name,tab):
    (res/(name+'.tex')).write_text(''.join(' & '.join(line)+r' \\'+'\n' for line in tab))
def spec(n):
    return f'{int(n):,}'
shift=rows("shift")
put('shifttable',[[spec(x['N']),x['b'],*(pair(x,k) for k in ('pre','kl','logratio')),f"{float(x['info']):.3f}"] for x in shift])
dia=[r for r in rows("coding") if r["scenario"]=="diagonal"]
finite=[r for r in rows("finite") if r["scenario"]=="diagonal"]
put("codingtable",[[spec(x['N']),*(pair(x,k) for k in ('pre_scaled','kl_scaled','reset_kl_scaled','reset_logratio_scaled'))] for x in dia])
sc=rows("scenery")
put("scenerytable",[[spec(x['h']),f"{float(x['joint_scaled']):.4f}",pair(x,'joint_mc_scaled','joint_se_scaled'),f"[{math.floor(float(x['lower_scaled'])*10000)/10000:.4f}, {math.ceil(float(x['upper_scaled'])*10000)/10000:.4f}]",pair(x,'product_mc_scaled','product_se_scaled')] for x in sc])
with (res/'curves.dat').open('w') as f:
    print('k pre kl reset theorpre theorkl preerr klerr',file=f)
    for x,y in zip(dia,finite):
        print(int(math.log2(float(x["N"]))),x['pre_scaled'],x['kl_scaled'],x['reset_kl_scaled'],y['pre_scaled'],y['kl_scaled'],1.96*float(x['pre_scaled_se']),1.96*float(x['kl_scaled_se']),file=f)

# Post-update comparison from the fixed shift and walk trajectories.
pt=[]
for source,label in [('shift','Shift, $b=17$'),('walk','Walk, $h=64$')]:
    for alpha,al in ((1.0,'$1$'),(0.5,'$1/2$')):
        row,=[r for r in rows('learning') if r['source']==source and
              int(r['N'])==65536 and float(r['alpha'])==alpha]
        f=65536**alpha
        pt.append([label,al]+[r'$%.3f\,\pm\,%.3f$'%(f*float(row[k]),f*float(row[k+'_se']))
                             for k in ('teacher','student','next_kl')])
put("pointwise",pt)
