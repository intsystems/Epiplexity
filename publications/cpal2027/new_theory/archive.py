"""Recompute descriptive checks from the published CPAL table (million bits).
Source: https://github.com/intsystems/Epiplexity/blob/11bf4938ea70be029cb94db65a5db92c64336a46/publications/cpal2027/data/rows.tex
The publicly rounded values are sufficient to recover the ranks.
"""
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import csv
ROOT=Path(__file__).resolve().parent
def read_archive():
    with (ROOT/'source'/'rows.tex').open() as fp:
        rows=[[v.strip() for v in x.split('&')] for x in fp if '&' in x]
    names=[r[0] for r in rows]
    a=np.asarray([float(r[1]) for r in rows])
    k=np.asarray([float(r[2]) for r in rows])
    assert len(set(names))==len(a)==11 and np.all(a>0)
    return names,a,k
if __name__=='__main__':
    names,a,k=read_archive()
    r=k/a
    print('Spearman',spearmanr(a,k).statistic, 'num KL < area',(r<1).sum(),
          'min, median, max',np.quantile(r,[0,.5,1.]))
    with (ROOT/'results'/'archive.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['generator','area_Mbit','sampled_KL_Mbit','ratio'])
        writer.writerows(zip(names,a,k,r))
