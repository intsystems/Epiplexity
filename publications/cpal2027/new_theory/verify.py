import sympy as sp
import csv,math
from pathlib import Path
from statistics import mean
g,u,v,b,e,f,s,t,x=sp.symbols('g u v b e f s t x', nonzero=True)
r=1-g
a=r*u
c=r*v+g*b
Un=a+g*e
Vn=c+g*f
z=sp.Matrix([u*u,u*v,v*v])
w=sp.Matrix([Un**2,Un*Vn,Vn**2])
L=sp.Matrix([[2,0,0],[-1,2,0],[0,-2,2]])
err=sp.Matrix([g*u**2,g*u*v+u*(b-u)-g*u*b,g*v**2+2*v*(b-u)-2*g*v*b+g*(1-1/s)*b**2])
noise=sp.Matrix([2*a*e+g*(e*e-1),a*f+c*e+g*e*f,2*c*f+g*(f*f-1+b*b/s)])
d=sp.Matrix([1,0,1])
assert sp.simplify((w-z)/g-(-L*z+g*d+err+noise))==sp.zeros(3,1)
print('Exact two-dimensional recursion and all drift terms verified.')
for delta in [0,1]:
 mat=L-sp.eye(3)*delta
 inv=mat.inv()*d
 coeff=(sp.Matrix([[1,-2,1]])*inv)[0]/2
 assert coeff==[sp.Rational(3,8),1][delta]
 print('Triangular system:',list(inv),coeff)
for ei in [-1,1]:
 for zi in [-1,1]:
  ut=((t-1)*u+ei)/t
  vt=((t-1)*v+zi)/t
  first=t*ut**2-(t-1)*u**2
  second=t*vt**2-(t-1)*v**2
  rt=1-1/t
  assert sp.simplify(first-(1/t-rt*u*u+2*rt*u*ei))==0
  assert sp.simplify(first+second-(2/t-rt*(u-v)**2+2*rt*v*(b-u)+2*rt*(u*ei+v*(zi-b))))==0
print('Pathwise potential equations verified on every pair of signs.')
T=sp.log((1-(x*u)**2)/(1-(x*v)**2))/2+x*u*(sp.atanh(x*u)-sp.atanh(x*v))
assert sp.simplify(sp.series(T,x,0,4).removeO()-x*x*(u-v)**2/2)==0
print('Bernoulli KL expansion verified.')
with open('results/shift.csv') as fp:
 rows=list(csv.DictReader(fp))
 for key in ['pre','kl','logratio','info']:
  inc=(float(rows[-1][key])-float(rows[-2][key]))/math.log(4)
  print(key,'increment',inc)
  if key!='info':
   assert abs(inc-float(rows[-1][key+'_slope']))<1e-12
  else:
   assert abs(inc-1)<1e-12
from scipy.integrate import quad
C=2/(math.pi*math.sqrt(2*math.pi))*quad(lambda v:math.atan(math.sqrt(2)/v),0.,1.)[0]
with open("results/scenery.csv") as f:
 srow=list(csv.DictReader(f))[-1]
 assert abs(C-float(srow["product_limit"]))<1.e-12
 print('Product constant from integral =',C)
print('All checks passed')

# Verification of replay, paired contrasts, independent sign test and archive.
import numpy as np
from endpoint import wilson, LIMIT
from learning import validate
from archive import read_archive
from scipy.stats import spearmanr
def tab(name):
 with open("results/"+name+".csv") as fp:
  return list(csv.DictReader(fp))
learning=tab("learning")
for row in learning:
 row["alpha"]=float(row["alpha"]);row["N"]=int(row["N"])
validate(learning)
assert len(learning)==240
paths=np.genfromtxt('results/shift_paths.csv',delimiter=',',names=True)
assert len(paths)==4096
r=tab('shift_paired')[-1]
for score in ['pre','kl','teacher']:
 dif=paths[score+'_half']-paths[score+'_one']
 assert np.isclose(dif.mean(),float(r[score]))
 assert np.isclose(dif.std(ddof=1)/np.sqrt(len(dif)),float(r[score+'_se']))
assert np.count_nonzero(paths['pre_half']<0)==618
new=np.loadtxt('results/endpoint_paths.csv',skiprows=1)
assert len(new)==8192 and np.count_nonzero(new<0)==1266
rr=tab("endpoint")[-1]
lo,hi=wilson(1266,8192)
assert np.allclose([lo,hi,new.mean(),LIMIT],[float(rr[key]) for key in ('lo','hi','average','limit')])
assert np.isclose(LIMIT,math.erfc(1.0))
g,n,k=read_archive()
assert np.all(k<n) and np.isclose(spearmanr(n,k).statistic,0.9454545454545454)
assert np.isclose(np.median(k/n),.272279792746114)
print('Learning traces, paired contrasts, sign counts and benchmark ratios verified.')
