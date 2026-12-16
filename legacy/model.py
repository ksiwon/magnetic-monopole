"""Conditional Coulomb-pair model, not experimental data. Python 3 + numpy.
Run: python model.py. Writes thresholds.csv and trajectories.csv beside script.
"""
import math, csv
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
h=6.62607015e-34; e=1.602176634e-19; c=299792458.; mu0=1.25663706127e-6
hbar=h/(2*math.pi); g=h/(mu0*e); K=mu0*g*g/(4*math.pi)
alpha=K/(hbar*c)
mu=1e12*e/(2*c*c); a0=hbar*hbar/(mu*K)
with (D/'thresholds.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['field_T','binding_ceiling_eV','circular_radius_at_ceiling_m','formal_n','orbital_speed_over_c','orbital_period_s'])
 for B in [5e-5,.001,.01,.1,1,10]:
  Eb=2*math.sqrt(K*g*B);a=K/(2*Eb);n=math.sqrt(a/a0);v=math.sqrt(K/(mu*a));t=2*math.pi*math.sqrt(mu*a**3/K)
  w.writerow([B,Eb/e,a,n,v/c,t])
# Dimensionless r''=-r/|r|^3 + b(t) zhat, r0=a, t0=sqrt(mu*a^3/K).
# Uniform random orientations/phase of circular orbits. Escape proxy r>20a, z>0,
# outward radial speed; remove r<0.02a (unresolved core). No survival/quantum rate.
def ensemble(bmax,dt=.01,n=128,seed=101):
 rng=np.random.default_rng(seed);r=rng.normal(size=(n,3));r/=np.linalg.norm(r,axis=1)[:,None]
 v=rng.normal(size=(n,3));v-=np.sum(v*r,axis=1)[:,None]*r;v/=np.linalg.norm(v,axis=1)[:,None]
 status=np.zeros(n,dtype=int); ramp=4*math.pi;end=44*math.pi
 def acc(x,b):
  a=-x/np.maximum(np.linalg.norm(x,axis=1),.02)[:,None]**3;a[:,2]+=b;return a
 def field(t): return bmax*min(t/ramp,1.)
 for j in range(math.ceil(end/dt)):
  ix=np.flatnonzero(status==0)
  if not len(ix):break
  x=r[ix];u=v[ix];t=j*dt;aa=acc(x,field(t));xn=x+u*dt+.5*aa*dt*dt
  un=u+.5*(aa+acc(xn,field(t+dt)))*dt;r[ix]=xn;v[ix]=un
  rad=np.linalg.norm(xn,axis=1);esc=(rad>20)&(xn[:,2]>0)&(np.sum(xn*un,axis=1)>0)
  status[ix[esc]]=1;status[ix[rad<.02]]=2
 return (np.sum(status==1),np.sum(status==2),np.sum(status==0))
with (D/'trajectories.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['b_dimensionless','dt','n','escape_proxy','core_unresolved','not_escaped_by_end'])
 for b in [0,.03,.0625,.1,.25,1]:
  for dt in [.02,.01]:
   result=ensemble(b,dt);w.writerow([b,dt,128,*result]);print(b,dt,*result)
print('g, K, alpha_g, a0:',g,K,alpha,a0)
