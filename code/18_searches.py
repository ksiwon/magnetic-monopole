"""Exposure benchmarks and response tests, not detector limits."""
from pathlib import Path
import json
import numpy as np
from math import log,pi,sqrt,tanh
from scipy.constants import c,h,e,mu_0
from scipy.optimize import brentq
from scipy.integrate import solve_ivp,quad
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
R=Path(__file__).resolve().parents[1]
yr=31557600
F=8e-16
CL=log(10)
out={}
# Continuous slowing S=k beta gives beta(x)=beta_in*(1-d*x), x in [0,1].
# With uniform hit density along path, t is proportional to -ln(1-d*x).
def r2(d):
    y=1-d
    L=log(y)
    a=(1-y*(1-L))/d
    b=(2-y*(L*L-2*L+2))/d
    xt=(1-y*(1-L)-(.25-y*y*(.25-.5*L)))/d**2
    return 12*(xt-.5*a)**2/(b-a*a)
d0=brentq(lambda d:r2(d)-.95,.3,.99)
x=(np.arange(10000)+.5)/10000
def direct(d):return np.corrcoef(x,-np.log1p(-d*x))[0,1]**2
assert abs(brentq(lambda d:direct(d)-.95,.3,.99)-d0)<1e-7
# 10m averaged density 1 g/cm3. k is per column, not per cm.
b=.001
Xdet=1000
Xair=1330
kdet=12
kair=27
out['timing']=dict(d0=d0,r2_half=r2(.5),r2_80=r2(.8),m_enter=kair*Xair/b,
 m_full=(kair*Xair+kdet*Xdet)/b,m_time=(kair*Xair+kdet*Xdet/d0)/b,
 m_end06=(kair*Xair+kdet*Xdet)/.0004,
 t_us=1e6*10/b/c,t_miss_us=1e6*10/b/c*(-log(1-d0)/d0-1),
 X_eff=CL/6.6e-16,expected=F*CL/6.6e-16)
out['acceptance']=[]
for r in [0,.01,.1,.5,1]:
    out['acceptance'].append([r,CL*F/6.6e-16*r,6.6e-16/r if r else None])
# solar radioactive signal under the assumptions in 1203.0940 (6)-(9)
fp=50*6e23*c*100*1e-27/.0017
I90=166.6
N90=I90*4*pi*(1.5e13)**2/(1.2*fp)
ts=4.6e9*yr
geo=4*pi**2*(7e10)**2*ts
out['solar']=dict(fp=fp,N90=N90,F_focus4=7.1e17/(4*geo),F_focus5=7.1e17/(5*geo),
             baseline_I_at_1e_minus24=5*geo*1e-24*fp*1.2/(4*pi*(1.5e13)**2),
             direct_to_SK=6.3e-24/F)
out['solar_loss']=[]
# normalized N to N_lim; time in solar ages; dN/dt = q - lambda*N^2
for lam in [0,1,10,1e3,1e6,1e9]:
    def end(q):return sqrt(q/lam)*tanh(sqrt(q*lam)) if lam else q
    q=brentq(lambda q:end(q)-1,.01,2*(1+lam))
    num=solve_ivp(lambda t,u:q-lam*u*u,(0,1),[0.],method='Radau',rtol=1e-8,atol=1e-11)
    assert abs(num.y[0,-1]-1)<1e-7
    out['solar_loss'].append([lam,lam/(ts*7.1e17),q,q*6.3e-24])
# Signal scales and sample false candidates (assumed independent for accidental estimates only).
g=h/e/mu_0
s=pi*F*yr
o=out['screen']={}
o.update(loop_nA=h/e/1e-6*1e9,moon_kg=CL/20,meteor_kg=CL/112,
         moon_events_001=.01*20,meteor_events_001=.01*112,
         mica_events=s*100*1e9,mica_events_low=pi*1e-18*yr*100*1e9,
         mica_blank_per_cm2=.1/100,magnet_yr=s*8,
         polar_I95=log(20)/5e-22,polar_at_1e_minus22=log(20)*.2,
         ice_scans=13.2/(2*pi*.049**2),p_rock=5/678,
         B_pT=mu_0*g/(4*pi*.01**2)*1e12,time_ns=.01/(b*c)*1e9,
         plane_m2_yr=s*1e4,sensor_yr=s*pi,noise_pT=1e-3*sqrt(b*c/.01),
         accidental_yr=2*1e-6*.1**2*yr,
         sample_100kg=CL/100,split_100kg_kg=CL/(100*.99**2),
         sample_rock_nominal=CL/23.4,ice_raw_flags=13.2/(2*pi*.049**2)*5/678)
o['ice_three_independent']=o['ice_raw_flags']*(5/678)**2
o['ice_p_for_point1']=.1/o['ice_scans']
o['magnetic_work_GeV']=g*1e-10*3.086e16/e/1e9
o['light_flux_needed']=CL/(1e4*pi*yr)
(R/'data/18_searches.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
fig,axs=plt.subplots(1,2,figsize=(10,4.25),layout='constrained')
ax,ay=axs
ds=np.linspace(.02,.99,250)
ax.plot(ds,[r2(d) for d in ds],color='#11625b',lw=2.6)
ax.axhline(.95,color='#ac451f',ls='--')
ax.axvline(d0,color='#ac451f',ls=':')
ax.text(.1,.90,'Ideal time fit cut at %.3f'%d0)
ax.set(xlabel='Fraction of entry speed lost on track',ylabel='Squared time-position correlation',title='A   Slow track, uniform spatial sampling')
ls=np.geomspace(.01,1e9,200)
ay.loglog(ls,[brentq(lambda q:sqrt(q/z)*tanh(sqrt(q*z))-1,.01,2*(1+z))*6.3e-24 for z in ls],lw=2.6,color='#11625b')
ay.axhline(F,color='#ac451f',ls='--',label='Reference flux')
ay.legend(frameon=False)
ay.set(xlabel='Quadratic loss strength at limiting population',ylabel='Conditional flux scale (cm$^{-2}$ s$^{-1}$ sr$^{-1}$)',title='B   Solar capture with losses')
for a in axs:
    a.grid(alpha=.17)
    a.spines[['right','top']].set_visible(False)
fig.savefig(R/'figures/18_searches.png',dpi=170)
