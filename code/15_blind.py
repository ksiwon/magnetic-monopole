"""Pre-comparison SI calculations. Model tests only. Run from anywhere."""
from math import pi,sqrt,log,exp,acos
from pathlib import Path
import json
from scipy.constants import h,hbar,c,e,mu_0,k,atomic_mass
from scipy.integrate import quad,solve_ivp

g=h/(mu_0*e)
K=g*g*mu_0/(4*pi)
yr=365.25*86400
B=50e-6
GeV=1e9*e/c**2
m=1e10*GeV
u=m/2
F=8e-16  # numerical reference only, cm^-2 s^-1 sr^-1
out={}
# Dipole d=g*r. Radiation amplitude sum at beta -> 0.
# Angular integration of vector far fields, independent normalization:
# dP/dOmega=mu0/(16 pi^2 c^3) |sum g_i a_i transverse|^2
a=sqrt(.208*K/(g*B))
acc=K/(u*a*a)
P=quad(lambda x:2*pi*mu_0*(2*g*acc/2)**2*(1-x*x)/(16*pi*pi*c**3),-1,1,epsabs=0)[0]
tau=u*u*c**3*a**3/(4*K*K)
tn=quad(lambda r:K/(2*r*r)/(P*(a/r)**4),1e-4*a,a)[0]
assert abs(tau/tn-1)<1e-9
out['vacuum']={'a_m':a,'E_eV':K/(2*a*e),'yr_TeV':tau/yr*1e-14,
               'm_GeV_4.5Gyr':1e10*sqrt(4.5e9*yr/tau),'numerical_ratio':tn/tau,
               'm_GeV_13.8Gyr':1e10*sqrt(13.8e9*yr/tau),
               'L_over_hbar':sqrt(u*K*a)/hbar,'v_over_c':sqrt(K/u/a)/c}
# Hyperbolic single encounter. Integrate powers along exact orbit vs parabolic analytic.
for beta in (1e-4,1e-3):
    v=beta*c
    r0=K/(u*c*c)
    rp=r0*(pi/sqrt(2)/beta**2)**.4
    ecc=1+u*v*v*rp/K
    p=rp*(1+ecc)
    H=sqrt(K*p/u)
    th=acos(-1/ecc)
    dE=quad(lambda t:2*K**3/(3*u*u*c**3)*((1+ecc*__import__('math').cos(t))/p)**2/H,
            -th,th,epsabs=0)[0]
    assert abs(dE/(.5*u*v*v)-1)<.001
    sigma=pi*(H/v)**2*1e4  # cm^2
    n=4*pi*F/(100*v)  # both signs
    R=(n/2)**2*sigma*v*100
    dt=1e10*yr
    npair=n/2*(dt*n/2*sigma*v*100) # dilute gas
    out['halo'+str(beta)]={'n_cm3':n,'rp_m':rp,'L_hbar':u*H/hbar,
        'photon_scale':dE*rp**2/(hbar*H),'sigma_cm2':sigma,'hyper_check':2*dE/u/v**2,
        'R_cm3_s':R,'pairs_cm3_if_all_survive':npair,'pair_F_same_speed':npair*100*v/(4*pi),
        'DMonly_pair_F_at_0.3GeVcm3':npair*100*v/(4*pi)*(.3/1e10/n)**2}
# Elastic channel: free stationary target, dQ2/dx=2M S. Relative kicks half difference.
# Heat supplied (before damping) over V0->0 = (1-rho)*fraction*M*V0^2/2.
V=.001*c
M=24*atomic_mass
N=2700/M
Z=12
for speed in [V,V/10]:
    # straight bare nucleus impulse q=Z hbar/b truncated at screening length
    b0=Z*hbar/(2*M*speed)
    for bs in (1e-11,5e-11):
        S=N*pi*(Z*hbar)**2/M*log(bs/b0)
        S2=quad(lambda l:2*pi*N*exp(2*l)*(Z*hbar/exp(l))**2/(2*M),log(b0),log(bs),epsabs=0)[0]
        assert abs(S2/S-1)<1e-10
        out[f'bare{speed:.0f}_{bs}']={'bmin_m':b0,'MeV_cm2_g':S/e/1e6/270,
            'eV_transfer_at_cut':(Z*hbar/bs)**2/(2*M*e)}
out['kick_eV']={str(f):f*M*V*V/(2*e) for f in (.001,.01,.1,1)}
# Deterministic linear stopping S=lambda V, separated immediately and field transverse
# actual distance at a chosen time, no static trapping
for S0 in (.1,1,10): # MeV cm^2/g at V
    t=m*V/(S0*1e6*e*270)
    T=log(100)
    drift=2*g*B/m*t*t
    sol=solve_ivp(lambda x,y:[y[1],1-y[1]],(0,T),[0,0],rtol=1e-10,atol=1e-12)
    assert abs(sol.y[0,-1]-(T-1+exp(-T)))<1e-9
    out['stop'+str(S0)]={'t_s':t,'range_m':V*t,'split_at_1pct_m':drift*sol.y[0,-1],
                          'pair_kg_inv_1Gyr_ref_uniform':pi*F*1e9*yr*1e4/(2700*V*t)}
out['retention']={str(temp):k*temp/e*log(1e13*1e9*yr) for temp in (300,600,1000)}
out['acceptance']={str(r):F/r for r in (1,.001,1e-6)}
out['bore_per_yr_at_ref']=pi*8*F*yr
file=Path(__file__).resolve().parents[1]/'data/15_blind.json'
file.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
