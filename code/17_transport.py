"""Test transport assumptions independently of 13/14. SI unless marked."""
import json
from pathlib import Path
import numpy as np
from scipy.constants import h,hbar,c,mu_0,e,k,atomic_mass,physical_constants
from scipy.integrate import quad
from scipy.special import gammainc
from math import pi,sqrt,exp,log,expm1
D=Path(__file__).resolve().parents[1]/'data'
o={}
g=h/mu_0/e
a0=physical_constants['Bohr radius'][0]
# Straight-line small angle impulse integral in the BFT helium potential.
# q = e/V * int dU[eV]/db[Bohr] dz[Bohr]
def Q(b):
    def force(z):
        r=np.hypot(z,b)
        return 27.2114*.05*(.0246+4*r**3)*b/(r*(.084+.0246*r+r**4)**2)
    return 2*quad(force,0,np.inf)[0]
# Independent classical central scattering. r=turn/(1-t^2) removes the root.
from scipy.optimize import brentq
def sigma_exact(v):
    E=2*atomic_mass*v*v/e
    def U(r):return 27.2114*.05/(.084+.0246*r+r**4)
    def integrand(b):
        def rad(r):return 1-(b/r)**2-U(r)/E
        r0=brentq(rad,b,100,xtol=1e-14)
        half=quad(lambda t:2*t*b/r0/sqrt(rad(r0/(1-t*t))),0,1,epsabs=1e-8)[0]
        return b*2*np.cos(half)**2
    return 2*pi*a0*a0*quad(integrand,0,20,epsabs=1e-10)[0]
I=quad(lambda b:b*Q(b)**2,0,20)[0]
for beta in (1e-4,2e-4,1e-3):
    v=c*beta
    S=2e28*pi*a0*a0*(e/v)**2*I/(4*atomic_mass)
    o[str(beta)]={'exact_A2':sigma_exact(v)*1e20,'He_MeV_per_cm':S/e*1e-8,'He_transport_A2':S/(2e28*4*atomic_mass*v*v)*1e20}
M=28*atomic_mass
m=1e19*e/c**2
V=.001*c
def nuclear(x):
    return max(0,log(.885*a0*14**(-1/3)*2*M*V*x/(14*hbar)))*pi*(14*hbar/M)**2/(1e9*e*.1)
# compare constant-orientation growth integral with a finite drag history. x=V/V0
def test(A,ke,gap,start,weight):
    def loss(x):
        at=A*.001*x/(1+(x/.214)**3)
        nuc=nuclear(x)
        return at+nuc+ke*.001*x*exp(-gap/x),nuc+weight*at
    def G(x): return (loss(1)[0]/loss(x)[0])**(2/3)*x**(-4/3)
    def integ(f): return quad(f,.001,start,points=[.01,.214],epsabs=1e-15,epsrel=2e-7)[0]
    I=integ(lambda x:M*V**2/e*x*loss(x)[1]/loss(x)[0]/G(x))
    def force(x):return loss(x)[0]*270*1e9*e
    R=m*V**2*integ(lambda x:x/force(x))
    drift=2*g*50e-6*m*V**2*integ(lambda x:x/force(x)**2)
    exact=m*V**2*integ(lambda x:x*(2*g*50e-6)/(force(x)**2-(g*50e-6)**2))
    assert abs(drift/exact-1)<.005
    return dict(A=A,k_e=ke,gap_over_beta0=gap,start=start,atomic_noise_weight=weight,
                S0=loss(1)[0],I_eV=I,R_m=R,field_m=drift,exact_m=exact)
o['laws']=[test(*args) for args in [(0,27,0,1,1),(2300,27,0,1,1),(2300,27,0,1,0),
    (2300,27,.9,1,1),(2300,27,0,.3,1),(0,100,0,1,1),(0,50,0,1,1)]]
assert abs(o['laws'][0]['I_eV']/338.44-1)<1e-4
# Backward first passage solution for white isotropic, phase averaged diffusion.
# Check with absorbing Euler simulation. normalized final I=1
rng=np.random.default_rng(20261216)
o['survival']=[]
for x in (.2,.5,1,3):
    P=gammainc(2.5,1.5*x)
    rec=[x,P]
    for steps in (128,512):
        z=np.full(30000,float(x))
        for _ in range(steps):
            z+=-1/steps+np.sqrt(4*z/(3*steps))*rng.standard_normal(len(z))
            z=z[z>0]
        rec.append(len(z)/30000)
        assert abs(rec[-1]-P)<.013
    o['survival'].append(rec)
# Static isotropic separation, probability of common short impact parameter
o['overlap']={str(d):1-sqrt(1-(.1/d)**2) for d in (2.25,20,1000)}
# one isotope distributed through homogeneous rock; cross section for one capture
o['capture_1pct_cm2']=1/(.01*2700/M*260)*1e4
o['Si28_KE_eV']=.5*M*V*V/e
# thermally biased hops on simple cubic lattice with rates nu/6 each
T=300
t=31557600*1e9
l=3e-10
o['hops']=[]
for B in (0,5e-5):
    for U in (.8,1,1.2,1.5):
        n=1e13*t*exp(-U*e/k/T)
        z=g*B*l/(2*k*T)
        mean=n*l*np.sinh(z)/3
        rms=l*sqrt(n*(2+np.cosh(z))/3)
        o['hops'].append(dict(B=B,U_eV=U,hops_zero=n,drift_m=mean,rms_m=rms))
# profile for exhumation: 2z/R^2. Survival exp(-z/ell), finite age.
o['erosion']=[]
for Myr in (.1,1,10,100,1e6):
    ell=Myr*10
    zmax=min(260,10*100)
    fac=quad(lambda z:2*z/260**2*exp(-z/ell),0,zmax,epsabs=1e-18)[0]
    analytic=2*(ell/260)**2*(-expm1(-zmax/ell)-zmax/ell*exp(-zmax/ell))
    assert abs(fac-analytic)<1e-9
    o['erosion'].append([Myr,fac,pi*8e-16*31557600*1e6*1e4/(2700*10)*fac])
(D/'17_transport.json').write_text(json.dumps(o,indent=2)+'\n',encoding='utf8')
