"""Classical formation scenarios, mass per pole. No measured abundance."""
import json
from pathlib import Path
from math import pi,sqrt,exp,log
from scipy.constants import hbar,c,e,mu_0,h
from scipy.integrate import solve_ivp,quad
from scipy.optimize import minimize_scalar,root
from scipy.special import gamma
g=h/(e*mu_0)
K=mu_0*g*g/(4*pi)
alpha=K/(hbar*c)
yr=31557600.
# fixed axial angular momentum. y=r^(-1/2), gB/K in units of a^-2
b=(8/9)**4/3
def grad(z):
    x,w,f=z
    r=(x*x+w*w)**.5
    return [x/r**3-x**-3,w/r**3-f,
        (r**-3-3*x*x/r**5+3*x**-4)*(r**-3-3*w*w/r**5)-(3*x*w/r**5)**2]
sol=root(grad,[1.2,.4,.21],tol=1e-12)
assert sol.success and abs(sol.x[-1]-b)<1e-10
af=sqrt(b*K/(50e-6*g))
def tau(a,m):
    return (m*1e9*e/c**2)**2*c**3*a**3/(16*K*K*yr)
# integrate normalized a' instead of substituting into lifetime
m=1e8
age=13.8e9
now=.6*af
initial=af*(age/tau(af,m)+.6**3)**(1/3)
y=solve_ivp(lambda t,y:-age/(3*tau(af,m)*y**2),(0,1),[initial/af],rtol=1e-11,atol=1e-13)
assert abs(y.y[0,-1]-.6)<1e-9
out=dict(b=b,af_m=af,m45=1e8*sqrt(4.5e9/tau(af,m)),m138=1e8*sqrt(age/tau(af,m)),
         initial_m=initial,current_m=now,remaining_yr=tau(now,m),
         limit_initial_T=b*K/(g*initial**2),ode_a_over_af=y.y[0,-1],
         Dicus_n3e13_m1e16_yr=(3e13)**6*hbar/(2*alpha**5*1e25*e*yr))
# Natural units. Y per sign. Eq 17 of astro-ph/9904315 vs direct Maxwell average of 15.
# rel speed v=2 sqrt(T/m) x, PDF=4/sqrt(pi) x^2 exp(-x^2)
C17=pi**1.4/2
C15=8*pi*(pi/sqrt(2))**.4*2**(-1.8)*gamma(.6)/gamma(1.5)
check=quad(lambda x:4/sqrt(pi)*x*x*exp(-x*x)*8*pi*(pi/sqrt(2))**.4*(2*x)**(-1.8),0,20)[0]
assert abs(check/C15-1)<1e-8
out.update(C17=C17,C15=C15,ratio=C15/C17,BPO23_m11=13.4*34**2*1.22e19/1e11*(1e-3/1e11)**.1)
# Toy radiation era after e+- destruction down to equality. No extra production.
Mp=1.22e19
Ti,Tf=5e-5,8e-10
s0,boost,v0=3000.,2e5,1e-3*c*100
Y=1e-26
samples=[]
for m in (1e9,1e10,1e11,1e16):
    for p in (1,2):
        # T_M = Ti*(T/Ti)^p. Analytic integral of s <sigma v>/H over dln(Ti/T).
        d=.9*p-1
        J=(2*pi*pi/45*3.91/(1.66*sqrt(3.36))*Mp*C17*alpha**2/m**2*
           Ti*(m/Ti)**.9*((Ti/Tf)**d-1)/d)
        # Integrate directly in cosmic time in GeV^-1 via log t
        t0=Mp/(3.32*sqrt(3.36)*Ti**2)
        def rhs(x,y):
            T=Ti*exp(-x/2)
            Tm=Ti*(T/Ti)**p
            return [t0*exp(x)*2*pi*pi/45*3.91*T**3*C17*(alpha/m)**2*(m/Tm)**.9*(1-Y*y[0])**2]
        num=solve_ivp(rhs,(0,2*log(Ti/Tf)),[0],rtol=2e-11,atol=1e-12).y[0,-1]
        assert abs(num*(1+Y*J)/J-1)<1e-9
        n=num*Y*Y*s0
        flux=n*boost*v0/(4*pi)
        samples.append(dict(m=m,p=p,J=J,Ypair=num*Y*Y,mean_cm3=n,local_F=flux,
                            events_km2_10yr=flux*pi*1e10*10*yr,
                            Y_for_one_km2_10yr=Y/sqrt(flux*pi*1e10*10*yr)))
out['supply']=samples
out['local_F_free_if_same_boost']=boost*s0*Y*v0/(4*pi)
out['Y_if_Fref_same_boost']=8e-16*4*pi/(boost*s0*v0)
out['friction_ratio_before_1e10']=1e10/(1.22*.184*Mp)
out['friction_ratio_after_naive']=out['friction_ratio_before_1e10']*1e9
(Path(__file__).resolve().parents[1]/'data/16_supply.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
