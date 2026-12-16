"""Test slow orbit averaging against the rapid-heating limit of the same noise.
The two survival functions count first crossings of E=0, not irreversible escape.
"""
import json
from pathlib import Path
from math import pi,sqrt,sin,exp,log
from scipy.constants import h,c,mu_0,e,atomic_mass
from scipy.integrate import solve_ivp
from scipy.special import gammainc,jn_zeros,j0,j1
from scipy.sparse import diags
from scipy.sparse.linalg import factorized
import numpy as np
R=Path(__file__).resolve().parents[1]
g=h/(mu_0*e)
K=g*g*mu_0/(4*pi)
V=1e-3*c
M=28*atomic_mass
# Same initial stopping benchmark as 17 but no imported values.
aB=5.2917721e-11
Sn=pi*(14*h/(2*pi*M))**2*log(.885*aB*14**(-1/3)*2*M*V*2*pi/(14*h))/(.1*1e9*e)
Sa=2.3/(1+(1/.214)**3)
out={'times':[]}
for mass in (1e9,1e10,1e11):
    m=mass*1e9*e/c**2
    for Eb in (3,10,30,100):
        a=K/(2*Eb*e)
        period=2*pi*sqrt(m*a**3/(2*K))
        for w in (0,1):
            f=(Sn+w*Sa)*270*1e9*e
            H=M*V*f/m
            t=Eb*e/H
            drag=m*V/((Sn+Sa+.027)*270*1e9*e)
            # Direct circular Kepler integration in units of initial radius, orbital speed
            def ode(_,u):
                return [u[2],u[3],-u[0]/np.hypot(*u[:2])**3,-u[1]/np.hypot(*u[:2])**3]
            def zero(_,u):return u[1]
            zero.direction=1
            sol=solve_ivp(ode,(0,7),[1.,0.,0.,1.],events=zero,rtol=1e-10,atol=1e-12)
            assert abs(sol.t_events[0][-1]-2*pi)<1e-8
            # Energy conservation: an accumulated elastic column f*x transfers M/m times that energy.
            x=m/M*(Eb*e)/f
            assert abs(x/V/t-1)<1e-12
            out['times'].append(dict(mass=mass,E_eV=Eb,w=w,period_s=period,t_heat_s=t,
                                    distance_m=x,orbits=t/period,heat_to_drag=t/drag))
# With position frozen over t << P/(2pi), velocity is Brownian in a ball of radius
# sqrt(2) in units of v_orb. Time u = deposited energy / E_initial. D=1/6.
# W(r,u)=r S(r,u) solves heat equation with zero endpoints and W(r,0)=r.
B=sqrt(2)
def exact(u):
    return 2*B/pi*sum((-1)**(j+1)*sin(j*pi/B)*exp(-j*j*pi*pi*u/12)/j for j in range(1,101))
def finite_difference(n):
    r=np.linspace(0,B,n+1)
    y=r[1:-1].copy()
    dt=1/n
    op=diags([1,-2,1],[-1,0,1],shape=(n-1,n-1),format='csc')*dt/(12*(B/n)**2)
    eye=diags([1],[0],shape=op.shape,format='csc')
    step=factorized(eye-op)
    plus=eye+op
    result={}
    for j in range(1,5*n+1):
        y=step(plus@y)
        if j in (n//3,n,2*n,5*n):
            result[j/n]=np.interp(1,r[1:-1],y)
    return result
lo=finite_difference(300)
hi=finite_difference(600)
out['first_passage']=[]
for u in sorted(hi):
    S=exact(u)
    assert abs(hi[u]-S)<1e-5 and abs(lo[u]-S)<3e-5
    out['first_passage'].append(dict(heating_over_binding=u,frozen=S,fd300=lo[u],fd600=hi[u],
                                      averaged=gammainc(2.5,1.5/u)))
# Test a finite heating time at u=1. Resolve a 3D Coulomb orbit; no field or drag.
# Transverse kicks are a limiting anisotropy, not a material cross section.
def disk(parallel):
    roots=jn_zeros(0,40)
    R2=2-int(parallel)
    return float(sum(2*j0(roots*sqrt((R2-1)/R2))*np.exp(-roots**2/(4*R2))/(roots*j1(roots))))
def first_exit(omega,steps,parallel=None,n=24000):
    rng=np.random.default_rng(201216+steps)
    dt=1/steps
    x=np.zeros((n,3))
    v=x.copy()
    x[:,0]=1
    v[:,2 if parallel else 1]=1
    survived=np.ones(n,dtype=bool)
    raw=survived.copy()
    noise=np.array([1,1,1])/sqrt(3) if parallel is None else np.array([1,1,0])/sqrt(2)
    def inv_r():return 1/np.sqrt(np.einsum('ij,ij->i',x,x))
    def margin():
        if parallel is not None:
            return np.sqrt(np.maximum(2*inv_r()-v[:,2]**2,0))-np.hypot(v[:,0],v[:,1])
        return np.sqrt(2*inv_r())-np.sqrt(np.einsum('ij,ij->i',v,v))
    def half():
        v[:]-=.5*omega*dt*x*inv_r()[:,None]**3
    def kick():
        v[:]+=sqrt(dt)*noise*rng.standard_normal(v.shape)
    for _ in range(steps):
        half()
        x+=omega*dt*v
        half()
        old=margin()
        kick()
        new=margin()
        survived &= new>0
        raw &= new>0
        # Local tangent-plane bridge correction for missed crossings.
        dim=3 if parallel is None else 2
        survived &= rng.random(n)>np.exp(-2*dim*steps*np.maximum(old*new,0))
    return float(survived.mean()),float(raw.mean())
ratio=next(r['orbits'] for r in out['times'] if r['mass']==1e10 and r['E_eV']==3 and r['w']==1)
out['finite']=[]
for steps in (128,512):
    for parallel in (None,True,False):
        S,raw=first_exit(2*pi*ratio,steps,parallel)
        target=exact(1) if parallel is None else disk(parallel)
        assert abs(S-target)<.018
        out['finite'].append(dict(steps=steps,parallel=parallel,frozen=target,
                                  survival=S,raw=raw))
    control=first_exit(0,steps)[0]
    assert abs(control-exact(1))<.013
    out['finite'][-3]['frozen_control']=control
(R/'data/20_timescales.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
