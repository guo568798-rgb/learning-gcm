"""Annual, hemispherically symmetric, diffusive surface energy-balance model.

Temperature is in deg C, time is in years, and radiative flux is in W m-2.
Equal-area latitude cells with finite-volume face fluxes; NumPy only.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Params:
    n: int = 90
    A: float = 210.
    B: float = 2.
    D: float = .6
    C: float = 4.0
    alpha_o: float = .30
    alpha_i: float = .62
    Tf: float = -10.
    width: float = 2.
    s2: float = -.48


class Model:
    def __init__(self, p=Params()):
        self.p = p
        if not (p.n >= 4 and p.D >= 0 and p.B>0 and p.C>0 and p.width>0
                and 0 <= p.alpha_o <= p.alpha_i < 1):
            raise ValueError("invalid diffusion, feedback, heat capacity or grid")
        faces = np.linspace(0, 1, p.n+1)
        self.mu = .5*(faces[1:]+faces[:-1])
        # Exact cell average of P2 = (3*mu**2-1)/2 on an equal-area grid.
        self.p2 = (faces[1:]**2 + faces[1:]*faces[:-1] + faces[:-1]**2 - 1)/2
        self.q = (1+p.s2*self.p2)/4
        g = (1-faces[1:-1]**2)*p.n**2
        self.off = p.D*g
        diag = np.zeros(p.n)-p.B
        diag[:-1] -= self.off
        diag[1:] -= self.off
        self.linear = np.diag(diag)+np.diag(self.off,1)+np.diag(self.off,-1)

    def absorptivity(self,T):
        t = np.tanh((np.asarray(T)-self.p.Tf)/self.p.width)
        a = 1-self.p.alpha_o-.5*(self.p.alpha_i-self.p.alpha_o)*(1-t)
        da = .5*(self.p.alpha_i-self.p.alpha_o)*(1-t*t)/self.p.width
        return a,da

    def flux(self,T,S):
        # Difference form protects local flux precision on fine grids.
        a,_=self.absorptivity(T)
        grad=self.off*np.diff(T)
        f=(S*self.q*a-self.p.A-self.p.B*T).copy()
        f[:-1]+=grad
        f[1:]-=grad
        return f

    def jac(self,T,S):
        return self.linear+np.diag(S*self.q*self.absorptivity(T)[1])

    def analytic(self,S,alpha):
        """Exact constant-albedo steady state, reported as cell averages."""
        p=self.p
        return (S*(1-alpha)/4-p.A)/p.B+(S*(1-alpha)*p.s2/(4*(p.B+6*p.D)))*self.p2

    def solve_mean(self,target,T,S,tol=4e-9):
        """Solve F_i(T,S)=0 and arithmetic mean(T)=target by damped Newton.

        Fixed mean temperature can trace segments unstable under forward time.
        """
        T=np.asarray(T,float).copy(); S=float(S)
        n=self.p.n; d=np.empty((n+1,n+1))
        d[-1,:-1]=1/n; d[-1,-1]=0
        for it in range(30):
            f=self.flux(T,S); err=max(np.max(np.abs(f)), abs(target-T.mean()))
            if err<tol: break
            d[:-1,:-1]=self.jac(T,S)
            d[:-1,-1]=self.q*self.absorptivity(T)[0]
            delta=np.linalg.solve(d,np.r_[-f,target-T.mean()])
            scale=1.
            for _ in range(16):
                nt=T+scale*delta[:-1]; ns=S+scale*delta[-1]
                e=max(np.max(np.abs(self.flux(nt,ns))),abs(target-nt.mean()))
                if e < err or e < tol:
                    T,S=nt,float(ns)
                    break
                scale*=0.5
            else: raise RuntimeError(f"Newton line search failed: mean={target}, residual={err}")
        else: raise RuntimeError(f"Newton solve failed at mean={target}")
        return T,S

    def slope(self,T,S):
        """Bordered implicit derivative dS/d(global mean T)."""
        n=self.p.n; mat=np.zeros((n+1,n+1))
        mat[:-1,:-1]=self.jac(T,S)
        mat[:-1,-1]=self.q*self.absorptivity(T)[0]
        mat[-1,:-1]=1/n
        force=np.zeros(n+1);force[-1]=1
        return float(np.linalg.solve(mat,force)[-1])

    def largest_rate(self,T,S):
        # Uniform C and symmetric finite-volume Jacobian: real eigenvalues.
        return float(np.linalg.eigvalsh(self.jac(T,S))[-1]/self.p.C)

    def arc_normal(self,a,b):
        """Metric RMS(delta T)^2+(delta S/15)^2, secant oriented a to b."""
        d=b-a
        norm=np.sqrt(np.mean(d[:-1]**2)+(d[-1]/15)**2)
        tangent=d/norm
        normal=tangent.copy()
        normal[:-1]/=self.p.n
        normal[-1]/=225
        return tangent,normal

    def solve_arc(self,pred,normal):
        state=pred.copy(); n=self.p.n; mat=np.empty((n+1,n+1))
        mat[-1]=normal
        def residual(s):
            return np.r_[self.flux(s[:-1],s[-1]),(s-pred)@normal]
        for it in range(20):
            res=residual(state);err=np.max(np.abs(res))
            if err<5e-9:return state
            T,S=state[:-1],state[-1]
            mat[:-1,:-1]=self.jac(T,S)
            mat[:-1,-1]=self.q*self.absorptivity(T)[0]
            delta=np.linalg.solve(mat,-res);step=1.
            for _ in range(14):
                new=state+step*delta
                if np.max(np.abs(residual(new)))<err:
                    state=new;break
                step/=2
            else:break
        raise RuntimeError("Arclength Newton correction failed")

    def arc_slope(self,s,normal):
        n=self.p.n; mat=np.empty((n+1,n+1))
        mat[:-1,:-1]=self.jac(s[:-1],s[-1])
        mat[:-1,-1]=self.q*self.absorptivity(s[:-1])[0]
        mat[-1]=normal
        force=np.zeros(n+1);force[-1]=1
        return np.linalg.solve(mat,force)[-1]

    def branch(self,step=.5):
        # Pseudo-arclength continues through turns in S and in mean temperature.
        m0=-52
        s0=4*(self.p.A+self.p.B*m0)/(1-self.p.alpha_i)
        T0,s0=self.solve_mean(m0,self.analytic(s0,self.p.alpha_i),s0)
        T1,s1=self.solve_mean(m0+.1,T0,s0)
        last,curr=np.r_[T0,s0],np.r_[T1,s1]
        data=[(m0,T0,s0),(m0+.1,T1,s1)]
        for _ in range(3000):
            tau,normal=self.arc_normal(last,curr)
            ds=step
            for _ in range(10):
                try:next_state=self.solve_arc(curr+ds*tau,normal);break
                except RuntimeError:ds/=2
            else:raise RuntimeError("Continuation step underflow")
            last,curr=curr,next_state
            m=float(curr[:-1].mean())
            data.append((m,curr[:-1],float(curr[-1])))
            if m>55:break
        else:raise RuntimeError("Did not reach warm branch")
        return data

    def folds(self,data,tol=0.00002):
        """Refine every sampled extremum with derivative sign bisection."""
        extrema=[]
        for j in range(1,len(data)-1):
            (lo,lt,ls),(mid,mt,ms),(hi,ht,hs)=data[j-1:j+2]
            if (ms-ls)*(hs-ms)>=0: continue
            low=np.r_[lt,ls];high=np.r_[ht,hs]
            _,normal=self.arc_normal(low,high)
            left=self.arc_slope(low,normal);right=self.arc_slope(high,normal)
            if np.sign(left)==np.sign(right):
                raise RuntimeError("Unbracketed derivative; reduce continuation step")
            for _ in range(60):
                _,normal=self.arc_normal(low,high)
                mid=self.solve_arc((low+high)/2,normal)
                m=float(mid[:-1].mean());T=mid[:-1];S=float(mid[-1])
                width=np.sqrt(np.mean((high[:-1]-low[:-1])**2)+((high[-1]-low[-1])/15)**2)
                if width<tol:break
                value=self.arc_slope(mid,normal)
                if np.sign(left)==np.sign(value):
                    low,left=mid,value
                else:high=mid
            extrema.append(dict(kind="max" if left>0 else "min",
                                m=m,S=S,T=T,arc_bracket=width))
        return extrema

    def evolve(self,T,solar,dt=.1,stepper=None):
        """Independent IMEX integration for prescribed forcing sequence.
        
        Output contains the initial T at index 0. Supplied S[i] is used over
        the interval ending at time (i+1)*dt. Diffusion and outgoing response
        are implicit; albedo is evaluated at the previous temperature.
        """
        dt=float(dt)
        if dt<=0:raise ValueError("dt must be positive")
        if stepper is None:
            stepper=np.linalg.inv(np.eye(self.p.n)-(dt/self.p.C)*self.linear)
        field=np.empty((len(solar)+1,self.p.n));field[0]=T
        for i,s in enumerate(solar):
            heating=s*self.q*self.absorptivity(field[i])[0]-self.p.A
            field[i+1]=stepper@(field[i]+dt/self.p.C*heating)
        return field
