"""Independent Legendre-Galerkin fold calculation for the symmetric smooth EBM.

Run from anywhere: python spectral_check.py (NumPy only). Writes in this folder.
No imports or initial states from the finite-volume experiment.
"""
from __future__ import annotations
from pathlib import Path
import csv, json
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

HERE = Path(__file__).resolve().parent
A, B, D = 210., 2., .6
WARM, ICE, TF, WIDTH = .30, .62, -10., 2.


class Model:
    def __init__(self, modes=30, quad=None):
        self.n = modes
        self.qn = 4*modes + 40 if quad is None else quad
        x, w = leggauss(self.qn)
        self.mu, self.w = (1+x)/2, w/2
        self.degree = 2*np.arange(modes)
        self.scale = np.sqrt(2*self.degree+1)
        self.p = self.basis(self.mu)
        self.pw = self.p.T*self.w
        self.e0 = np.eye(modes)[0]
        self.lam = B + D*self.degree*(self.degree+1)
        self.sun = (1 - .48*(3*self.mu**2-1)/2)/4

    def basis(self, x):
        return legvander(x, int(self.degree[-1]))[:,::2]*self.scale

    def absorb(self,t):
        z = np.tanh((t-TF)/WIDTH)
        s1 = .5*(ICE-WARM)*(1-z*z)/WIDTH
        return 1-.5*(ICE+WARM)+.5*(ICE-WARM)*z, s1, -2*z*s1/WIDTH

    def steady(self,a,s):
        t = self.p @ a
        u,du,ddu = self.absorb(t)
        b = self.pw @ (self.sun*u)
        residual = self.lam*a + A*self.e0 - s*b
        jac = np.diag(self.lam) - s*(self.pw * (self.sun*du)) @ self.p
        return residual, jac, b, du, ddu

    def uniform(self, s, alpha):
        return (s*(self.pw @ (self.sun*(1-alpha)))-A*self.e0)/self.lam

    def equilibrium(self, a, s, budget=50):
        a=a.copy()
        for _ in range(budget):
            f,h,*_=self.steady(a,s)
            fn=np.max(np.abs(f))
            if fn<3e-10:
                return a, np.linalg.eigvalsh(h)[0]
            step=np.linalg.solve(h, -f)
            for ip in range(15):
                trial=a+step*2.**-ip
                g=self.steady(trial,s)[0]
                if np.max(np.abs(g))<fn:
                    a=trial
                    break
            else:
                raise ValueError("Equilibrium Newton did not decrease residual.")
        raise ValueError("Equilibrium Newton limit reached.")

    def augmented(self, y):
        n=self.n; a,s,v=y[:n], y[n], y[n+1:]
        f,h,b,du,ddu=self.steady(a,s)
        tv = self.p @ v
        da= -s*(self.pw * (self.sun*ddu*tv)) @ self.p
        ds= -(self.pw @ (self.sun*du*tv))
        residual=np.r_[f,h@v, .5*(v@v-1)]
        jac=np.zeros((2*n+1,2*n+1))
        jac[:n,:n]=h; jac[:n,n]=-b
        jac[n:2*n,:n]=da; jac[n:2*n,n]=ds; jac[n:2*n,n+1:]=h
        jac[-1,n+1:]=v
        return residual,jac

    def solve_fold(self, a, s):
        h=self.steady(a,s)[1]
        v=np.linalg.eigh(h)[1][:,0]
        y=np.r_[a,s,v]
        for count in range(45):
            f,m=self.augmented(y)
            err=np.max(np.abs(f))
            if err<3e-10: return y,count
            delta=np.linalg.solve(m,-f)
            for i in range(18):
                z=y+delta*2.**(-i)
                if np.max(np.abs(self.augmented(z)[0])) < err:
                    y=z
                    break
            else: break
        raise ValueError(f"Augmented fold Newton did not converge near {s}.")


def seed_fold(m,kind):
    # These near-fold starting guesses were obtained by scanning forcing
    # and multiple initial means in this spectral solver. They determine the
    # basin of Newton's method, not the forcing at the converged fold.
    if kind in ("large_ice_cap_freeze","small_cap_growth_limit"):
        s,t = (1300.,-4.) if kind=="large_ice_cap_freeze" else (1331.,9.)
        a=m.uniform(s,.32)
        a[0]=t
        a,_=m.equilibrium(a,s)
        return m.solve_fold(a,s)[0]
    # Obtain a near-fold *stable* equilibrium via fixed-S Newton continuation.
    # Start on known separate attractors and approach in modest 3 W/m2 steps.
    # The warm start begins with an existing polar cap rather than forcing first
    # crossing of a possible small-ice-cap fold on the hotter branch.
    start, stop, step, alpha = (1360., 1120., -3., WARM) if kind=="warm_small_cap_onset" else (1420.,2020.,3.,ICE)
    a=m.uniform(start,alpha)
    a,ev=m.equilibrium(a,start)
    good=(a,start)
    for s in np.arange(start+step,stop,step):
        try:
            aa,e=m.equilibrium(a,s)
            # Keep warm/cold labels through finite jumps, not just a root.
            if e<0 or abs(aa[0]-a[0])>6: break
        except (ValueError,np.linalg.LinAlgError):
            break
        a=aa
        good=(a,s)
    return m.solve_fold(*good)[0]


def fold_stats(m,kind,y):
    n=m.n; a,s,v=y[:n],y[n],y[n+1:]
    if v[0]<0: v=-v
    f,h,b,du,ddu=m.steady(a,s)
    e=np.linalg.eigvalsh(h)
    tv=m.p @ v
    # For the residual F(a,S)=0 projected onto its unit nullvector,
    # S=S* + 0.5 * curvature * epsilon**2 locally if F_S projected is nonzero.
    fs=-v@b
    faa= -s*np.sum(m.w*m.sun*ddu*tv**3)
    curvature=-faa/fs
    verify_x=np.linspace(0.,1.,2001)
    verify_p=m.basis(verify_x)
    verify_flux=(verify_p@(m.lam*a) + A
                 -s*(1-.48*(3*verify_x**2-1)/2)/4*m.absorb(verify_p@a)[0])
    return dict(branch=kind,modes=n,max_degree=int(m.degree[-1]),quad_points=m.qn,
                solar_W_m2=float(s),mean_C=float(a[0]),equator_C=float((m.basis([0])@a)[0]),
                pole_C=float((m.basis([1])@a)[0]),zero_eigenvalue=float(e[0]),
                next_eigenvalue=float(e[1]),max_residual_W_m2=float(np.max(np.abs(f))),
                global_residual_W_m2=float(f[0]),transversality=float(fs),quadratic_term=float(faa),
                branch_curvature=float(curvature),
                max_null_residual=float(np.max(np.abs(h@v))),
                unprojected_max_residual_W_m2=float(np.max(np.abs(verify_flux))))


def checks():
    m=Model(16); s=1361.; alpha=.45
    a=m.uniform(s,alpha)
    reference=np.zeros(m.n)
    reference[0]=(s*(1-alpha)/4-A)/B
    reference[1]=(.25*s*(1-alpha)*(-.48))/(B+6*D)/np.sqrt(5)
    orth=np.max(np.abs(m.pw@m.p-np.eye(m.n)))
    assert np.max(np.abs(a-reference))<2e-10 and orth<2e-10
    # Finite difference checks of second derivatives in the augmented system.
    rng=np.random.default_rng(290); x=np.r_[m.uniform(1390.,.48),1390.,rng.normal(size=m.n)]
    v=rng.normal(size=len(x)); v/=np.linalg.norm(v)
    h=1e-5
    f,j=m.augmented(x)
    d=(m.augmented(x+h*v)[0]-m.augmented(x-h*v)[0])/(2*h)
    deriv_err=float(np.max(np.abs(d-j@v)))
    assert deriv_err<1e-6
    s_ice=4*(A+B*TF)/((1-ICE)*(1+B*.24/(B+6*D)))
    t_eq=(m.basis([0])@m.uniform(s_ice,ICE))[0]
    assert abs(t_eq-TF)<1e-10
    return dict(constant_albedo_max_K=float(np.max(np.abs(a-reference))),
                orthonormality_max=float(orth),augmented_directional_derivative_max=deriv_err,
                constant_ice_albedo_equator_crossing_W_m2=s_ice)


def main():
    info=checks()
    records=[]
    for n in (12,20,32,48,80):
        m=Model(n)
        for kind in ("large_ice_cap_freeze","deglaciate","warm_small_cap_onset","small_cap_growth_limit"):
            y=seed_fold(m,kind)
            row=fold_stats(m,kind,y); records.append(row)
            assert row["max_residual_W_m2"]<1e-8 and row["max_null_residual"]<1e-8
            assert abs(row["zero_eigenvalue"])<1e-7 and row["next_eigenvalue"]>0.1
            assert abs(row["transversality"])>.005 and abs(row["quadratic_term"])>.05
            print(n,kind,round(row["solar_W_m2"],6),round(row["mean_C"],5),round(row["branch_curvature"],6))
    with (HERE/"fold_validation.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (HERE/"unit_checks.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    m=Model(40)
    roots=[]; profiles={}
    # Scan multiple initial means with three starting shapes; do not infer
    # completeness of the root set.
    s=1330.
    for alpha in (.30,.44,.62):
        for mean in range(-45,26):
            a=m.uniform(s,alpha); a[0]=float(mean)
            try: a,e=m.equilibrium(a,s)
            except (ValueError,np.linalg.LinAlgError): continue
            if any(abs(a[0]-c["mean_C"])<.001 for c in roots): continue
            roots.append(dict(solar_W_m2=s,mean_C=float(a[0]),min_eigenvalue=float(e),
                      stable_symmetric=bool(e>0),max_residual_W_m2=float(np.max(np.abs(m.steady(a,s)[0])))))
            profiles[float(a[0])]=a.copy()
    roots.sort(key=lambda r:r["mean_C"])
    assert len(roots)==5 and sum(r["stable_symmetric"] for r in roots)==3
    with (HERE/"five_equilibria.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(roots[0]));writer.writeheader();writer.writerows(roots)
    lat=np.arange(91)
    p=m.basis(np.sin(np.deg2rad(lat)))
    with (HERE/"latitude_profiles.csv").open("w",encoding="utf-8",newline="") as f:
        wt=csv.writer(f);wt.writerow(["state_id","stable_symmetric","latitude_deg","T_C"])
        for i,r in enumerate(roots):
            for la,tt in zip(lat,p@profiles[r["mean_C"]]):
                wt.writerow([i+1,r["stable_symmetric"],int(la),float(tt)])


if __name__=="__main__":
    main()
