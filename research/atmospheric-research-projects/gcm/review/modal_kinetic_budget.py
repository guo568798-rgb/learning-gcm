"""Independently close the linear perturbation kinetic-energy budget.

Run from any directory with --model-root pointing to the pinned original model,
and --mode pointing to a .npz produced by the companion jet experiment.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from hydrostatic_rest import audit_source


def analyze(core, base, seed, eigenvalue, peak, selected_m):
    day = 86400.
    weights = core.grid.weights
    ds = core.ds

    def area(a):
        return .5*np.einsum("...y,y->...", np.mean(a, axis=-1), weights)

    def winds_from_forces(east, north, gradient_potential=None):
        # Exactly the core's weak divergence/curl and wind inversion. Gradient
        # forces have zero spectral curl. Force from a potential is -grad().
        out = np.zeros_like(base)
        out[core.z] = core._divergence(north, -east)
        out[core.d] = core._divergence(east, north)
        if gradient_potential is not None:
            out[core.d] += core._k2*gradient_potential
        return core._wind(out)

    phi = core.grid.latitude[:, None]
    u, v = core._wind(seed)
    U, V = core._wind(base)
    T = core._synthesize(base[core.t])
    p = core._synthesize(base[-1])
    psprime = core._synthesize(seed[-1])
    if np.max(np.abs(V)) > 1e-9 or np.max(np.abs(p-1)) > 1e-10:
        raise ValueError("Budget assumes a zonal base wind and uniform base surface pressure")
    if np.max(np.abs(seed[core.w])) != 0:
        raise ValueError("Expected a dry mode")
    Uprime_norm2 = np.sum(ds*area(u*u+v*v))
    absolute = core._f + core._synthesize(base[core.z])
    zp = core._synthesize(seed[core.z])
    # Vector-invariant horizontal momentum, linearized on U(phi,sigma).
    h = winds_from_forces(absolute*v, -absolute*u-zp*U, core._analyze(U*u))

    # Sigma mass transport P*dsigma/dt is zero in the zonal base state.
    # Its perturbation includes advection of P' by the mean U.
    mass_div = core._divergence(u+psprime*U, v)
    dp = core._synthesize(-np.einsum("k,kml->ml", ds, mass_div))
    flux = np.zeros((core.levels+1, *core.grid_shape))
    flux[1:-1] = -np.cumsum(ds[:,None,None]*(core._synthesize(mass_div)+dp), axis=0)[:-1]
    vert_u = -(core._vertical_flux(flux, U)-U*np.diff(flux,axis=0))/ds[:,None,None]
    z0 = np.zeros_like(vert_u)
    vertical = winds_from_forces(vert_u, z0)

    px, py = core._gradient(seed[-1])
    surf = winds_from_forces(-core.rd*T*px, -core.rd*T*py)
    phi_prime = core.rd*np.einsum("kj,jml->kml", core._hydro, seed[core.t])
    thermal = winds_from_forces(z0, z0, phi_prime)
    names = ["horizontal_advection_and_coriolis", "vertical_advection_of_mean_wind",
             "surface_pressure_gradient", "hydrostatic_geopotential_gradient"]
    groups = dict(zip(names, [h, vertical, surf, thermal]))
    layers = {name: ds*area(u*du+v*dv)/Uprime_norm2*day for name,(du,dv) in groups.items()}
    growth = {name: float(values.sum()) for name, values in layers.items()}

    # Independent spherical Reynolds stress calculation in physical space.
    # dU/dphi + U*tan(phi) = A_k * cos(phi)^2 * dF/dmu, for U=A_k*cos(phi)*F.
    mu = core.grid.mu[:,None]
    factor_b = 1/(.4*.6**1.5)
    A = peak*(1-core.sigma[:,None,None])
    shear = A * np.cos(phi)**2 * factor_b * (2*mu-4*mu**3) / core.grid.radius
    horizontal_stress = float(np.sum(ds*area(-u*v*shear))/Uprime_norm2*day)
    total = sum(growth.values())
    predicted = float(eigenvalue.real*day)
    # Independent vector-field agreement with the full finite-difference derivative.
    eps = .001
    direct = core._wind((core.tendency(base+eps*seed)-core.tendency(base-eps*seed))/(2*eps))
    total_wind = [sum(x[component] for x in groups.values()) for component in (0,1)]
    norm = lambda x,y: float(np.sqrt(np.sum(ds*area(x*x+y*y))))
    relative_vector_residual = norm(total_wind[0]-direct[0], total_wind[1]-direct[1])/norm(*direct)
    result = dict(truncation=core.grid.truncation, levels=core.levels, zonal_wavenumber=selected_m,
                  shear_peak_setting_m_s=peak, dbasis="dry constant-reference-layer-mass perturbation kinetic energy",
                  units="per day; contributions to (1/2E) dE/dt", contributions=growth,
                  pressure_work_total_per_day=growth[names[2]]+growth[names[3]],
                  horizontal_reynolds_stress_check_per_day=horizontal_stress,
                  sum_per_day=total, eigenvalue_growth_per_day=predicted,
                  growth_closure_abs_per_day=abs(total-predicted),
                  vector_tendency_relative_residual=relative_vector_residual,
                  horizontal_stress_abs_error_per_day=abs(horizontal_stress-growth[names[0]]))
    if abs(total-predicted)>1e-5 or relative_vector_residual>1e-6:
        raise ArithmeticError(str(result))
    if abs(horizontal_stress-growth[names[0]])>1e-7:
        raise ArithmeticError(str(result))
    rows = [dict(sigma=float(core.sigma[i]), **{k:float(v[i]) for k,v in layers.items()})
            for i in range(core.levels)]
    return result, rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--mode", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--truncation",type=int,default=16)
    p.add_argument("--m",type=int,default=5)
    p.add_argument("--levels",type=int,default=5)
    p.add_argument("--peak",type=float,default=55.)
    args=p.parse_args()
    root=args.model_root.resolve()
    audit_source(root)
    sys.path.insert(0,str(root))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from learning_gcm.primitive import PrimitiveCore
    from jet import background
    core=PrimitiveCore(truncation=args.truncation,levels=args.levels,dissipation_days=np.inf)
    base,_=background(core,args.peak)
    with np.load(args.mode,allow_pickle=False) as run:
        seed=run["seed"]
        ev=run["eigenvalues_per_second"][0]
    if seed.shape!=base.shape:
        raise ValueError("Mode/core grid mismatch")
    other=seed.copy()
    other[:,args.m,:]=0
    if np.max(abs(other))!=0:
        raise ValueError("Unexpected zonal wavenumber")
    info,rows=analyze(core,base,seed,ev,args.peak,args.m)
    args.output.mkdir(exist_ok=True,parents=True)
    (args.output/"kinetic_budget.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    with (args.output/"kinetic_budget_by_layer.csv").open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
