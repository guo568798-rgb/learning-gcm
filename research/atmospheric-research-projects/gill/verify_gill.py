"""Audit the shipped outputs without calling the spectral solver."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent
def main():
    d=ROOT/"outputs"
    sm=json.loads((d/"summary.json").read_text(encoding="utf-8"))
    with np.load(d/"steady_fields.npz") as z:
        x,y,U,Q=z["x"],z["y"],z["full"],z["source"]
        dx=x[1]-x[0];dy=y[1]-y[0];w=np.ones(len(y))*dy;w[[0,-1]]/=2
        integrate=lambda a:float(np.einsum("y,yx->",w,a)*dx)
        work=integrate(Q*U[2]);damp=.14*integrate((U**2).sum(0))
        # The shipped audit fields end at ±5 L whereas the spectral energy covers all latitudes.
        assert abs(work-sm["base"]["forcing_work"])<2e-8 and abs(work-damp)<2e-8 and abs(integrate(Q)+1)<2e-6
        vals=[integrate((z[k]**2).sum(0))/integrate((U**2).sum(0)) for k in ("kelvin","rossby_n1")]
        assert all(abs(a-b)<2e-7 for a,b in zip(vals,[sm["base"]["kelvin_energy_fraction"],sm["base"]["rossby1_energy_fraction"]]))
    rows=list(csv.DictReader((d/"switch_off.csv").open(encoding="utf-8")))
    assert len(rows)==122 and max(abs(float(a["energy_ratio"])-np.exp(-.28*float(a["t"]))) for a in rows)<1e-12
    g=list(csv.DictReader((d/"grid_validation.csv").open(encoding="utf-8")))
    assert all(float(g[1][key])<float(g[0][key]) for key in ("relative_u","relative_v","relative_h"))
    b=list(csv.DictReader((d/"beta_control.csv").open(encoding="utf-8")))
    assert max(float(b[1]["full_self_reflection_relative"]),float(b[2]["relative_to_x_reflected_positive_beta"]))<1e-12
    print(f"Field-space check: integrated heating {integrate(Q):.8f}; work {work:.8f}; dissipation {damp:.8f}; modal fractions {vals[0]:.6f}, {vals[1]:.6f}.")
    print("Verified 122 decay samples, grid refinement, and two beta controls.")
if __name__=="__main__":main()
