"""Re-evaluate the kinetic energy budget across all positive-growth saved modes."""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

from hydrostatic_rest import audit_source
from modal_kinetic_budget import analyze


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--modes",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.model_root.resolve()
    audit_source(root)
    sys.path.insert(0,str(root))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from learning_gcm.primitive import PrimitiveCore
    from jet import background
    rows=[]
    cache={}
    for path in sorted(a.modes.glob("*.npz")):
        match=re.fullmatch(r"T(\d+)_L(\d+)_m(\d+)_U([\d.]+)",path.stem)
        if not match:
            continue
        T,L,m=[int(v) for v in match.groups()[:3]]
        U=float(match.group(4))
        with np.load(path,allow_pickle=False) as run:
            eig=run["eigenvalues_per_second"][0]
            if eig.real*86400<=.01:
                continue
            seed=run["seed"]
        key=(T,L,U)
        if key not in cache:
            core=PrimitiveCore(truncation=T,levels=L,dissipation_days=np.inf)
            cache[key]=(core,background(core,U)[0])
        core,base=cache[key]
        info,_=analyze(core,base,seed,eig,U,m)
        rows.append(dict(T=T,L=L,m=m,U_m_s=U,
                         growth_per_day=info["eigenvalue_growth_per_day"],
                         horizontal_per_day=info["contributions"]["horizontal_advection_and_coriolis"],
                         vertical_per_day=info["contributions"]["vertical_advection_of_mean_wind"],
                         pressure_per_day=info["pressure_work_total_per_day"],
                         closure_error_per_day=info["growth_closure_abs_per_day"],
                         vector_tendency_relative_residual=info["vector_tendency_relative_residual"],
                         horizontal_stress_error_per_day=info["horizontal_stress_abs_error_per_day"]))
    if not rows:
        raise ValueError("No unstable modes. Run the main spectrum experiments first.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    rows.sort(key=lambda r:(r["T"],r["L"],r["U_m_s"],r["m"]))
    with a.output.open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows),"growing leading modes checked")


if __name__=="__main__":
    main()
