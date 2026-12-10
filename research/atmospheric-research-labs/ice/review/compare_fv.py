"""Compare independent spectral folds to the saved main finite-volume runs."""
from pathlib import Path
import csv

HERE=Path(__file__).resolve().parent
def read(path):
    with path.open(encoding="utf-8") as f: return list(csv.DictReader(f))
def main():
    rr=read(HERE/"fold_validation.csv")
    n=max(int(r['modes']) for r in rr)
    ref={r["branch"]:float(r["solar_W_m2"]) for r in rr if int(r["modes"])==n}
    names={"large_ice_cap_freeze":"freeze_wm2","deglaciate":"melt_wm2",
           "warm_small_cap_onset":"small_cap_cooling_wm2","small_cap_growth_limit":"small_cap_warming_wm2"}
    rows=[]
    for r in read(HERE.parent/"results/grid.csv"):
        for k,col in names.items():
            val=float(r[col]); rows.append(dict(cells=int(r['cells_per_hemisphere']),kind=k,
                                        fv_W_m2=val,spectral_W_m2=ref[k],fv_minus_spectral_W_m2=val-ref[k]))
    assert len(rows)>=8
    for k in names:
        sub=sorted([r for r in rows if r["kind"]==k],key=lambda r:r["cells"])
        assert abs(sub[-1]['fv_minus_spectral_W_m2']) < abs(sub[0]['fv_minus_spectral_W_m2'])
        assert abs(sub[-1]['fv_minus_spectral_W_m2'])<.03
    with (HERE/"fv_comparison.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("Cross-checked four folds at",len(rows)//4,"finite-volume resolutions.")
if __name__=="__main__": main()
