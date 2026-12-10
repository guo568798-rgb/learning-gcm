"""Re-run the unmodified upstream forecast initializer and archive 6-hour state samples.

Usage: python extract.py --repo ../learning-gcm --data /path/to/canonical --mode direct
See README.md for the pinned upstream, source stores and input checksums.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

BASE = Path(__file__).resolve().parent
PIN = "0aaaaf819a9c436fee6375aa2f7ea05de9fac78c"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mode", choices=["direct", "nudged"], required=True)
    parser.add_argument("--out", type=Path, default=BASE / "data")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    script = args.repo.resolve() / "tools" / "forecast_era5.py"
    spec = importlib.util.spec_from_file_location("upstream_forecast", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    source = args.data / "typhoon2020.npz"
    past = args.data / "typhoon2020-spinup.npz"
    initial = np.load(source)
    hist = np.load(past) if args.mode == "nudged" else None
    initial_hash = sha(source)
    fields = {}
    class EndOfExperiment(Exception):
        pass
    def collect(lead, model, state, f):
        assert lead == 0
        grid, core = model.grid, model.core
        remap = mod.AreaRemap(initial["latitude"], initial["longitude"], grid)
        lat, lon = np.rad2deg(grid.latitude), np.rad2deg(grid.longitude)
        la, lo = np.where((lat>=3)&(lat<=65))[0], np.where((lon>=89)&(lon<=172))[0]
        def sub(a):
            return a[..., la[:,None], lo[None,:]].astype(np.float64)
        fields.update(latitude=lat[la], longitude=lon[lo], lead=np.arange(0,49,6),
                      analysis_lead=np.array([0,24,48]), land_fraction=sub(model.land_fraction),
                      phi_model=sub(grid.synthesize(grid.analyze(core.surface_geopotential))),
                      phi_analysis=sub(remap(initial["geopotential_at_surface"])))
        fields["ps_analysis"] = sub(remap(initial["surface_pressure"][:3]))
        layers = [850,700,500,300]
        fields["layer_hpa"] = np.array(layers)
        ip = list(initial["pressure_hpa"]).index(850)
        for dest, src in (("u","u_component_of_wind"),("v","v_component_of_wind")):
            fields[dest+"_analysis"] = sub(remap(np.where(initial["surface_pressure"][:3]>=85000,
                                             initial[src][:3,ip],np.nan)))
            fields[dest+"_layer_analysis"] = np.stack([sub(remap(np.where(initial["surface_pressure"][:3]>=p*100,
                  initial[src][:3,list(initial["pressure_hpa"]).index(p)],np.nan))) for p in layers],axis=1)
        key_fields = {"ps_model": [],"u_model": [],"v_model": [],"u_layer_model":[],"v_layer_model":[]}
        for h in range(0,49,6):
            if h:
                for _ in range(int(6*3600/model.dt)):
                    state, _ = model.advance(state)
                f = core.fields(state.atmosphere)
            ps = f["surface_pressure"]
            key_fields["ps_model"].append(sub(ps))
            for name in ("u","v"):
                key_fields[name+"_model"].append(sub(mod.sigma_to_pressure(f[name], core.sigma, ps, 85000)))
                key_fields[name+"_layer_model"].append(np.stack([sub(mod.sigma_to_pressure(f[name],
                                             core.sigma,ps,p*100)) for p in layers]))
        fields.update({k:np.array(v) for k,v in key_fields.items()})
        raise EndOfExperiment()
    try:
        mod.forecast(initial,21,8,1200,414.,history=hist,on_daily=collect)
    except EndOfExperiment:
        pass
    finally:
        initial.close()
        if hist is not None:
            hist.close()
    output = args.out / (args.mode+".npz")
    np.savez_compressed(output, **fields)
    meta = dict(upstream=PIN,upstream_script_sha256=sha(script),case_input_sha256=initial_hash,
                spinup_sha256=sha(past) if args.mode=="nudged" else None,output_sha256=sha(output),
                weatherbench2=mod.WB_STORE,sea_surface_temperature=mod.SST_STORE,
                truncation=21,levels=8,dt_seconds=1200,co2_ppm=414.,mode=args.mode,
                start_utc="2020-09-01T00",numpy=np.__version__,python=sys.version.split()[0])
    (args.out/(args.mode+".json")).write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(output,meta["output_sha256"])
if __name__=="__main__":
    main()
