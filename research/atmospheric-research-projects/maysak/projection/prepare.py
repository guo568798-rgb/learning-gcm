"""Optional upstream extraction; only derived coarse inputs needed by audit.py are distributed."""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--case",type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.repo.resolve()))
    from learning_gcm.dynamics import SpectralGrid
    from learning_gcm.experiment_data import AreaRemap
    g=SpectralGrid(21)
    with np.load(a.case) as d:
        remap=AreaRemap(d["latitude"],d["longitude"],g)
        ps=remap(d["surface_pressure"][:3]);phi=remap(d["geopotential_at_surface"])
        p0=np.stack([g.synthesize(g.analyze(a)) for a in ps])
        f0=g.synthesize(g.analyze(phi))
        package=dict(latitude=np.rad2deg(g.latitude),longitude=np.rad2deg(g.longitude),ps=ps,phi=phi,
            ps_upstream_t21=p0,phi_upstream_t21=f0,lead_hours=d["lead_hours"][:3],native_lat=d["latitude"],
            native_lon=d["longitude"],ps_native=d["surface_pressure"][:3],phi_native=d["geopotential_at_surface"])
    file=HERE/"coarse_fields.npz";np.savez_compressed(file,**package)
    (HERE/"provenance.json").write_text(json.dumps(dict(input_sha256=hashlib.sha256(a.case.read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),upstream="0aaaaf819a9c436fee6375aa2f7ea05de9fac78c",
        units=dict(ps="Pa",phi="m2 s-2",latitude="degN",longitude="degE")),indent=2)+"\n")
if __name__=="__main__":main()
