import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--sources",nargs=3,required=True,type=Path)
    a=p.parse_args();sys.path.insert(0,str(a.repo.resolve()))
    from learning_gcm.dynamics import SpectralGrid
    from learning_gcm.experiment_data import AreaRemap
    g=SpectralGrid(21);s={};m=[]
    for source in a.sources:
        with np.load(source) as d:
            case=str(d["case"]);remap=AreaRemap(d["latitude"],d["longitude"],g)
            s[case]=remap(d["surface_pressure"]);s["phi"]=remap(d["geopotential_at_surface"]);s["land"]=remap(d["land_sea_mask"])
            s[case+"_start"]=d["start_utc"];s[case+"_lead"]=d["lead_hours"]
            m.append(dict(case=case,start_utc=str(d["start_utc"]),input_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    np.savez_compressed(HERE/"fields.npz",**s,lat=np.rad2deg(g.latitude),lon=np.rad2deg(g.longitude))
    (HERE/"inputs.json").write_text(json.dumps(m,indent=2)+"\n")
if __name__=="__main__":main()
