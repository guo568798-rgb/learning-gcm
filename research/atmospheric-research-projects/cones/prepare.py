"""Build the provided compact input from the earlier typhoon project and verify point errors."""
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent
FIELDS = ("season storm_id name storm_end_utc issue_utc lead_h lat12 lon12 lat6 lon6 lat0 lon0 forecast_lat forecast_lon verify_lat verify_lon error_km").split()


def distance(lat1, lon1, lat2, lon2):
    p,q = math.radians(lat1),math.radians(lat2)
    a = math.sin((q-p)/2)**2 + math.cos(p)*math.cos(q)*math.sin(math.radians(lon2-lon1)/2)**2
    return 12742.0176*math.asin(math.sqrt(min(a,1)))


def prepare(previous):
    data = previous / "data/bst_all.txt"
    forecasts = previous / "results/forecasts.csv.gz"
    lines = data.read_text(encoding="ascii").splitlines()
    storms = {}
    i=0
    while i<len(lines):
        h=lines[i].split(); i+=1
        if not h: continue
        assert h[0]=="66666"
        points={}
        for l in lines[i:i+int(h[2])]:
            f=l.split()
            yr=int(f[0][:2])
            t=datetime.strptime(str((1900 if yr>=51 else 2000)+yr)+f[0][2:], "%Y%m%d%H")
            points[t]=(int(f[3])/10,int(f[4])/10)
        i+=int(h[2])
        y=min(points).year
        if 2000<=y<=2022: storms[(y,h[1])] = (points,max(points))
    dest=BASE / "data"; dest.mkdir(exist_ok=True)
    case_count=0; max_diff=0
    out=io.StringIO(newline="")
    w=csv.writer(out,lineterminator="\n");w.writerow(FIELDS)
    with gzip.open(forecasts,"rt",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            y,sid=int(r["season"]),r["storm_id"]
            t=datetime.strptime(r["issue_utc"],"%Y-%m-%d %H")
            pts,end=storms[y,sid]
            l=int(r["lead_h"])
            past=[pts[t-timedelta(hours=h)] for h in (12,6,0)]
            p=tuple(float(r["combined_"+k]) for k in ("lat","lon"))
            v=pts[t+timedelta(hours=l)]
            for k,x in enumerate(("lat","lon")):
                assert abs(past[-1][k]-float(r["issue_"+x])) < 1e-8
                assert abs(v[k]-float(r["valid_"+x])) < 1e-8
            error=float(r["combined_km"])
            max_diff=max(max_diff,abs(distance(*p,*v)-error))
            w.writerow([y,sid,r["name"],end.strftime("%Y-%m-%d %H"),r["issue_utc"],l,*sum((list(a) for a in past),[]),*p,*v,r["combined_km"]])
            case_count+=1
    assert max_diff<0.002
    path=dest/"hindcasts.csv.gz"
    path.write_bytes(gzip.compress(out.getvalue().encode("utf-8"),mtime=0))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (data,forecasts,path)}
    info={"row_count":case_count,"max_distance_recalculation_difference_km":max_diff,"sha256":hashes}
    (dest/"input_provenance.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    return info


if __name__=="__main__":
    prior=Path(sys.argv[1]) if len(sys.argv)>1 else BASE.parents[1]/"atmos-suite"/"typhoon"
    print(prepare(prior))
