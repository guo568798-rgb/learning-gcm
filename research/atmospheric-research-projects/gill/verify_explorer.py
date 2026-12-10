"""Audit the data carried inside the self-contained HTML, including every control choice."""
import base64,json,re
from pathlib import Path
import numpy as np
from model import Params,steady,coordinates,field
ROOT=Path(__file__).resolve().parent
def main():
    html=(ROOT/"outputs"/"gill_explorer.html").read_text(encoding="utf-8")
    m=re.search(r'<script id="data" type="application/json">(.*?)</script>',html,re.S)
    d=json.loads(m.group(1));nx,ny=len(d["x"]),len(d["y"])
    assert len(d["rows"])==27 and len({(r["ri"],r["si"],r["yi"]) for r in d["rows"]})==27
    count=0
    for r in d["rows"]:
        assert abs(r["K"]+r["R"]+r["rem"]-1)<1e-12
        for mode in r["modes"]:
            b=base64.b64decode(mode["bytes"],validate=True)
            a=np.frombuffer(b,dtype="i1").reshape(3,ny,nx)
            assert abs(a.astype(int)).max()<=126
            count+=1
    r=next(q for q in d["rows"] if q["ri"]==q["si"]==q["yi"]==1)
    obj=r["modes"][0];p=Params();s=steady(p)[0]
    x=coordinates(p);idx=[np.argmin(abs(x-xi)) for xi in d["x"]]
    actual=field(s,np.array(d["y"]))[:,:,idx]
    units=np.array(obj["scale"])[:,None,None]/126
    view=np.frombuffer(base64.b64decode(obj["bytes"]),dtype="i1").reshape(3,ny,nx)*units
    assert np.all(np.abs(view-actual)<=units*.500001+1e-14)
    print(f"Verified all 27 controls and {count} vector/height maps, including the displayed baseline against the original arrays.")
if __name__=="__main__":main()
