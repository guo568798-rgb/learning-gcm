"""Repair these three functions. No external package is necessary."""
from math import log
from io_cards import load_case
RD=287.05
EPS=287.05/461.52

def excess(env_C,env_gkg,parcel_C,parcel_gkg):
    # Bug: the two parcels can have different humidity even at equal temperature.
    return parcel_C-env_C

def prepare(rows,requested_top,missing):
    # Bug: this fills a missing observation even in strict mode, skips an
    # off-level endpoint, and doesn't validate the requested bounds.
    return [(r["p_hpa"],excess(r["env_C"],r["env_gkg"] or 0.,r["parcel_C"],r["parcel_gkg"]))
            for r in rows if r["p_hpa"]>=requested_top]

def score(profile,lcl_hpa):
    # Bug: signed rectangular integration can cancel buoyant and inhibiting layers.
    work=sum(RD*d*log(p/q) for (p,d),(q,e) in zip(profile,profile[1:]))
    return dict(top_hpa=profile[-1][0],lfc_hpa=None,el_hpa=profile[-1][0],
                cape=max(work,0.),cin=0.,status="closed")

if __name__=="__main__":
    raw,lcl=load_case("Nanjing")
    print(score(prepare(raw,100.,"stop"),lcl))
