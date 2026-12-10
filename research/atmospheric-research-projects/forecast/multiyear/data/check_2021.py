"""Audit Appendix 3 against both per-storm aggregates and independent Table 4.1."""
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
LEADS=(0,24,48,72,96,120)


def load(s):
    with (HERE/("jma_2021_"+s+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def run():
    w=load("issues_wide");l=load("track_errors")
    assert len(w)==543 and len({r["storm_id"] for r in w})==22
    assert len({(r["storm_id"],r["issue_utc"]) for r in w})==len(w)
    cells={};groups=defaultdict(list)
    prev={}
    for r in w:
        sid=r["storm_id"];ts=datetime.fromisoformat(r["issue_utc"])
        assert ts.year==2021 and ts.hour in (0,6,12,18)
        assert sid not in prev or prev[sid]<ts
        prev[sid]=ts
        for h in LEADS:
            v=r["km_"+str(h)]
            if v!="":
                assert v.isdigit();v=int(v)
                cells[sid,r["issue_utc"],h]=(v,r["initial_best_grade"],r["initial_oper_grade"],r["pdf_page"])
                g="TD" if r["initial_best_grade"]=="TD" else "TS_STS_TY"
                groups[sid,g,h].append(v);groups["ALL",g,h].append(v)
    assert len(cells)==len(l)==1969
    assert {(r["storm_id"],r["issue_utc"],int(r["lead_h"])):(int(r["jma_error_km"]),r["initial_best_grade"],r["initial_oper_grade"],r["pdf_page"]) for r in l}==cells
    stats={"storm_count":len(prev),"issues":len(w),"analysis":sum(k[-1]==0 for k in cells),"forecasts":sum(k[-1]>0 for k in cells)}
    for fname in ("appendix3_totals","table4_1"):
        rows=load(fname);n=0;diffs=[]
        for r in rows:
            group=r.get("initial_group","TS_STS_TY")
            a=groups[r["storm_id"],group,int(r["lead_h"])]
            assert r["published_n"]!="" and len(a)==int(r["published_n"]),(r,len(a))
            n+=1
            if r["published_mean_km"]:
                d=abs(int(r["published_mean_km"])-mean(a))
                assert d<=1.000001,(r,d)
                diffs.append(d)
            else: assert not a,r
        stats[fname]={"checked_counts":n,"checked_means":len(diffs),"max_mean_discrepancy_km":round(max(diffs),3)}
    return stats


if __name__=="__main__":
    s=json.dumps(run(),indent=2)+"\n"
    print(s)
    (HERE/"jma_2021_validation.json").write_text(s,encoding="utf-8")
