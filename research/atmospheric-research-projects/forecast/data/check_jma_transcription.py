"""Validate raw numeric transcription against JMA Appendix 3 and Table 4.1."""
import csv
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from rebuild_jma_errors import HERE, LEADS


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run():
    wide = read_csv("jma_2020_issues_wide.csv")
    long = read_csv("jma_2020_track_errors.csv")
    summaries = read_csv("jma_appendix3_check_totals.csv")
    t41 = read_csv("jma_table4_1.csv")
    maysak = read_csv("maysak_independent_read.csv")
    cells = {(r["storm_id"], r["issue_utc"], int(r["lead_h"])): int(r["jma_error_km"]) for r in long}
    assert len(cells) == len(long) == 1316
    samples = defaultdict(list)
    annual = defaultdict(list)
    for r in wide:
        for lead in LEADS:
            key = (r["storm_id"], r["issue_utc"], lead)
            s = r[f"km_{lead}"]
            assert (int(s) if s else None) == cells.get(key)
            if s:
                group = "TD" if r["initial_best_grade"] == "TD" else "TS_STS_TY"
                samples[(r["storm_id"], group, lead)].append(int(s))
                if group == "TS_STS_TY":
                    annual[lead].append(int(s))
    assert len(maysak) == sum(r["storm_id"] == "2009" for r in wide) == 26
    my = {r["issue_utc"]:r for r in wide if r["storm_id"] == "2009"}
    for r in maysak:
        issue = dt.datetime.strptime(r["issue_utc"], "%Y-%m-%dT%H:%MZ").strftime("%Y-%m-%d %H:%M:%S")
        row = my[issue]
        assert all(row[k] == r[k] for k in ("initial_best_grade", "initial_oper_grade"))
        for lead in LEADS:
            assert r[f"h{lead}"] == row[f"km_{lead}"], (issue, lead)
    report = {"storms":len({r["storm_id"] for r in wide}), "issue_rows":len(wide), "all_blank_issue_rows":sum(not any(r[f"km_{lead}"] for lead in LEADS) for r in wide),
              "nonempty_analysis_cells":sum(int(r["lead_h"])==0 for r in long), "nonempty_forecast_cells":sum(int(r["lead_h"])>0 for r in long),
              "maysak_independent_comparisons_including_blank_cells": len(maysak)*len(LEADS)}
    for name, records in (("appendix3",summaries), ("table4_1",t41)):
        deltas = []
        counts_checked = 0
        for r in records:
            group = r.get("initial_group","TS_STS_TY")
            lead = int(r["lead_h"])
            arr = annual[lead] if r["storm_id"] == "ALL" else samples[(r["storm_id"], group, lead)]
            if r["published_n"]:
                assert len(arr) == int(r["published_n"]), (name,r,len(arr))
                counts_checked += 1
            if r["published_mean_km"]:
                error = abs(mean(arr)-int(r["published_mean_km"]))
                # Official means and individual observations are independently rounded to whole km.
                assert error <= 1.0000001, (name,r,mean(arr))
                deltas.append(error)
        report[name] = {"sample_counts_checked":counts_checked, "published_means_checked":len(deltas),
                        "largest_absolute_mean_discrepancy_km":round(max(deltas),3)}
    report["non_TD_counts_by_lead"] = {str(l):len(annual[l]) for l in LEADS}
    report["non_TD_means_by_lead_km"] = {str(l):round(mean(annual[l]),3) for l in LEADS}
    return report


if __name__ == "__main__":
    report = json.dumps(run(),indent=2) + "\n"
    (HERE / "jma_transcription_checks.json").write_text(report,encoding="utf-8")
    print(report)
