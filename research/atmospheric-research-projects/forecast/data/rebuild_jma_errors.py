"""Rebuild the issue-by-lead validation data from the supplied Appendix 3 transcription."""
import csv
import datetime as dt
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEADS = (0, 24, 48, 72, 96, 120)


def rebuild(directory=HERE):
    directory = Path(directory)
    with (directory / "jma_2020_issues_wide.csv").open(encoding="utf-8", newline="") as f:
        wide = list(csv.DictReader(f))
    assert len(wide) == 439
    keys, ids, output = set(), set(), []
    for r in wide:
        t = dt.datetime.strptime(r["issue_utc"], "%Y-%m-%d %H:%M:%S")
        assert t.year == 2020 and t.hour in (0, 6, 12, 18)
        id_, name, page = r["storm_id"], r["storm_name"], int(r["pdf_page"])
        assert 2001 <= int(id_) <= 2023 and page == 59 + int(id_) - 2001
        key = id_, t
        assert key not in keys
        keys.add(key)
        ids.add(id_)
        for lead in LEADS:
            value = r[f"km_{lead}"]
            if value != "":
                assert value.isdigit(), (key, lead, value)
                output.append([id_, name, r["issue_utc"], lead, int(value), r["initial_best_grade"], r["initial_oper_grade"], page])
    assert len(ids) == 23
    with (directory / "jma_2020_track_errors.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("storm_id", "storm_name", "issue_utc", "lead_h", "jma_error_km", "initial_best_grade", "initial_oper_grade", "pdf_page"))
        w.writerows(output)
    return len(wide), len(output)


if __name__ == "__main__":
    print("issues, nonempty error cells:", rebuild())
