"""Frozen input loader, pure standard library."""
from pathlib import Path
import csv,json
BASE=Path(__file__).resolve().parent
def load_case(name):
    with (BASE/"data"/(name+".csv")).open(encoding="utf-8",newline="") as f:
        r=[{k:(float(v) if v else None) for k,v in row.items()} for row in csv.DictReader(f)]
    meta=json.loads((BASE/"data/metadata.json").read_text(encoding="utf-8"))
    return r,meta[name]["lcl_hpa"]
