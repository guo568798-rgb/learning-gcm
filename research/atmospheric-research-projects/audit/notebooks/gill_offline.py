"""Produce the display-independent Gill notebook and verify it in a clean copy."""
import argparse,hashlib,json,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path
from replay import ROOT,HERE

ORIG=ROOT/"gill/gill_lab.ipynb";NEW=ORIG.with_name("gill_lab_offline.ipynb")


def transform():
    nb=json.loads(ORIG.read_text(encoding="utf-8"));cells=[];removed=[]
    for c in nb["cells"]:
        if c["cell_type"]!="code":
            cells.append(c);continue
        preserved=[];images=[]
        for s in "".join(c["source"]).splitlines():
            if s=="from IPython.display import SVG, display":removed.append(s);continue
            m=re.fullmatch(r"display\(SVG\(filename='([^']+)'\)\)",s)
            if m:images.append(m.group(1));removed.append(s);continue
            preserved.append(s)
        c["source"]="\n".join(preserved).splitlines(keepends=True);cells.append(c)
        for f in images:
            title={"outputs/steady_response.svg":"稳态热带响应及模态分解","outputs/switch_off.svg":"关闭热源之后的波动响应"}[f]
            cells.append(dict(cell_type="markdown",id="offline-"+Path(f).stem.replace("_","-"),metadata={},source=[f"![{title}]({f})"]))
    assert len(removed)==3
    nb["cells"]=cells
    return nb


def replay_copy(nb):
    with tempfile.TemporaryDirectory(prefix="gill_clean_") as temp:
        tmp=Path(temp);lab=tmp/"moved"/"gill"
        shutil.copytree(ORIG.parent,lab,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        dst=lab/NEW.name;dst.write_text(json.dumps(nb,ensure_ascii=False),encoding="utf-8")
        h=tmp/"python_worker.py";shutil.copy2(HERE/"replay.py",h)
        env=dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONHASHSEED="1")
        env.pop("PYTHONPATH",None)
        out=subprocess.run([sys.executable,"-P",str(h),"--worker",str(dst)],cwd=lab,env=env,capture_output=True,encoding="utf-8",timeout=80)
        if out.returncode:raise RuntimeError(out.stderr)
        return json.loads(out.stdout)


def main(build):
    original_hash=hashlib.sha256(ORIG.read_bytes()).hexdigest(); nb=transform()
    if build:
        first=replay_copy(nb)
        for i,(c,r) in enumerate(zip([v for v in nb["cells"] if v["cell_type"]=="code"],first["cells"]),1):
            c["execution_count"]=i
            c["outputs"]=[dict(output_type=typ,name=name,text=val.splitlines(keepends=True)) for typ,name,val in r["actual"]]
        NEW.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    stored=json.loads(NEW.read_text(encoding="utf-8"))
    assert [(c["cell_type"],c["source"]) for c in stored["cells"]]==[(c["cell_type"],c["source"]) for c in nb["cells"]]
    second=replay_copy(stored)
    assert len(second["cells"])==5 and all(r["exact_output_match"] and r["sequence_count"]==r["saved_count"] for r in second["cells"])
    assert len(second["relative_references"])==2 and all(x["present"] for x in second["relative_references"])
    assert hashlib.sha256(ORIG.read_bytes()).hexdigest()==original_hash
    second.update(original_file_sha256=original_hash,offline_file_sha256=hashlib.sha256(NEW.read_bytes()).hexdigest(),omitted_numerical_source_lines=0)
    (HERE/"gill_replay.json").write_text(json.dumps(second,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    print("Gill: five verified stdout streams and two relative SVGs; original preserved.",original_hash)


if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("--build",action="store_true");main(q.parse_args().build)
