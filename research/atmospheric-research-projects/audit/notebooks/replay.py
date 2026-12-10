"""Replay stored stream-only teaching notebooks in separate cold Python processes.

Run from any directory. The outer process and all workers write only in a new
temporary directory plus this audit directory. No original notebook is edited.
"""
import argparse,contextlib,io,json,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
TARGET={"volcano":"tutorial.ipynb","sounding":"nanjing_parcel.ipynb","cones":"tutorial.ipynb"}


def worker(path):
    root=path.parent.resolve();sys.path.insert(0,str(root))
    import numpy as np
    nb=json.loads(path.read_text(encoding="utf-8"));results=[];ns={"__name__":"__main__"}
    checks=[]
    for cell in nb["cells"]:
        if cell["cell_type"]=="markdown":
            for v in re.findall(r"!?\[[^\]]*\]\(([^\s)]+)\)","".join(cell["source"])):
                if "://" not in v and not v.startswith('#'):
                    f=(root/v).resolve()
                    checks.append({"relative_reference":v,"present":f.is_file()})
    nth=0
    for i,c in enumerate(nb["cells"]):
        if c["cell_type"]!="code":continue
        nth+=1; stdout=io.StringIO();stderr=io.StringIO()
        with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
            exec(compile("".join(c["source"]),f"{path.name}:cell{i+1}","exec"),ns)
        expected=[(o.get("output_type"),o.get("name"),"".join(o.get("text",[]))) for o in c.get("outputs",[])]
        got=[("stream",n,buf.getvalue()) for n,buf in (("stdout",stdout),("stderr",stderr)) if buf.getvalue()]
        # No synthesised display output; bibliographic markdown links are not executed.
        results.append(dict(cell_position=i+1,saved_count=c.get("execution_count"),sequence_count=nth,
                            exact_output_match=expected==got,expected=expected,actual=got))
    imported={k:str(Path(m.__file__).resolve().relative_to(root)) for k,m in sys.modules.items()
               if getattr(m,"__file__",None) and Path(m.__file__).resolve().is_relative_to(root)}
    print(json.dumps(dict(python=sys.version.split()[0],numpy=np.__version__,cold_start=True,
                          local_imports=imported,relative_references=checks,cells=results),ensure_ascii=True))


def job(case):
    name,setting,exe=case
    with tempfile.TemporaryDirectory(prefix="atmos_notebook_") as td:
        temp=Path(td);root=temp/"moved-course"/name
        shutil.copytree(ROOT/name,root,ignore=shutil.ignore_patterns("__pycache__","*.pyc",".ipynb_checkpoints"))
        harness=temp/"independent_worker.py";shutil.copyfile(__file__,harness)
        # Fresh environment for imports, keep installed NumPy, no reference to the source tree.
        env=dict(os.environ);env.pop("PYTHONPATH",None)
        env.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED=str(setting),
                   OPENBLAS_NUM_THREADS=str(setting),OMP_NUM_THREADS=str(setting),MKL_NUM_THREADS=str(setting))
        p=subprocess.run([exe,"-P",str(harness),"--worker",str(root/TARGET[name])],cwd=root,env=env,
                         capture_output=True,encoding="utf-8",timeout=120)
        if p.returncode:raise RuntimeError(name+" "+p.stderr[-2000:])
        r=json.loads(p.stdout);r.update(notebook=name+"/"+TARGET[name],threads_and_seed=setting)
        return r


def main(exe):
    tasks=[(n,c,exe) for n in TARGET for c in (1,2)]
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(job,tasks))
    status={"jobs":len(results),"total_cell_executions":sum(len(r["cells"]) for r in results),
            "all_structured_outputs_match":all(c["exact_output_match"] for r in results for c in r["cells"]),
            "all_execution_numbers_match":all(c["sequence_count"]==c["saved_count"] for r in results for c in r["cells"]),
            "all_local_markdown_targets_present":all(c["present"] for r in results for c in r["relative_references"])}
    g=json.loads((ROOT/"gill"/"gill_lab.ipynb").read_text(encoding="utf-8"))
    gs=[c for c in g["cells"] if c["cell_type"]=="code"]
    probe=subprocess.run([exe,"-c","from IPython.display import SVG, display"],capture_output=True,text=True)
    status["gill_metadata_only"]={"code_cells":len(gs),"blank_execution_count":sum(c["execution_count"] is None for c in gs),
                                  "no_stored_outputs":sum(not c["outputs"] for c in gs),"replayed":False,
                                  "ipython_display_import_available":probe.returncode==0}
    (HERE/"replay_results.json").write_text(json.dumps({"summary":status,"runs":results},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(status,indent=2))
    assert all(status[k] for k in ("all_structured_outputs_match","all_execution_numbers_match","all_local_markdown_targets_present"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=Path);p.add_argument("--python",default=sys.executable);args=p.parse_args()
    if args.worker:worker(args.worker)
    else:main(args.python)
