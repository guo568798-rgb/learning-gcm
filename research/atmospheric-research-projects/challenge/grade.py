"""Offline evaluation. Default uses starter, --reference checks the shipped solution."""
import sys,math,json
from io_cards import load_case,BASE
import starter
from answer_key import solve
solution=solve if "--reference" in sys.argv else starter
key=json.loads((BASE/"answer_key/expected.json").read_text(encoding="utf-8"))
def close(a,b,tol=2e-4):
    if b is None:return a is None
    if isinstance(b,str):return a==b
    return isinstance(a,(int,float)) and math.isclose(a,b,rel_tol=1e-7,abs_tol=tol)
def group(title,points,f):
    try:ok=f()
    except Exception as e:print("  ",type(e).__name__,str(e));ok=False
    print(f"{title}: {points if ok else 0}/{points}")
    return points if ok else 0
def check_physics():
    return all(close(solution.excess(*case),solve.excess(*case)) for case in
               [(31.2,10,30.9,15),(-50,.2,-51,.15),(15,6,15,6),(0,0,2,0)])
def check_support():
    r,_=load_case("Nanjing")
    for top,mode in [(103,"stop"),(136.7,"dry"),(343.4,"stop"),(163,"stop")]:
        a=solution.prepare(r,top,mode);b=solve.prepare(r,top,mode)
        if len(a)!=len(b) or not all(close(p,q) and close(u,v) for (p,u),(q,v) in zip(a,b)):return False
    try:solution.prepare(r,90.,"dry")
    except ValueError:return True
    return False
def check_energy():
    xx=(0,.1,.2,.3,.4,.5)
    for d,xc in [([-2,2,-2,4,1,-2],.07),([-1,0,1,0,-1,-2],0),([-2,-1,0,1,1,2],.06),([-1,-2,-1,-2,-3,-1],.12)]:
        prof=[(1000*math.exp(-a),b) for a,b in zip(xx,d)]
        a=solution.score(prof,1000*math.exp(-xc));b=solve.score(prof,1000*math.exp(-xc))
        if not all(close(a[k],v) for k,v in b.items()):return False
    return True
def check_cases(name):
    for case in key:
        if name!=case["name"]:continue
        r,lcl=load_case(name)
        got=solution.score(solution.prepare(r,case["requested_top"],case["policy"]),lcl)
        if not all(close(got[k],v,.02) for k,v in case["answer"].items()):return False
    return True
if __name__=="__main__":
    total=sum([group("virtual temperature",20,check_physics),group("profile bounds",25,check_support),
               group("signed energy / status",25,check_energy),group("Nanjing",10,lambda:check_cases("Nanjing")),
               group("Norman",10,lambda:check_cases("Norman"))])
    print(f"Automated: {total}/90. Scientific note: 10 further points (see README).")
    if total!=90:sys.exit(1)
