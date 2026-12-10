"""A matched 2-by-2 station experiment. Every design measures the same 15 channels."""
import numpy as np
from inverse import HERE,NAMES,stations,truth,catalogue,fit,save

def run():
    obs=[]
    X={"east":[2800,4200,5600,7000,8400], "both_sides":[-7000,-3300,0,3300,7000]}
    Y={"equator":[0]*5, "off_equator":[600,-1000,1400,-800,1200]}
    designs=[]
    for xx,loc in X.items():
        for yy,lat in Y.items():
            key=xx+"_"+yy;designs.append(key)
            for x,y in zip(loc,lat):
                for j in range(3):obs.append(dict(group=key,x_km=x,y_km=y,component=j,channel=NAMES[j],sigma=(.13,.10,.17)[j]))
    obs.extend(r for r in stations() if r["group"]=="blind");group=np.array([r["group"] for r in obs])
    b=group=="blind";sigma=np.array([r["sigma"] for r in obs]);q=truth(obs);pars,M=catalogue(obs)
    # Use common standard-normal disturbances by sensor number across the four designs.
    Z=np.random.default_rng(50377).normal(size=(64,15));result=[]
    for name in designs:
        tr=group==name;rm=[];cs=[];estimated=[]
        for z in Z:
            d=q.copy();d[tr]+=z*sigma[tr];i,a,_=fit(M,d,sigma,tr)
            rm.append(float(np.sqrt(np.mean((M[i,b]*a[i]-q[b])**2))))
            cs.append(pars[i,0]);estimated.append(pars[i,1])
        rq=np.quantile(rm,[.1,.5,.9]);cq=np.quantile(cs,[.1,.5,.9]);tq=np.quantile(estimated,[.1,.5,.9])
        result.append(dict(design=name,sites=5,train_values=15,reps=64,blind_values=int(b.sum()),rmse_q10=rq[0],rmse_med=rq[1],rmse_q90=rq[2],
                         c_q10=cq[0],c_med=cq[1],c_q90=cq[2],tau_q10=tq[0],tau_med=tq[1],tau_q90=tq[2]))
    out=HERE/"outputs";out.mkdir(exist_ok=True,parents=True);save(out/"matched_geometry.csv",result)
    for r in result:print(r["design"],round(r["rmse_med"],3))
if __name__=="__main__":run()
