"""Conditional design simulation for a directional held-out paired loss comparison."""
import csv,json
from pathlib import Path
from statistics import NormalDist
import numpy as np

ROOT=Path(__file__).resolve().parent
REPS=30000
def write(path,r):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def data():
    with (ROOT/"data"/"nanjing_heat_errors.csv").open() as f:r=list(csv.DictReader(f))
    obs=np.array([float(z["observed_days"]) for z in r])
    get=lambda k:np.array([float(z[k]) for z in r])
    a=(get("baseline_days")-obs)**2;b=(get("augmented_days")-obs)**2
    np.testing.assert_allclose(a-b,get("reduction_in_squared_error_days2"))
    return a,b
def mse_gain(R,d):
    if not 0<=d<R:raise ValueError("Target must be less than reference RMSE")
    return 2*R*d-d*d
def noise(centered,n,block,seed,reps=REPS):
    rng=np.random.default_rng(seed);out=[]
    for start in range(0,reps,2000):
        k=min(2000,reps-start);idx=rng.integers(0,len(centered),(k,(n+block-1)//block))
        ii=((idx[:,:,None]+np.arange(block))%len(centered)).reshape(k,-1)[:,:n]
        out.extend(centered[ii].mean(1))
    return np.array(out)
def normal_check(sd,R):
    out=[];N=NormalDist();q=N.inv_cdf(.95)
    for n in (20,30,50):
        for delta in (0.,.5,1.):
            theta=mse_gain(R,delta);se=sd/np.sqrt(n)
            rg=np.random.default_rng(9980+n+int(delta*100))
            sim=(rg.normal(theta,se,REPS)>q*se).mean()
            analytic=N.cdf(theta/se-q)
            if abs(sim-analytic)>.012:raise ValueError("Known Gaussian check failed")
            out.append(dict(summers=n,rmse_gain_days=delta,analytic_power=analytic,simulated_power=sim))
    return out
def main():
    a,b=data();D=a-b;R=np.sqrt(a.mean());centered=D-D.mean();out=ROOT/"results";out.mkdir(exist_ok=True)
    rows=[];prec=[]
    for n in (20,30,50):
        for L in (2,4,6):
            seed=72026+100*n+L
            calibration=noise(centered,n,L,seed)
            evaluate=noise(centered,n,L,seed+1000000)
            critical=np.quantile(calibration,.95)
            # Minimal location shift with P(noise+theta > critical)=0.8 in this empirical design.
            theta80=critical-np.quantile(evaluate,.2)
            equivalent=R-np.sqrt(max(0,R*R-theta80)) if theta80<=R*R else None
            low,hi=np.quantile(evaluate,[.025,.975])
            prec.append(dict(summers=n,block_years=L,standard_error_days2=evaluate.std(ddof=1),
               error_2p5_days2=low,error_97p5_days2=hi,null_critical_one_sided_days2=critical,
               required_mse_gain_for_80pct_days2=theta80,required_rmse_gain_for_80pct_days=equivalent))
            for delta in (0.,.25,.4795137083561283,.5,1.,2.):
                theta=mse_gain(R,delta);power=float(np.mean(evaluate+theta>critical))
                rows.append(dict(summers=n,block_years=L,true_rmse_gain_days=delta,true_mse_gain_days2=theta,
                    one_sided_alpha=.05,estimated_detection_probability=power,monte_carlo_se=(power*(1-power)/REPS)**.5))
    write(out/"power.csv",rows);write(out/"precision.csv",prec);write(out/"gaussian_control.csv",normal_check(D.std(ddof=1),R))
    info=dict(n_historical=len(a),baseline_rmse_days=R,augmented_rmse_days=np.sqrt(b.mean()),
       mean_annual_loss_difference_days2=D.mean(),sd_annual_difference_days2=D.std(ddof=1),
       annual_min_days2=D.min(),annual_max_days2=D.max(),lag1_sample_correlation=np.corrcoef(D[:-1],D[1:])[0,1],
       independent_draws_per_stream=REPS,seed_base=72026)
    (out/"design.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(info)
    print([(r["summers"],round(r["true_rmse_gain_days"],2),round(r["estimated_detection_probability"],3)) for r in rows if r["block_years"]==4])
    print([(r["summers"],r["standard_error_days2"],r["required_rmse_gain_for_80pct_days"]) for r in prec if r["block_years"]==4])
if __name__=="__main__":main()
