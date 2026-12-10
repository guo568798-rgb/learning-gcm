"""Synthetic parameter recovery at fixed physical stations, with an unobserved source amplitude."""
from pathlib import Path
from dataclasses import replace
import csv,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from model import Params,source,inviscid,basis,steady,coordinates
from plots import write,txt,ln,img
BETA=2.28e-11;CIRC_KM=40000.;MERID_KM=850.;REF_C=16.;SEED=78319
CS=np.arange(10.,24.1,1.);TAUS=np.arange(2.5,7.1,.5);WIDTHS=np.arange(1400.,3201.,200.)
TRUE=(17.3,4.7,2250.,40.);NAMES=("u","v","geopotential_over_16")

def config(c,tau,width,nx=128,modes=10):
    L=np.sqrt(c/BETA)/1000;T=L*1000/c/86400
    return Params(nx=nx,modes=modes,length=CIRC_KM/L,r=T/tau,eps=T/tau,sx=width/L,sy=MERID_KM/L),L
def stations():
    rows=[]
    def add(group,x,y,comp):
        for j in comp:rows.append(dict(group=group,x_km=x,y_km=y,channel=NAMES[j],component=j,sigma=[.13,.10,.17][j]))
    for xx in [3200,4500,6000,7600,9000]:add("equator_train",xx,0,[0])
    for xx,yy in [(-6500,850),(-2600,-1200),(0,1300),(2000,-800),(5000,1600)]:add("extra_train",xx,yy,[0,1,2])
    for xx in [-8000,-5000,-1400,800,3500,7800]:
        for yy in [-1800,-600,600,1800]:add("blind",xx,yy,[0,1,2])
    # Added after the primary observations so their fixed-noise realization remains unchanged.
    for xx in np.linspace(3100,9900,15).tolist():add("extra_east_u",xx,0,[0])
    return rows
def make_stencil(p,L,rows):
    x=(np.array([r["x_km"] for r in rows])/L+p.length/2)/(p.length/p.nx)
    i=np.floor(x).astype(int)%p.nx;frac=x-np.floor(x)
    jy=np.array([r["y_km"] for r in rows])/L
    j=np.array([r["component"] for r in rows]);B=basis(p.modes,jy).T
    return i,frac,j,B
def at_sites(state,p,L,c,rows,stencil=None):
    i,frac,j,B=make_stencil(p,L,rows) if stencil is None else stencil
    vals=(1-frac[:,None])*state[i,j,:]+frac[:,None]*state[(i+1)%p.nx,j,:]
    return (vals*B).sum(-1)*np.where(j==2,c/REF_C,1.)
def truth(rows,params=TRUE):
    c,tau,w,amp=params;p,L=config(c,tau,w,256,18)
    return amp*at_sites(steady(p)[0],p,L,c,rows)
def catalogue(rows,cs=CS,taus=TAUS,widths=WIDTHS):
    """Solve one transfer function per (c,tau,k); transform all Gaussian widths separately."""
    pars=[];pred=[]
    for c in cs:
        p,L=config(c,4,2000);nx=p.nx;n=p.modes;x=coordinates(p);dx=p.length/nx
        st=make_stencil(p,L,rows)
        ks=2*np.pi*np.fft.rfftfreq(nx,dx);ks[-1]=0
        op=np.stack([inviscid(k,n) for k in ks]);unit=np.eye(3*n)
        # Isolate meridional coefficients using the zonal integral of the full physical source.
        rhs=source(p).sum(0).ravel()*dx
        gx=[]
        for width in widths:
            sx=width/L;g=sum(np.exp(-.5*((x+j*p.length)/sx)**2) for j in (-1,0,1));gx.append(np.fft.rfft(g/(g.sum()*dx)))
        for tau in taus:
            pp,_=config(c,tau,2000)
            response=np.linalg.solve(pp.r*unit[None,:,:]-op,np.broadcast_to(rhs,(len(ks),3*n))[...,None])[...,0].reshape(len(ks),3,n)
            states=np.fft.irfft(np.array(gx)[:,:,None,None]*response[None,:,:,:],n=nx,axis=1)
            for width,s in zip(widths,states):
                pars.append((c,tau,width));pred.append(at_sites(s,p,L,c,rows,st))
    return np.array(pars),np.array(pred)
def fit(pred,y,sigma,idx):
    # Positive common source scale. Observations in the blind set never enter this dot product.
    M=pred[:,idx]/sigma[idx];t=y[idx]/sigma[idx]
    amp=np.maximum(0,(M@t)/np.sum(M*M,axis=1))
    chi=np.sum((M*amp[:,None]-t)**2,axis=1)
    best=int(chi.argmin());return best,amp,chi
def local_shapes(sites,sigma,masks):
    # Local Jacobian at the synthetic truth, using log-parameter perturbations. The
    # unknown amplitude direction is projected out before forming singular values.
    base=np.array(TRUE);dlog=.002;pred=truth(sites)/sigma
    J=[]
    for i in range(3):
        pos=base.copy();neg=base.copy();pos[i]*=np.exp(dlog);neg[i]*=np.exp(-dlog)
        J.append((truth(sites,pos)-truth(sites,neg))/(2*dlog*sigma))
    J=np.array(J).T;result=[]
    for lab,idx in masks.items():
        u=pred[idx]/np.linalg.norm(pred[idx]);jj=J[idx]-np.outer(u,u@J[idx])
        _,s,v=np.linalg.svd(jj,full_matrices=False)
        weak=v[-1]*(-1 if v[-1,0]<0 else 1)
        result.append(dict(design=lab,singular_max=s[0],singular_mid=s[1],singular_min=s[2],
             condition_number=s[0]/s[2],weak_log_c=weak[0],weak_log_tau=weak[1],weak_log_width=weak[2]))
    return result
def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def panel(path,profiles):
    colors=["f3f6d9","a7d2bb","6b9fb4","54669c","452d6f"]
    it=[txt(30,37,"Which parameter combinations survive the station data?",25,bold=True),
        txt(30,63,"Synthetic tropical shallow-water experiment   /   each cell minimizes over heating width and amplitude",14)]
    for j,(lab,z) in enumerate(profiles):
        x=67+405*j;y=116;w=330;h=235
        it.extend([txt(x,y-13,lab,15,bold=True),img(x,y,w,h,z.T[::-1],(0,12),colors)])
        X=lambda v:x+(v-CS[0]+.5)/len(CS)*w
        Y=lambda v:y+(TAUS[-1]-v+.25)/(len(TAUS)*.5)*h
        for v in (10,14,18,22,24):it.append(txt(X(v),y+h+19,str(v),12,"middle"))
        for v in (3,4,5,6,7):it.append(txt(x-5,Y(v)+4,str(v),12,"end"))
        it.extend([ln(X(TRUE[0])-5,Y(TRUE[1]),X(TRUE[0])+5,Y(TRUE[1]),"#e45327",2.5),ln(X(TRUE[0]),Y(TRUE[1])-5,X(TRUE[0]),Y(TRUE[1])+5,"#e45327",2.5),txt(x+w/2,y+h+42,"Gravity-wave speed c (m/s)",13,"middle")])
    it += [txt(30,431,"Vertical axis: decay time in days. The orange cross is the off-grid truth. Pale cells fit the training data better.",13),
           img(30,450,170,12,np.linspace(0,12,200)[None,:],(0,12),colors),txt(30,485,"0",12),txt(199,485,"≥12",12,"end"),txt(217,461,"Increase in chi-square relative to each panel's best fit",13)]
    write(path,874,506,it)
def run(out=HERE/"outputs"):
    out.mkdir(parents=True,exist_ok=True);sites=stations();sig=np.array([r["sigma"] for r in sites]);latent=truth(sites)
    noise=np.random.default_rng(SEED).normal(size=len(sites))*sig;data=latent+noise
    for r,a,b in zip(sites,latent,data):r.update(synthetic_truth=float(a),measurement=float(b))
    save(out/"stations.csv",sites)
    pars,M=catalogue(sites);groups=np.array([s["group"] for s in sites]);blind=groups=="blind"
    res=[];prof=[];grid=[];checks=[];rep=[];bpred=[]
    rs=np.random.default_rng(79007)
    datasets=latent[None,:]+rs.normal(size=(64,len(sites)))*sig
    masks={"equator":groups=="equator_train","more_east_u":np.isin(groups,["equator_train","extra_east_u"]),
           "offequator_wind":(groups=="equator_train")|((groups=="extra_train")&np.array([s["component"]<2 for s in sites])),
           "enriched":np.isin(groups,["equator_train","extra_train"])}
    save(out/"local_information.csv",local_shapes(sites,sig,masks))
    labels={"equator":"Five east-equatorial u values","enriched":"Twenty values with off-equatorial data"}
    for lab,idx in masks.items():
        best,A,chi=fit(M,data,sig,idx)
        c,tau,width=pars[best];delta=chi-chi[best];accepted=delta<=6
        blind_pred=A[best]*M[best,blind];rms=lambda v:float(np.sqrt(np.mean(v*v)))
        yhat=A[best]*M[best]
        for j in np.flatnonzero(blind):bpred.append(dict(design=lab,station_id=int(j),predicted=float(yhat[j]),observed=float(data[j]),true_value=float(latent[j]),channel=sites[j]["channel"]))
        quant=np.quantile((A[accepted,None]*M[accepted][:,blind]),[.05,.95],axis=0)
        d=dict(design=lab,train_n=int(idx.sum()),blind_n=int(blind.sum()),c=c,tau=tau,width=width,depth=c*c/9.81,A=A[best],chi2=chi[best],
               acceptable_n=int(accepted.sum()),c_lo=pars[accepted,0].min(),c_hi=pars[accepted,0].max(),tau_lo=pars[accepted,1].min(),tau_hi=pars[accepted,1].max(),
               width_lo=pars[accepted,2].min(),width_hi=pars[accepted,2].max(),blind_weighted_rmse=rms((blind_pred-data[blind])/sig[blind]),
               blind_truth_rmse_mps=rms(blind_pred-latent[blind]),median_candidate_blind_90_span=np.median(quant[1]-quant[0]))
        _,a_oracle,q_oracle=fit(latent[None,:]/TRUE[3],data,sig,idx)
        d.update(exact_truth_chi_minus_grid_min=float(q_oracle[0]-chi[best]),blind_weighted_noise_floor=rms((latent[blind]-data[blind])/sig[blind]))
        res.append(d);zz=delta.reshape(len(CS),len(TAUS),len(WIDTHS)).min(axis=2)
        if lab in labels:prof.append((labels[lab],zz))
        for k in range(len(pars)):grid.append(dict(design=lab,c=pars[k,0],tau=pars[k,1],width=pars[k,2],A=A[k],chi2=chi[k],delta=delta[k]))
        for id,dat in enumerate(datasets):
            i,aa,_=fit(M,dat,sig,idx);h=M[i,blind]*aa[i]
            rep.append(dict(design=lab,rep=id,c=pars[i,0],tau=pars[i,1],width=pars[i,2],blind_latent_rmse_mps=rms(h-latent[blind])))
    # One high-resolution truth, 64 replicate measurement noises, never 64 different atmospheres.
    for lab in masks:
        rr=[r for r in rep if r["design"]==lab]
        for key in ("c","tau","width","blind_latent_rmse_mps"):
            a=np.array([r[key] for r in rr]);v=np.quantile(a,[.1,.5,.9]);checks.append(dict(design=lab,metric=key,q10=v[0],median=v[1],q90=v[2]))
    save(out/"fits.csv",res);save(out/"profiles.csv",grid);save(out/"blind_predictions.csv",bpred);save(out/"noise_repeats.csv",rep);save(out/"repeat_summary.csv",checks)
    panel(out/"inverse_profiles.svg",prof)
    print(json.dumps(res,indent=2))
if __name__=="__main__":run()
