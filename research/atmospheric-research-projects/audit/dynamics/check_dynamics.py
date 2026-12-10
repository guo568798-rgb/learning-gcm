"""Offline independent recomputation. Imports no lab code and writes only beside this file."""
import csv, json, math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]


def table(f):
    with f.open(encoding="utf-8-sig",newline="") as h:return list(csv.DictReader(h))


def save(name,rr):
    with (HERE/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator="\n");w.writeheader();w.writerows(rr)


def optimal():
    root=BASE/"optimal/results";tab=table(root/"gains.csv");result=[]
    for m,U in [(2,0),(2,15),(5,55)]:
        with np.load(root/f"seed_T12_L5_m{m}_U{U}_12h.npz") as a:
            x=a["optimal_scaled"];y=a["final_scaled"]
            ell=np.arange(m,13); width=len(ell)
            w=np.sqrt(np.vstack([np.tile(6371000.**2*1e-10/(5*ell*(ell+1)),(10,1)),
                  np.full((5,width),1004./(300.*5)),np.full((1,width),287.*300*.01**2)])).ravel()
            wdiff=float(abs(w-a["sqrt_weight"]).max())
            assert wdiff<1e-12
            def split(z):
                e=(z.real**2+z.imag**2)*w**2
                e=e.reshape(16,13-m)
                return np.array([e[:10].sum(),e[10:15].sum(),e[15].sum()])
            xx,yy=split(x),split(y);g=yy.sum()/xx.sum()
            r=next(v for v in tab if (int(v["T"]),int(v["L"]),int(v["m"]),v["background"],int(v["hours"]))==(12,5,m,str(U),12))
            eg=abs(g-float(r["gain_energy"]))
            alpha=float(r["modal_alpha_d_inv"])
            gm=math.exp(2*.5*alpha)
            fractions=np.r_[xx/xx.sum(),yy/yy.sum()]
            reported=[float(r[when+"_"+var+"_fraction"]) for when in ("initial","final") for var in ("KE","T","ps")]
            ef=float(np.max(abs(fractions-reported)))
            assert eg<1e-11 and ef<1e-12 and abs(gm-float(r["modal_gain_energy"]))<1e-10
            result.append(dict(wavenumber=m,U_ms=U,energy_gain=g,amplitude_gain=math.sqrt(g),modal_energy_gain=gm,
                 initial_T_fraction=fractions[1],final_wind_fraction=fractions[3],energy_gain_table_abs_diff=eg,max_fraction_abs_diff=ef,
                 recomputed_sqrt_metric_max_diff=wdiff))
    save("optimal.csv",result)
    return result


def sph_project(f,lat,lon,T):
    # Integrate the explicit complex spherical harmonics on Gaussian nodes.
    mu=np.sin(np.radians(lat));nodes,gw=np.polynomial.legendre.leggauss(len(lat))
    np.testing.assert_allclose(mu,nodes,atol=1e-14)
    lam=np.radians(lon);out=np.zeros_like(f,dtype=float)
    pmm=np.ones_like(mu)
    for m in range(T+1):
        if m:pmm=-(2*m-1)*np.sqrt(1-mu**2)*pmm
        phase=np.exp(1j*m*lam)
        fm=np.einsum("...yx,x->...y",f,phase.conj())/len(lon)
        plats=[pmm]
        if T>m:plats.append((2*m+1)*mu*pmm)
        for l in range(m+2,T+1):
            plats.append(((2*l-1)*mu*plats[-1]-(l+m-1)*plats[-2])/(l-m))
        piece=np.zeros_like(fm)
        for j,p in enumerate(plats):
            ell=m+j
            # Analytic result for integral of (P_l^m)^2 in mu; no fit / QR.
            den=2/(2*ell+1)*math.factorial(ell+m)/math.factorial(ell-m)
            coeff=(fm@(p*gw))/den
            piece+=coeff[...,None]*p
        out+=(1 if m==0 else 2)*np.real(piece[...,None]*phase)
    return out


def nearest(lat,lon,yl,xl):
    y=np.radians(lat[:,None]);x=np.radians(lon[None,:])
    c=np.sin(y)*math.sin(math.radians(yl))+np.cos(y)*math.cos(math.radians(yl))*np.cos(x-math.radians(xl))
    return np.unravel_index(c.argmax(),c.shape)


def rise(f,iy,ix):
    return min(f[iy+di,(ix+dj)%f.shape[-1]] for di in (-1,0,1) for dj in (-1,0,1) if (di,dj)!=(0,0))-f[iy,ix]


def pms(ps,z,T):return ps*np.exp(z/(287.05*T))/100.


def projection():
    root=BASE/"maysak/projection"; orig=table(root/"factorial.csv"); rs=[]
    tr=table(BASE/"maysak/maysak_track.csv")
    with np.load(root/"coarse_fields.npz") as a:
        lat,lon,ps,z=a["latitude"],a["longitude"],a["ps"],a["phi"];A=lambda f:sph_project(f,lat,lon,21)
        pp,zz=A(ps),A(z)
        errp=float(abs(pp-a["ps_upstream_t21"]).max());errz=float(abs(zz-a["phi_upstream_t21"]).max())
        assert errp<1e-6 and errz<1e-6
        for t in (275,290,305):
            cases={"unfiltered":pms(ps,z,t),"ps_only":pms(pp,z,t),"phi_only":pms(ps,zz,t),
                   "both_before":pms(pp,zz,t),"after_reduction":A(pms(ps,z,t))}
            for j,h in enumerate(a["lead_hours"]):
                obs=next(r for r in tr if r["utc"]==f"2020-09-0{1+int(h)//24} 00")
                iy,ix=nearest(lat,lon,float(obs["lat"]),float(obs["lon"]))
                for name,field in cases.items():
                    p=float(field[j,iy,ix]);dr=float(rise(field[j],iy,ix))
                    rr=next(r for r in orig if int(r["cut"])==21 and float(r["Tref_K"])==t and int(r["lead_h"])==h and r["path"]==name)
                    assert abs(float(rr["anchor_lat"])-lat[iy])<1e-9 and abs(float(rr["anchor_lon"])-lon[ix])<1e-9
                    dp=abs(float(rr["pressure_hpa"])-p);dg=abs(float(rr["min_8neighbour_rise_hpa"])-dr)
                    assert max(dp,dg)<1e-7
                    rs.append(dict(T_K=t,lead_h=int(h),path=name,pressure_hpa=p,rise_hpa=dr,abs_pressure_diff_hPa=dp,abs_rise_diff_hPa=dg))
            if t==290:
                iy,ix=nearest(lat,lon,26.9,126.)
                v={k:v[0,iy,ix] for k,v in cases.items()}
                # At the same cell F(p,z) is linear in p and nonlinear in z.
                interaction=v["both_before"]-v["ps_only"]-v["phi_only"]+v["unfiltered"]
    save("projection.csv",rs)
    return dict(cases=len(rs),global_pressure_projection_max_abs_Pa=errp,global_terrain_projection_max_abs_m2s2=errz,
       max_pressure_table_diff_hPa=max(r["abs_pressure_diff_hPa"] for r in rs),max_rise_table_diff_hPa=max(r["abs_rise_diff_hPa"] for r in rs),
       at_fixed_launch_cell_factorial_pressure_interaction_hPa=interaction)


def gill():
    d=BASE/"gill/outputs";s=json.loads((d/"summary.json").read_text())["base"]
    with np.load(d/"steady_fields.npz") as a:
        x,y,f=a["x"],a["y"],a["full"]; dx=x[1]-x[0];dy=y[1]-y[0]
        # Trapezoidal quadrature in physical y; periodic rectangle rule in x.
        wy=np.full(len(y),dy);wy[[0,-1]]*=.5
        def integral(q):return np.einsum("cyx,y->",q,wy)*dx
        psi0=np.exp(-y*y/2)/np.pi**.25
        psi1=math.sqrt(2)*y*psi0;psi2=(2*y*y-1)*psi0/math.sqrt(2)
        p=(f[2]+f[0])/math.sqrt(2);m=(f[2]-f[0])/math.sqrt(2)
        def coeff(v,b):return np.einsum("yx,y,y->x",v,b,wy)
        kc=coeff(p,psi0);kfield=np.zeros_like(f);kfield[0]=kfield[2]=psi0[:,None]*kc/math.sqrt(2)
        z=np.array([np.fft.rfft(coeff(p,psi2)),np.fft.rfft(coeff(f[1],psi1)),np.fft.rfft(coeff(m,psi0))])
        ks=2*np.pi*np.fft.rfftfreq(len(x),dx);ks[-1]=0
        slow=np.empty_like(z)
        for i,k in enumerate(ks):
            roots=np.sort(np.roots([1,0,-(k*k+3),-k]).real);left,mid,right=roots
            # Spectral projector polynomial from distinct dispersion roots.
            H=np.array([[k,1j*math.sqrt(2),0],[-1j*math.sqrt(2),0,1j],[0,-1j,-k]])
            I=np.eye(3)
            slow[:,i]=((H-left*I)@(H-right*I)@z[:,i])/((mid-left)*(mid-right))
        q,v,ma=np.fft.irfft(slow,n=len(x),axis=1)
        rr=np.stack([(psi2[:,None]*q-psi0[:,None]*ma)/math.sqrt(2),psi1[:,None]*v,(psi2[:,None]*q+psi0[:,None]*ma)/math.sqrt(2)])
        total=.5*integral(f*f);den=2*total
        stats=dict(energy=total,kelvin_energy_fraction=integral(kfield*kfield)/den,rossby1_energy_fraction=integral(rr*rr)/den,
                   rest_energy_fraction=integral((f-kfield-rr)**2)/den)
        # Symmetric source-exterior windows omit the unmatched periodic endpoint.
        em=(x>=5)&(x<24);wm=(x<=-5)&(x>-24)
        for k,a1,mask in [("east_kelvin_share",kfield,em),("west_rossby1_share",rr,wm)]:
            num=integral(a1[:,:,mask]**2);d0=integral(a1[:,:,em|wm]**2);stats[k]=num/d0
        errs={k:abs(s[k]-v) for k,v in stats.items()}
        assert max(errs.values())<2e-7,errs
        U=a["kelvin"];V=a["rossby_n1"]
        stats["relative_field_diff_kelvin"]=float(np.linalg.norm(U-kfield)/np.linalg.norm(U))
        stats["relative_field_diff_rossby"]=float(np.linalg.norm(V-rr)/np.linalg.norm(V))
        work=dx*np.einsum("yx,yx,y->",f[2],a["source"],wy)
        stats["forcing_work"]=work;stats["dissipation"]=.14*den
        stats["max_table_difference"]=max(errs.values())
    # The circular energy-centroid first moment can be computed entirely from
    # adjacent Fourier coefficients, without forming or tracking a spatial packet.
    k=np.arange(1,192)*2*np.pi/96;band=np.exp(-.5*((k-.65)/.16)**2)
    def middle(x):return np.array([np.sort(np.roots([1,0,-(q*q+3),-q]).real)[1] for q in x])
    om=middle(k); dh=1.e-5;gv=(middle(k+dh)-middle(k-dh))/(2*dh)
    wave=table(d/"free_packets.csv");stats["packet"]={}
    for name,freq,group in (("Kelvin",k,np.ones_like(k)),("Rossby_n1",om,gv)):
        time=np.linspace(0,14,71)
        moments=(np.exp(1j*time[:,None]*np.diff(freq))@(band[:-1]*band[1:]))
        cen=np.unwrap(np.angle(moments))*96/(2*np.pi)
        slope=float(np.sum((time-time.mean())*(cen-cen.mean()))/np.sum((time-time.mean())**2))
        weighted=float(np.average(group,weights=band**2))
        rep=next(v for v in wave if v["mode"]==name)
        assert abs(slope-float(rep["measured"]))<1e-9 and abs(weighted-float(rep["theory"]))<1e-8
        stats["packet"][name]=dict(spectral_centroid_speed=slope,finite_difference_group_speed=weighted,
              centroid_vs_archive_abs_diff=abs(slope-float(rep["measured"])),spread_related_difference=slope-weighted)
    return stats


def factorial():
    root=BASE/"maysak/balanced/fields";order=("P0W0","P1W0","P0W1","P1W1")
    arms={}
    for key in order:
        with np.load(root/(key+".npz")) as d:arms[key]={k:d[k] for k in d.files}
    a=arms["P0W0"];lat=a["latitude"];lon=a["longitude"];hours=a["hours"]
    g=(lat[:,None]>=18)&(lat[:,None]<=44)&(lon[None,:]>=112)&(lon[None,:]<=144)
    area=np.cos(np.radians(lat))[:,None]*np.ones((1,len(lon)));rr=[]
    yy,xx=np.meshgrid(np.radians(lat),np.radians(lon),indexing="ij")
    la,lo=np.radians([24.91992862994861,123.75])
    dist=6371.0088*np.arccos(np.clip(np.sin(yy)*np.sin(la)+np.cos(yy)*np.cos(la)*np.cos(xx-lo),-1,1))
    disk=dist<=1600;diskchecks=[];brackets=[]
    official=table(root.parent/"results/interaction.csv")
    for key,data in arms.items():
        p=data["ps"];finite=np.isfinite(data["u850"])&np.isfinite(data["v850"])
        # Eight equal sigma layers have physical level centres at sigma 1/16 through 15/16.
        bracket=(p/16<=85000)&(15*p/16>=85000)
        brackets.append(dict(arm=key,total=finite.size,finite_850=int(finite.sum()),bracketed_but_missing=int((bracket&~finite).sum()),
            finite_without_bracket=int((finite&~bracket).sum()),above_surface_below_lowest_model_level=int(((p>=85000)&~bracket).sum()),
            below_surface=int((p<85000).sum())))
    for i,h in enumerate(hours):
        ps=np.array([arms[v]["ps"][i] for v in order])/100
        u=np.array([arms[v]["u850"][i] for v in order]);v=np.array([arms[v]["v850"][i] for v in order])
        mask=g & np.isfinite(u).all(axis=0)&np.isfinite(v).all(axis=0)&np.isfinite(ps).all(axis=0)
        def rms(a):return math.sqrt(np.average(a[mask],weights=area[mask]))
        def contrast(q,w):return np.tensordot(w,q,axes=1)
        for name,wt in (("pressure_alone",[-1,1,0,0]),("wind_alone",[-1,0,1,0]),("joint",[-1,0,0,1]),("interaction",[1,-1,-1,1])):
            dp,du,dv=(contrast(q,wt) for q in (ps,u,v))
            rr.append(dict(lead_h=int(h),contrast=name,common_valid_cells=int(mask.sum()),ps_RMS_hPa=rms(dp*dp),wind_vector_RMS_m_s=rms(du*du+dv*dv)))
            if name=="interaction":
                dep=disk&np.isfinite(dp);dem=disk&np.isfinite(du)&np.isfinite(dv)
                vp=math.sqrt(np.average(dp[dep]**2,weights=area[dep])); vw=math.sqrt(np.average((du**2+dv**2)[dem],weights=area[dem]))
                row=next(r for r in official if int(r["hour"])==h)
                ep=abs(vp-float(row["RMS_factorial_interaction_ps_hPa"]));ew=abs(vw-float(row["RMS_factorial_interaction_wind850_m_s"]))
                assert max(ep,ew)<1e-10
                diskchecks.append(dict(lead_h=int(h),disk_wind_cells=int(dem.sum()),ps_RMS_hPa=vp,wind_RMS_m_s=vw,
                          abs_table_diff_hPa=ep,abs_table_diff_m_s=ew))
    save("four_arm.csv",rr)
    save("official_disk_interactions.csv",diskchecks);save("pressure_bracket.csv",brackets)
    out={str(int(h)):{q["contrast"]:[q["ps_RMS_hPa"],q["wind_vector_RMS_m_s"]] for q in rr if q["lead_h"]==h} for h in (0,6,48)}
    # Launch additivity in pressure is exact at the archive precision. Pressure-level
    # interpolation can change launch winds despite the same model-level wind.
    assert out["0"]["interaction"][0]<1e-8
    return dict(rectangle=out,official_disk_last=diskchecks[-1],max_disk_pressure_table_diff=max(v["abs_table_diff_hPa"] for v in diskchecks),
        max_disk_wind_table_diff=max(v["abs_table_diff_m_s"] for v in diskchecks),vertical_bracket=brackets)


def run():
    result=dict(optimal=optimal(),projection=projection(),gill=gill(),four_arm=factorial())
    (HERE/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":run()
