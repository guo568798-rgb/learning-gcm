"""Daily, periodic longitude grid. Positive frequency and positive k mean eastward."""
import itertools
import numpy as np

CIRCUMFERENCE = 2*np.pi*6371000.0
BANDS = ("mjo_box", "kelvin_wedge")

def seasonal_residual(raw, harmonics=3):
    """Per-gridpoint least squares mean plus first three harmonics at 365.2425 days."""
    n = len(raw)
    t = np.arange(n)*2*np.pi/365.2425
    design = np.column_stack([np.ones(n)]+[fn(h*t) for h in range(1,harmonics+1) for fn in (np.sin,np.cos)])
    flat = np.asarray(raw,dtype=float).reshape(n,-1)
    q,_ = np.linalg.qr(design)
    return (flat-q@(q.T@flat)).reshape(raw.shape)

def parity(x,lat):
    """Return S/A over nonnegative latitudes plus full-belt area weights."""
    lat=np.asarray(lat)
    if len(lat)%2!=1 or not np.allclose(lat, -lat[::-1]) or not np.all(np.diff(lat)>0):
        raise ValueError("Require symmetric ascending latitudes including 0 once")
    h=len(lat)//2
    north=x[:,h:,:]
    south=x[:,h::-1,:]
    wt=np.cos(np.deg2rad(lat[h:])); wt[1:]*=2; wt/=wt.sum()
    return (north+south)/2, (north-south)/2, wt

def axes(w,nlon):
    return np.fft.rfftfreq(w), np.rint(np.fft.fftfreq(nlon)*nlon).astype(int)

def temporal(x,w,starts,taper=True,linear=True):
    """(window, frequency, latitude, longitude); time-only transform, energy normalized."""
    t=np.arange(w)-(w-1)/2
    window=np.hanning(w) if taper else np.ones(w)
    z=[]
    for start in starts:
        v=x[start:start+w].astype(float,copy=True)
        if len(v)!=w: raise ValueError("Truncated window")
        v-=v.mean(0)
        if linear: v-=t[:,None,None]*np.einsum("t,tlx->lx",t,v)[None,:,:]/(t@t)
        v*=window[:,None,None]
        z.append(np.fft.rfft(v,axis=0)/np.sqrt(w*(window@window)))
    z=np.asarray(z,dtype=np.complex64)
    # One-sided time transform with both signed longitude wavenumbers retained.
    z[:,1:(-1 if w%2==0 else None)]*=np.sqrt(2)
    return z

def per_window(z,wt):
    # For cos(k*lambda - omega*t), positive-time-frequency coefficient
    # carries -k. The plus-sign spatial inverse FFT puts it at positive k.
    amp=np.fft.ifft(z,axis=-1)
    return np.einsum("wflk,l->wfk",np.abs(amp)**2,wt,dtype=np.float64)

def smooth_background(s,a,passes=8):
    bg=(s+a)/2
    # k is periodic over FFT bins; reflect the endpoints of the one-sided f axis.
    for _ in range(passes):
        bg=(np.roll(bg,1,axis=1)+2*bg+np.roll(bg,-1,axis=1))/4
        padded=np.pad(bg,((1,1),(0,0)),mode="reflect")
        bg=(padded[:-2]+2*bg+padded[2:])/4
    return np.maximum(bg,np.finfo(float).tiny)

def band_masks(f,k):
    af=f[:,None]; ak=np.abs(k)[None,:]
    speed=np.divide(CIRCUMFERENCE*af/86400,ak,out=np.zeros((len(f),len(k))),where=ak!=0)
    masks={"mjo_box":(ak>=1)&(ak<=3)&(af>=1/90)&(af<=1/30),
           "kelvin_wedge":(ak>=2)&(ak<=14)&(af>=1/20)&(af<=1/2.5)&(speed>=8)&(speed<=30)}
    return {name:(mask&(k[None,:]>0), mask&(k[None,:]<0)) for name,mask in masks.items()}

def describe(p,masks,f,k):
    result={}
    for band,(east,west) in masks.items():
        e=float(p[east].sum()); w=float(p[west].sum())
        where=np.unravel_index(np.argmax(np.where(east,p,-np.inf)),p.shape)
        freq=float(f[where[0]]); wave=int(k[where[1]])
        result[band]=dict(east=e,west=w,ratio=e/w,contrast=(e-w)/(e+w),bins_east=int(east.sum()),
                          peak_k=wave,peak_period=1/freq,peak_speed=CIRCUMFERENCE*freq/(86400*wave))
    return result

def surrogates(z,wt,f,k,n_draws=63,seed=4821):
    """Random cyclic shift of the *windowed* time series at each longitude.
    Same shifts across latitudes and segments; each window's local marginal
    temporal power and north/south covariance stay fixed.
    """
    masks=band_masks(f,k)
    needed=np.logical_or.reduce([e|w for e,w in masks.values()]).any(axis=1)
    reduced=np.ascontiguousarray(z[:,needed])
    masks={k:(a[needed],b[needed]) for k,(a,b) in masks.items()}
    draws={k:[] for k in masks}
    rng=np.random.default_rng(seed)
    for _ in range(n_draws):
        lag=rng.integers(0,int(round(1/f[1])),size=len(k))
        shift=np.exp(-2j*np.pi*f[needed,None]*lag).astype(np.complex64)
        p=per_window(reduced*shift[None,:,None,:],wt).mean(axis=0)
        for name,(a,b) in masks.items(): draws[name].append(float(p[a].sum()/p[b].sum()))
    return {name:np.array(x) for name,x in draws.items()}

def annual_sign_test(annual_ew):
    """Exact sign randomization across calendar years; observations are paired powers."""
    v=np.asarray(annual_ew,dtype=float)
    d=v[:,0]-v[:,1]
    signs=np.array(list(itertools.product((-1,1),repeat=len(d))))
    null=signs@d
    return float(np.mean(null>=d.sum()-1e-9))
