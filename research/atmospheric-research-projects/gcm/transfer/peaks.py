"""Diagnose the fastest mode’s latitude/height, degree tail and phase speed."""
import os
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[x]='1'
from pathlib import Path
import argparse,csv
from concurrent.futures import ProcessPoolExecutor
from sweep import base_at
from tangent import matrix,damping,Block,np,DAY
from run import csvfile

def structures(args):
    source,record=args
    T,L,m=[int(record[k]) for k in ('T','L','m')]
    c,s=base_at(source,T,L);J=matrix(c,s,m);ell=np.arange(m,T+1)
    r=float(record['amplitude_decay_at_ref_per_day']);ref=int(record['reference_degree'])
    J[np.diag_indices(len(J))]-=damping(c,m,ref,r)
    vals,vs=np.linalg.eig(J);i=vals.real.argmax();la=vals[i]
    X=Block(c,m).unpack(vs[:,i])
    sp=np.sum(c.ds[:,None]*(abs(X[c.z,m,m:])**2+abs(X[c.d,m,m:])**2),axis=0)/c._k2[m:]
    sp/=np.sum(sp)
    u,v=c._wind(X);ek=(u*u+v*v).mean(axis=-1)
    en=ek*c.ds[:,None]*c.grid.weights[None,:];en/=en.sum()
    lat=np.rad2deg(c.grid.latitude); U=c.fields(s)['u'][:,:,0]
    cp=(-la.imag/m)*c.grid.radius*np.cos(c.grid.latitude)
    peak=np.unravel_index(np.argmax(ek),ek.shape)
    return dict(T=T,L=L,diffusion=record['diffusion'],peak_m=m,growth_per_day=float(la.real*DAY),
                wavelength_at_39p2N_km=float(2*np.pi*c.grid.radius*np.cos(np.deg2rad(39.2))/m/1000),
                m_over_T=m/T,mean_degree=float(sp@ell),top_20pct_degree_ke=float(sp[ell>.8*T].sum()),
                ke_weighted_abs_lat_deg=float(np.sum(en*abs(lat)[None,:])),
                ke_weighted_sigma=float(np.sum(en*c.sigma[:,None])),
                top_layer_ke_fraction=float(en[0].sum()),bottom_layer_ke_fraction=float(en[-1].sum()),
                max_local_ke_abs_lat_deg=float(abs(lat[peak[1]])),max_local_ke_sigma=float(c.sigma[peak[0]]),
                ke_fraction_abs_u_minus_c_below_2ms=float(en[np.abs(U-cp[None,:])<2].sum()),
                phase_speed_at_39p2N_m_s=float(-la.imag/m*c.grid.radius*np.cos(np.deg2rad(39.2))),
                horizontal_wind_rms_check=float(abs(sp.sum()-1)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'));p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args();p0=a.out/'scan.csv'
    rec=list(csv.DictReader(p0.open(encoding='utf8')))
    keys=sorted(set((int(r['T']),int(r['L']),r['diffusion']) for r in rec))
    winners=[max((r for r in rec if (int(r['T']),int(r['L']),r['diffusion'])==k),key=lambda r:float(r['growth_per_day'])) for k in keys]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows=list(ex.map(structures,[(str(a.source.resolve()),r) for r in winners]))
    csvfile(a.out/'peaks.csv',rows)

if __name__=='__main__':main()
