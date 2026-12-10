"""Try to falsify a coarse eigenmode by testing it in a finer wind tendency."""
import os
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[x]='1'
from pathlib import Path
import argparse,csv
from concurrent.futures import ProcessPoolExecutor
from sweep import base_at
from tangent import np,Block,DAY,matrix,damping
from run import csvfile

def transfer(args):
    src,r=args;T,L,m=[int(r[k]) for k in ('T','L','peak_m')]
    if r['diffusion']=='inviscid': rate=0.
    elif r['diffusion']=='fixed_1': rate=1.
    else: raise ValueError(r['diffusion'])
    H=min(2*T,T+24)
    c,s=base_at(src,T,L); b=Block(c,m);J=matrix(c,s,m)
    J[np.diag_indices(len(J))]-=damping(c,m,20,rate)
    vals,v=np.linalg.eig(J);k=vals.real.argmax();la=vals[k]
    f,sf=base_at(src,H,L);bf=Block(f,m)
    VI=np.zeros((3*L+1,bf.width),complex)
    VI[:,:b.width]=v[:,k].reshape(-1,b.width);y=VI.reshape(-1)
    dt=matrix(f,sf,m,y[:,None])[:,0]-damping(f,m,20,rate)*y
    E=bf.unpack(dt-la*y); V=bf.unpack(y)
    def wind2(X,start):
        return np.sum(f.ds[:,None]*(abs(X[f.z,m,start:])**2+abs(X[f.d,m,start:])**2)/f._k2[start:])
    norm=float(np.sqrt(wind2(V,m)))
    res=float(np.sqrt(wind2(E,m)));tail=float(np.sqrt(wind2(E,T+1)))
    return dict(T_from=T,T_test=H,L=L,m=m,diffusion=r['diffusion'],growth_per_day=float(la.real*DAY),
                wind_relative_eigen_residual=res/(abs(la)*norm),
                wind_residual_acceleration_per_day=res/norm*DAY,
                new_degree_acceleration_per_day=tail/norm*DAY,
                residual_wind_squared_share_in_new_degrees=min(1.,(tail/res)**2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--jobs',type=int,default=2);p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    a=p.parse_args()
    rows=list(csv.DictReader((a.out/'peaks.csv').open(encoding='utf8')))
    run=[(str(a.source.resolve()),r) for r in rows if r['diffusion'] in ('inviscid','fixed_1')]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:result=list(ex.map(transfer,run))
    csvfile(a.out/'prolongation.csv',result)
