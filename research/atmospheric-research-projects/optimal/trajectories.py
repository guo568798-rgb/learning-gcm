"""Follow fixed initial errors through time. The 12-hour optimal is never reselected."""
from optimal import *
import argparse
from run import csvfile

def work(root,U,m):
    c,s,b,J=make_case(root,12,5,m,U);w=weights(c,b);K=whiten(J,w)
    time=expm(K*10800);P12=np.linalg.matrix_power(time,4)
    _,_,H=np.linalg.svd(P12,full_matrices=False)
    v=H[0].conj();ev,V=np.linalg.eig(K);j=ev.real.argmax();mvec=V[:,j]/np.linalg.norm(V[:,j])
    rng=np.random.default_rng(761);ra=rng.normal(size=(b.n,256))+1j*rng.normal(size=(b.n,256));ra/=np.linalg.norm(ra,axis=0)
    B=np.column_stack((v,mvec,ra));rows=[]
    for n in range(41):
        e=(abs(B)**2).sum(axis=0)
        f=fractions(b,B[:,0]/w,w)
        rows.append(dict(T=12,L=5,m=m,background=U,hours=n*3,held_12h_optimal_energy_gain=float(e[0]),
                         fastest_eigenmode_energy_gain=float(e[1]),random_p10_gain=float(np.quantile(e[2:],.1)),
                         random_median_gain=float(np.median(e[2:])),random_p90_gain=float(np.quantile(e[2:],.9)),
                         optimal_KE_fraction=f[0],optimal_T_fraction=f[1],optimal_ps_fraction=f[2]))
        B=time@B
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results')/'trajectories.csv');a=p.parse_args()
    csvfile(a.out,[r for U,m in [('0',2),('15',2),('55',5)] for r in work(a.source.resolve(),U,m)])
