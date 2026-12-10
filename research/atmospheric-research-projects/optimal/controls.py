"""Constrain initial-error geometry and test a case with a known conserved norm."""
from optimal import *
import argparse
from run import csvfile
from concurrent.futures import ProcessPoolExecutor

def restricted(args):
    root,U,m=args;c,s,b,J=make_case(root,12,5,m,U);w=weights(c,b)
    K=whiten(J,w);ev,V=np.linalg.eig(K);I=np.eye(b.n)
    L=c.levels;W=b.width;limits=[('all',I),('wind_only',I[:,:2*L*W]),('T_only',I[:,2*L*W:3*L*W]),
                             ('ps_only',I[:,3*L*W:])]
    for period in (24,48):
        select=np.abs(ev.imag)<=2*np.pi/(period*3600)
        Uv,sv,_=np.linalg.svd(V[:,select],full_matrices=False)
        q=Uv[:,sv>sv[0]*1e-9]
        limits.append((f'eigenperiod_ge_{period}h',q))
    out=[]
    for h in (6,12,24):
        P=expm(K*h*3600)
        for name,Q in limits:
            G=np.linalg.svd(P@Q,compute_uv=False)[0]**2
            out.append(dict(T=12,L=5,m=m,background=U,hours=h,initial_subspace=name,
                            dimension=Q.shape[1],optimized_energy_gain=float(G)))
    return out

def known_control(source):
    # L=1: div_t = k² Rd[ln(2) T' + T0 P'], T'_t = -kappa T0 div,
    # P'_t = -div. Coriolis leaves integrated wind KE unchanged.
    # W_T=cp ln(2)/T0 and W_P=Rd T0 cancel both exchange terms.
    c,s,b,J=make_case(source,12,1,2,'isothermal')
    out=[]
    for name,Tr,th in [('operational',300.,1.),('one_layer_invariant',270.,float(np.log(2)))]:
        w=weights(c,b,Tr,thermal=th);K=whiten(J,w)
        skew=np.linalg.norm(K+K.conj().T)/np.linalg.norm(K)
        for h in (3,6,12,24,48):
            P=expm(K*h*3600);sing=np.linalg.svd(P,compute_uv=False)
            out.append(dict(metric=name,hours=h,Tr_K=Tr,T_multiplier=th,relative_skew_defect=float(skew),
                           max_energy_gain=float(sing[0]**2),min_energy_gain=float(sing[-1]**2),
                           unitary_defect=float(np.linalg.norm(P.conj().T@P-np.eye(b.n),ord=2))))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'));p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args();root=str(a.source.resolve());a.out.mkdir(exist_ok=True,parents=True)
    csvfile(a.out/'conserved_control.csv',known_control(root))
    cases=[('0',2),('5',2),('15',2),('55',2),('0',5),('15',5),('55',5)]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows=[r for case in ex.map(restricted,[(root,u,m) for u,m in cases]) for r in case]
    csvfile(a.out/'subspaces.csv',rows)
