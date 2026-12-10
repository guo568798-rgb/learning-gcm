"""Predict the filtered two-time-level step separately from nonlinear integrations."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse
import numpy as np
from jet import background,Block,linear_matrix,DAY
from upstream import core_class
from run import csvfile

def verify(source,output):
    c=core_class(source)(16,5,filter_strength=.06,dissipation_days=np.inf)
    s,_=background(c,55)
    block=Block(c,5); J=linear_matrix(c,s,block); I=np.eye(block.n)
    vals,vec=np.linalg.eig(J)
    j=int(np.argmax(vals.real)); la=vals[j]; x=vec[:,j]
    W=np.column_stack([block.pack(c._matvec(c._waves,block.unpack(e))) for e in I])
    rec=[]
    for alpha in (.0,.06):
        for dt in (3600,1800,900,450):
            B=np.linalg.solve(I-dt*W,2*dt*(J-W))
            C=np.linalg.solve(I-dt*W,I+dt*W)
            A=np.block([[B,C],[(1-alpha)*I+.5*alpha*B,.5*alpha*(I+C)]])
            mu,V=np.linalg.eig(A)
            target=np.exp(la*dt)
            # The two hemisphere parity branches are close. Use the right
            # eigenvector overlap to disambiguate modes near the prediction.
            near=np.argsort(abs(mu-target))[:4]
            sim=np.abs(x.conj()@V[:block.n,near])/np.linalg.norm(V[:block.n,near],axis=0)/np.linalg.norm(x)
            pick=int(np.argmax(sim)); i=near[pick]
            le=np.log(mu[i])/dt
            rec.append({'dt_s':dt,'asselin_filter':alpha,'continuous_growth_d-1':float(la.real*DAY),
                        'discrete_growth_d-1':float(le.real*DAY),'growth_difference_d-1':float((le-la).real*DAY),
                        'continuous_frequency_rad_d':float(la.imag*DAY),'discrete_frequency_rad_d':float(le.imag*DAY),
                        'mode_overlap':float(sim[pick]),'branch_amplification_modulus':float(abs(mu[i]))})
    csvfile(output,rec)
    return rec

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results')/'time_step_spectrum.csv')
    a=p.parse_args()
    for r in verify(a.source,a.out): print(r)
