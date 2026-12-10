"""Finite-time optimals of the verified original GCM tangent, under a dry energy metric."""
import os
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[_v]='1'
import sys
from pathlib import Path
import numpy as np
PARENT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PARENT/'gcm'));sys.path.insert(0,str(PARENT/'gcm'/'transfer'))
from upstream import core_class,COMMIT
from jet import Block,background,DAY,average
from tangent import matrix

def make_case(source,T,L,m,U):
    c=core_class(source)(T,L,dissipation_days=np.inf,filter_strength=.06)
    if U=='isothermal':
        s=c.from_fields(0.,0.,270.,0.,1e5)
    else:
        s,_=background(c,float(U))
    bl=Block(c,m)
    return c,s,bl,matrix(c,s,m)

def weights(c,b,Tr=300.,thermal=1.,pressure=1.):
    """sqrt of x* E x in the block's native scaled spectral variables."""
    if min(Tr,thermal,pressure)<=0:raise ValueError('weights must be positive')
    l2=c._k2[b.m:]
    wind=c.ds[:,None]/l2[None,:]
    temp=np.broadcast_to((thermal*c.cp/Tr)*c.ds[:,None],wind.shape)
    mass=np.full((1,b.width),pressure*c.rd*Tr)
    return np.sqrt(np.vstack((wind,wind,temp,mass))).reshape(-1)*np.repeat(b.scales,b.width)

def whiten(A,w):return w[:,None]*A/w[None,:]

def expm(A):
    """Complex Padé [13/13] with scaling/squaring; check semigroup separately."""
    a=np.linalg.norm(A,1);n=A.shape[0];I=np.eye(n,dtype=complex)
    if a==0:return I
    s=max(0,int(np.ceil(np.log2(a/5.371920351148152))))
    A=A/2**s; A2=A@A;A4=A2@A2;A6=A4@A2
    b=(64764752532480000.,32382376266240000.,7771770303897600.,1187353796428800.,129060195264000.,10559470521600.,670442572800.,33522128640.,1323241920.,40840800.,960960.,16380.,182.,1.)
    u=A@(A6@(b[13]*A6+b[11]*A4+b[9]*A2)+b[7]*A6+b[5]*A4+b[3]*A2+b[1]*I)
    v=A6@(b[12]*A6+b[10]*A4+b[8]*A2)+b[6]*A6+b[4]*A4+b[2]*A2+b[0]*I
    R=np.linalg.solve(v-u,v+u)
    for i in range(s):R=R@R
    return R

def discrete(c,b,J,dt,steps):
    n=b.n;I=np.eye(n,dtype=complex)
    W=np.column_stack([b.pack(c._matvec(c._waves,b.unpack(e))) for e in I])
    X=J-W;a=c.filter_strength
    half=np.linalg.solve(I-dt*W/4,I+dt*W/4+dt*X/2)
    first=np.linalg.solve(I-dt*W/2,I+dt*W/2+dt*X@half)
    B=np.linalg.solve(I-dt*W,2*dt*X);C=np.linalg.solve(I-dt*W,I+dt*W)
    A=np.block([[B,C],[(1-a)*I+.5*a*B,.5*a*(I+C)]])
    if steps<1 or int(steps)!=steps:raise ValueError('an integer positive number of steps is required')
    return (np.linalg.matrix_power(A,int(steps)-1)@np.vstack((first,I)))[:n]

def top(P,w):
    K=whiten(P,w);U,S,Vh=np.linalg.svd(K,full_matrices=False)
    v=Vh[0].conj();v*=np.exp(-1j*np.angle(v[np.argmax(abs(v))]))
    x=v/w; y=P@x
    return float(S[0]**2),x,y,float(S[1]**2)

def fractions(b,x,w):
    f=(abs(x*w)**2).reshape(-1,b.width).sum(axis=1);L=b.core.levels
    return [float(f[:2*L].sum()/f.sum()),float(f[2*L:3*L].sum()/f.sum()),float(f[-1]/f.sum())]

def physical_norm(c,s,Tr=300.,thermal=1.,pressure=1.):
    u,v=c._wind(s);t=c._synthesize(s[c.t]);p=c._synthesize(s[-1])
    return float(np.sum(c.ds*average(c,u*u+v*v+thermal*c.cp/Tr*t*t))+pressure*c.rd*Tr*average(c,p*p))
