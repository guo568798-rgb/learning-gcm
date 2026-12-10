"""Independent physical-space shallow-water solver; uses no Hermite functions in integration."""
import numpy as np
from model import Params,coordinates,field,steady

def integrate_grid(p,ny=80,half=7.,tfinal=65.,dt=.068):
    """u,h at y cell centers; v at y faces, zero meridional flow at outer walls."""
    x=coordinates(p);dx=p.length/p.nx;dy=2*half/ny
    yf=np.linspace(-half,half,ny+1);yc=(yf[1:]+yf[:-1])/2
    gx=sum(np.exp(-.5*((x+j*p.length)/p.sx)**2) for j in [-1,0,1]);gx/=gx.sum()*dx
    gy=np.exp(-.5*((yc-p.y0)/p.sy)**2)/(np.sqrt(2*np.pi)*p.sy)
    source=-p.strength*gy[:,None]*gx[None,:]
    # Extra padded row for convenience. u,h use [:ny], v uses all rows.
    q=np.zeros((3,ny+1,p.nx))
    def rhs(q):
        u,v,h=q[0,:ny],q[1],q[2,:ny]
        z=np.zeros_like(q)
        yv=p.beta_factor*yf[:,None]*v
        z[0,:ny]=.5*(yv[1:]+yv[:-1])-(np.roll(h,-1,1)-np.roll(h,1,1))/(2*dx)-p.r*u
        z[1,1:-1]=-p.beta_factor*yf[1:-1,None]*(u[:-1]+u[1:])/2-(h[1:]-h[:-1])/dy-p.r*v[1:-1]
        z[2,:ny]=-(np.roll(u,-1,1)-np.roll(u,1,1))/(2*dx)-(v[1:]-v[:-1])/dy-p.eps*h+source
        return z
    n=int(np.ceil(tfinal/dt));dt=tfinal/n
    for _ in range(n):
        a=rhs(q);b=rhs(q+dt*a/2);c=rhs(q+dt*b/2);d=rhs(q+dt*c)
        q+=dt*(a+2*b+2*c+d)/6
    return yc,yf,q

def check(p,ny=80,tfinal=65.,dt=.068):
    y,z,q=integrate_grid(p,ny=ny,tfinal=tfinal,dt=dt)
    s,_,_=steady(p);cc=field(s,y);ff=field(s,z);errs=[]
    for i in range(3):
        obs=q[i] if i==1 else q[i,:ny]
        ref=ff[i] if i==1 else cc[i]
        errs.append(float(np.linalg.norm(obs-ref)/np.linalg.norm(ref)))
    return dict(nx=p.nx,ny=ny,tfinal=tfinal,r=p.r,eps=p.eps,sy=p.sy,y0=p.y0,
                relative_u=errs[0],relative_v=errs[1],relative_h=errs[2])
