"""Local Eady scaling using the same sigma-layer thickness, stratification and wind."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import argparse
from tangent import np,DAY
from sweep import base_at
from run import csvfile

def estimates(source):
    out=[]
    lat=np.arcsin(np.sqrt(.4))
    for L in (5,9,17):
        c,s=base_at(str(source),32,L)
        f=c.fields(s)
        def at_jet(x):
            return np.array([np.interp(lat,c.grid.latitude,level[:,0]) for level in x])
        T=at_jet(f['temperature']);U=at_jet(f['u'])
        Phi=c.rd*c._hydro@T
        z=Phi/c.gravity;theta=T*c.sigma**(-c.rd/c.cp)
        def interp(a,x): return float(np.interp(np.log(x),np.log(c.sigma),a))
        fc=2*c.grid.rotation*np.sin(lat)
        for top,bottom in ((.3,.9),(.4,.8),(.3,.7)):
            H=interp(z,top)-interp(z,bottom)
            dU=interp(U,top)-interp(U,bottom)
            N=np.sqrt(c.gravity*(interp(np.log(theta),top)-interp(np.log(theta),bottom))/H)
            Ld=N*H/fc;wv=2*np.pi/1.61*Ld
            growth=.31*fc*abs(dU)/(H*N)*DAY
            out.append(dict(T=32,L=L,latitude_deg=np.rad2deg(lat),sigma_top=top,sigma_bottom=bottom,
                            H_m=H,N_s_inv=N,deltaU_m_s=dU,f_s_inv=fc,deformation_radius_km=Ld/1000,
                            Eady_wavelength_km=wv/1000,Eady_equivalent_zonal_m=2*np.pi*c.grid.radius*np.cos(lat)/wv,
                            Eady_growth_d_inv=growth))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results')/'eady.csv')
    a=p.parse_args();csvfile(a.out,estimates(a.source.resolve()))
