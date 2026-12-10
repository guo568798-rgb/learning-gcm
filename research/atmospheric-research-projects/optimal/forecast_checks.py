"""Compare an adjoint gradient and longitude-translation symmetry to nonlinear integrations."""
from optimal import *
import argparse,json

def verify(source):
    c,s,b,J=make_case(source,12,5,2,'15');w=weights(c,b)
    hours=6;dt=180;N=hours*3600//dt;P=discrete(c,b,J,dt,N)
    rng=np.random.default_rng(2718)
    def draw():
        v=rng.normal(size=b.n)+1j*rng.normal(size=b.n)
        return v/np.linalg.norm(v)/w
    x=draw();h=.3*x+draw();h/=np.linalg.norm(w*h)
    # Real derivative of half the forecast dry energy in direction h.
    grad=(P.conj().T@(w*w*(P@x)))/(w*w)
    predicted=float(np.vdot(w*grad,w*h).real)
    A=.002;ds=.01
    dir1=b.unpack(x+ds*h)
    dphi=3*(2*np.pi/c.grid.nlon);rot=np.exp(1j*np.arange(c.grid.truncation+1)*dphi)[:,None]
    states=[s.copy(),s+A*dir1,s+A*b.unpack(x-ds*h),s+A*dir1*rot]
    old=[None]*len(states)
    for k in range(N):
        for i in range(len(states)):states[i],old[i]=c.step(states[i],old[i],dt)
    q=[(v-states[0])/A for v in states[1:]]
    actual=(physical_norm(c,q[0])-physical_norm(c,q[1]))/(4*ds)
    symmetry=np.sqrt(physical_norm(c,q[2]-q[0]*rot)/physical_norm(c,q[0]))
    return dict(T=12,L=5,m=2,U=15,hours=hours,dt_s=dt,seed_amplitude=A,direction_step=ds,
                adjoint_gradient_prediction=predicted,nonlinear_cost_directional_derivative=actual,
                relative_gradient_error=abs(actual-predicted)/abs(predicted),longitude_gridpoint_shift=3,
                translated_full_nonlinear_state_relative_error=float(symmetry))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results')/'forecast_checks.json');a=p.parse_args()
    result=verify(a.source.resolve());a.out.write_text(json.dumps(result,indent=2)+'\n');print(result)
