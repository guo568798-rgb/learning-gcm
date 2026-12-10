"""Validate continuous-optimal seeds with the original nonlinear leapfrog core."""
from optimal import *
from run import csvfile
from concurrent.futures import ProcessPoolExecutor
import argparse

def one(inp):
    root,out,U,m,dt=inp
    c,s,b,J=make_case(root,12,5,m,U); w=weights(c,b)
    seedfile=Path(out)/f'seed_T12_L5_m{m}_U{U}_12h.npz'
    with np.load(seedfile) as source:v=source['optimal_scaled']
    seed=b.unpack(v)
    eps=(.002,.05)
    states=[s.copy()]+[s+sign*A*seed for A in eps for sign in (1,-1)];prev=[None]*len(states)
    P=discrete(c,b,J,dt,43200//dt);Pc=expm(J*43200)
    disc_best=top(P,w)[0];disc_pred=P@v;continuous=Pc@v
    cont_gain=float(np.linalg.norm(w*continuous)**2);dis_gain=float(np.linalg.norm(w*disc_pred)**2)
    result=[]
    for step in range(43200//dt+1):
        if step*dt%10800==0:
            hour=step*dt/3600
            for i,A in enumerate(eps):
                plus=states[1+2*i]-states[0];minus=states[2+2*i]-states[0]
                cent=(plus-minus)/(2*A);even=(plus+minus)/(2*A)
                plus_gain=physical_norm(c,plus/A);minus_gain=physical_norm(c,minus/A)
                G=physical_norm(c,cent)
                row=dict(T=12,L=5,m=m,background=U,dt_s=dt,hours=hour,amplitude_m_s_equiv=A,
                         measured_central_energy_gain=G,measured_plus_energy_gain=plus_gain,
                         measured_minus_energy_gain=minus_gain,
                         even_to_odd_amplitude=float(np.sqrt(physical_norm(c,even)/G)),
                         continuous_predicted_energy_gain_12h=cont_gain,
                         discrete_predicted_energy_gain_12h=dis_gain,discrete_reoptimized_gain_12h=disc_best,
                         terminal_discrete_state_relative_error='',terminal_continuous_state_relative_error='')
                if hour==12:
                    row['terminal_discrete_state_relative_error']=np.sqrt(physical_norm(c,cent-b.unpack(disc_pred))/dis_gain)
                    row['terminal_continuous_state_relative_error']=np.sqrt(physical_norm(c,cent-b.unpack(continuous))/cont_gain)
                result.append(row)
        if step<43200//dt:
            for j in range(len(states)):states[j],prev[j]=c.step(states[j],prev[j],dt)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'));p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args();tasks=[(str(a.source.resolve()),str(a.out.resolve()),u,m,dt) for u,m in [('0',2),('15',2),('55',5)] for dt in (120,300)]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for r in ex.map(one,tasks):
            rows.extend(r);print(r[-1]['background'],r[-1]['dt_s'],r[-1]['terminal_discrete_state_relative_error'],flush=True)
    csvfile(a.out/'nonlinear.csv',rows)
