"""Independently reconstruct every observed primary score with scalar interpolation."""
from pathlib import Path
import csv
import numpy as np
from run_dispersion import HERE,load_data,yearly_powers
from ridge import CIRC,SPEEDS,FIXED

def main():
    x,lat,lon,t=load_data(HERE.parent/"data"/"olr.npz")
    pp=yearly_powers(x,t,lat,128); f=np.arange(1,65)/128
    result=np.empty((5,2,len(SPEEDS)))
    for y in range(5):
        for side,sgn in enumerate((1,-1)):
            for j,c in enumerate(SPEEDS):
                score=[]
                for k in range(3,8):
                    freq=k*c*86400/CIRC
                    loc=np.log(freq)+np.array([-.22,0,.22])
                    u,v,w=np.interp(loc,np.log(f),np.log(pp[y,1:,sgn*k]))
                    score.append(v-(u+w)/2)
                result[y,side,j]=np.mean(score)
    rows=[r for r in csv.DictReader((HERE/"outputs"/"folds.csv").open(encoding="utf-8")) if r["case"]=="main"]
    err=[]
    for y,row in enumerate(rows):
        train=np.delete(np.arange(5),y)
        c=int(np.argmax(result[train,0].mean(0)))
        assert int(row["test_year"])==2000+y and abs(float(row["c"])-SPEEDS[c])<1e-9
        for key,val in [("east",result[y,0,c]),("west",result[y,1,c]),("fixed_east",result[y,0,np.flatnonzero(SPEEDS==FIXED)[0]])]:
            err.append(abs(float(row[key])-val))
    assert len(rows)==5 and max(err)<1e-10
    print(f"Independently recovered 5 train selections and 15 held scores; max absolute difference {max(err):.3e}")

if __name__=="__main__":main()
