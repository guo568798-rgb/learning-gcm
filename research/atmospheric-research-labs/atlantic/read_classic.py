"""A small read-only CDF-1 loader for the bundled teaching dataset.

Alternatively: use scipy.io.netcdf_file(path, mmap=False) or netCDF4.Dataset.
Only simple fixed-width network-byte-order variables from CDF-1 are supported.
"""
import struct
from pathlib import Path
import numpy as np

DTYPE={1:">i1",2:"S1",3:">i2",4:">i4",5:">f4",6:">f8"}

def read_nc(path):
    buf=Path(path).read_bytes()
    if buf[:4]!=b"CDF\x01": raise ValueError("Expected NetCDF classic version 1")
    pos=4
    def u32():
        nonlocal pos
        x=struct.unpack_from(">I",buf,pos)[0];pos+=4
        return x
    def raw(n):
        nonlocal pos
        v=buf[pos:pos+n];pos+=(n+3)//4*4
        return v
    def name():return raw(u32()).decode("ascii")
    def count(tag):
        t,n=u32(),u32()
        if (t,n)==(0,0):return 0
        if t!=tag:raise ValueError("Invalid NetCDF header")
        return n
    def attrs():
        a={}
        for _ in range(count(12)):
            key,typ,n=name(),u32(),u32()
            dt=np.dtype(DTYPE[typ]);bb=raw(n*dt.itemsize)
            a[key]=bb.decode("ascii") if typ==2 else np.frombuffer(bb,dtype=dt).copy()
        return a
    nrec=u32()
    dims=[(name(),u32()) for _ in range(count(10))]
    global_attrs=attrs(); meta={}
    for _ in range(count(11)):
        k=name();ids=[u32() for _ in range(u32())];a=attrs()
        dt=np.dtype(DTYPE[u32()]);vsize,offset=u32(),u32()
        meta[k]=(tuple(dims[i][1] for i in ids),a,dt,vsize,offset)
    record_size=sum(vsize for shape,_,_,vsize,_ in meta.values() if shape and shape[0]==0)
    data={};attributes={}
    for k,(shape,attributes[k],dt,_,offset) in meta.items():
        if shape and shape[0]==0:
            m=int(np.prod(shape[1:]))
            data[k]=np.stack([np.frombuffer(buf,dtype=dt,count=m,offset=offset+i*record_size).reshape(shape[1:]) for i in range(nrec)])
        else:
            data[k]=np.frombuffer(buf,dtype=dt,count=int(np.prod(shape)),offset=offset).reshape(shape).copy()
    return data, attributes, global_attrs

if __name__=="__main__":
    data,attrs,g=read_nc(Path(__file__).resolve().parent/"data/hgt_djf.nc")
    for k,v in data.items():
        print(k,v.shape,v.min(),v.max(),attrs[k])
