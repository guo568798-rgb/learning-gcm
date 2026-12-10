"""Self-contained SVG figures with exact data raster cells. NumPy and stdlib only."""
import base64
import struct
import zlib
import numpy as np
from spectra import CIRCUMFERENCE

INK="#173144"; BLACK="#123047"
def raster(arr,limits,colors):
    anchors=np.linspace(limits[0],limits[1],len(colors))
    matrix=np.array([tuple(bytes.fromhex(c)) for c in colors])
    rgb=np.stack([np.interp(arr,anchors,matrix[:,j]) for j in range(3)],axis=-1).astype("u1")
    h,w=rgb.shape[:2]
    def chunk(kind,data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data)&0xffffffff)
    img=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(b"".join(b"\0"+row.tobytes() for row in rgb),9))+chunk(b"IEND",b"")
    return base64.b64encode(img).decode()
def txt(x,y,s,size=13,anchor="start",bold=False):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{INK}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}">{s}</text>'
def line(x1,y1,x2,y2,c="#536977",width=1,dash=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
def pic(x,y,w,h,arr,limits,colors):
    d=raster(arr,limits,colors)
    return f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" image-rendering="pixelated" href="data:image/png;base64,{d}"/>'
def svg(path,w,h,items,title):
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Segoe UI,Arial,sans-serif"><title>{title}</title><rect width="100%" height="100%" fill="#f6f8fa"/>'+''.join(items)+'</svg>',encoding="utf-8")
def spectrum_plot(path,p,a,bg,f,k):
    ks=np.arange(-15,16); idx=np.array([np.flatnonzero(k==v)[0] for v in ks])
    freq=np.flatnonzero((f>0)&(f<=0.40)); lo=f[freq[0]]-f[1]/2; hi=f[freq[-1]]+f[1]/2
    colors=["192957","49a5bc","f6f5dd","ed9867","8a2047"]
    items=[txt(34,38,"Tropical convection in wavenumber–frequency space",27,bold=True),txt(35,66,"NOAA daily OLR   /   2000–2004   /   15°S–15°N   /   128-day Hann windows",15)]
    for j,(mat,title) in enumerate([(p,"Equatorially symmetric"),(a,"Equatorially antisymmetric")]):
        x0=75+475*j; y0=116; w=395; h=264
        items.extend([txt(x0,y0-14,title,17,bold=True),pic(x0,y0,w,h,(mat/bg)[np.ix_(freq,idx)][::-1],(0,2),colors)])
        xpos=lambda kv:x0+(kv+15.5)/31*w
        ypos=lambda fv:y0+(hi-fv)/(hi-lo)*h
        items.append(line(xpos(0),y0,xpos(0),y0+h,"#48585e",1,"3 3"))
        for kv in [-15,-10,-5,0,5,10,15]: items.append(txt(xpos(kv),y0+h+20,str(kv),12,"middle"))
        for fv in [.05,.10,.15,.20,.25,.30,.35,.40]:
            if fv<=hi: items.append(txt(x0-6,ypos(fv)+4,f"{fv:.2f}",11,"end"))
        items.append(txt(x0+w/2,y0+h+42,"West  ←  zonal wavenumber  →  East",13,"middle"))
        if j==0:
            for speed in (8,30):
                ka=max(2,CIRCUMFERENCE*(1/20)/(86400*speed))
                kb=min(14,CIRCUMFERENCE*min(.4,hi)/(86400*speed))
                if kb>ka: items.append(line(xpos(ka),ypos(speed*ka*86400/CIRCUMFERENCE),xpos(kb),ypos(speed*kb*86400/CIRCUMFERENCE),BLACK,1.2,"4 3"))
            for a1,b1,a2,b2 in [(1,1/90,3,1/90),(3,1/90,3,1/30),(3,1/30,1,1/30),(1,1/30,1,1/90)]:
                items.append(line(xpos(a1),ypos(b1),xpos(a2),ypos(b2),BLACK,1.5))
    items += [txt(35,453,"Frequency in cycles/day. Dashes show 8 and 30 m/s; box marks 30–90 days at k = 1–3.",13),
              pic(36,471,239,12,np.linspace(0,2,256)[None,:],(0,2),colors),txt(36,503,"0",12),txt(154,503,"1",12,"middle"),txt(277,503,"≥2",12,"end"),txt(292,482,"Power / smoothed background",13)]
    svg(path,1000,518,items,"Power divided by smoothed parity-mean background")

def filter_east(field,band_masks,which):
    nt,nlon=field.shape
    f=np.fft.rfftfreq(nt); k=np.rint(np.fft.fftfreq(nlon)*nlon).astype(int)
    east,_=band_masks(f,k)[which]
    return np.fft.irfft(np.fft.fft(np.fft.ifft(np.fft.rfft(field,axis=0),axis=1)*east,axis=1),n=nt,axis=0)

def hov_plot(path,dates,lon,field,band_masks):
    view=(dates>=np.datetime64("2002-01-01"))&(dates<np.datetime64("2002-07-01"))
    date=dates[view]; colors=["40336e","7a93c3","fbf7ed","64ab9e","005c54"]
    items=[txt(34,38,"Where and when did the filtered convection travel?",26,bold=True),txt(35,67,"1 January–30 June 2002   /   latitude-weighted 15°S–15°N mean   /   daily NOAA OLR anomalies",15)]
    for j,(mat,title,limit) in enumerate([(field,"Unfiltered anomaly",35),(filter_east(field,band_masks,"mjo_box"),"Eastward MJO band",15),(filter_east(field,band_masks,"kelvin_wedge"),"Eastward Kelvin band",15)]):
        x=66+302*j;y=113;w=256;h=275
        items += [txt(x,y-13,title,17,bold=True),pic(x,y,w,h,mat[view],(-limit,limit),colors)]
        for degree in (0,90,180,270): items.append(txt(x+w*degree/360,y+h+19,str(degree)+"°",12))
        if not j:
            for d in np.arange(np.datetime64("2002-01"),np.datetime64("2002-07"),np.timedelta64(1,"M")):
                dd=d.astype("datetime64[D]")
                items.append(txt(x-6,y+h*int((dd-date[0]).astype(int))/len(date)+7,str(d)[5:],12,"end"))
        items += [pic(x,424,95,10,np.linspace(-limit,limit,128)[None,:],(-limit,limit),colors),txt(x,456,f"−{limit}",12),txt(x+95,456,f"+{limit}",12,"end")]
    items += [txt(35,487,"East longitude increases to the right. Time advances downward. Colors denote OLR anomaly in W/m².",13),
              txt(35,510,"Reduced OLR is consistent with colder cloud tops. Propagation of a filtered feature is partly imposed by the filter.",13)]
    svg(path,970,532,items,"Observed OLR anomalies and two directional filter reconstructions")
