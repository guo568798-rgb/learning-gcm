"""Generate standalone SVG with embedded scientific rasters. No plotting dependency."""
import base64,struct,zlib
import numpy as np
from model import field,coordinates

INK="#18364a"
def txt(x,y,s,sz=13,anchor="start",bold=False):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{INK}" font-size="{sz}" font-weight="{700 if bold else 400}">{s}</text>'
def ln(x,y,x2,y2,color="#8296a2",width=1,dash=""):
    return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
def img(x,y,w,h,m,limits,colors):
    colors=np.array([tuple(bytes.fromhex(c)) for c in colors]);v=np.linspace(*limits,len(colors))
    a=np.stack([np.interp(m,v,colors[:,i]) for i in range(3)],-1).astype("u1");ny,nx=m.shape
    chunk=lambda k,b:struct.pack(">I",len(b))+k+b+struct.pack(">I",zlib.crc32(k+b)&0xffffffff)
    by=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",nx,ny,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(b"".join(b"\0"+r.tobytes() for r in a),9))+chunk(b"IEND",b"")
    return f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" href="data:image/png;base64,{base64.b64encode(by).decode()}"/>'
def write(path,w,h,items):
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI,Arial,sans-serif"><rect width="100%" height="100%" fill="#f7f9fa"/>'+''.join(items)+'</svg>',encoding="utf-8")

def maps(path,s,K,R,p):
    x=coordinates(p);y=np.linspace(-3,3,91);mask=abs(x)<=13
    xs=x[mask]; xx=lambda j:xs[j]
    full=field(s,y)[:,:,mask];vf=field(K,y)[:,:,mask];rf=field(R,y)[:,:,mask]
    a=float(np.max(np.abs(full[2])));colors=["243d74","689cc0","d2e4ea","faf8ed","e7b37c","ae623f","783b40"]
    items=[txt(34,36,"Stationary tropical heating and the equatorial circulation",26,bold=True),
           txt(35,62,"Symmetric equatorial mass sink in the lower-layer convention   /   color = geopotential anomaly, common scale",14)]
    for j,(m,label) in enumerate([(full,"A. Full steady response"),(vf,"B. Kelvin projection"),(rf,"C. Lowest symmetric Rossby projection")]):
        ytop=106+166*j;x0=73;w=700;h=115
        xpos=lambda z:x0+(z-xs[0]+(xs[1]-xs[0])/2)/(xs[-1]-xs[0]+xs[1]-xs[0])*w
        ypos=lambda z:ytop+(3-z)/6*h
        items.extend([txt(x0,ytop-8,label,15,bold=True),img(x0,ytop,w,h,m[2][::-1],(-a,a),colors),
                      ln(x0,ypos(0),x0+w,ypos(0),"#7d8b97",.7,"3 3"),
                      f'<ellipse cx="{xpos(0)}" cy="{ypos(p.y0)}" rx="{p.sx*w/(xs[-1]-xs[0]+xs[1]-xs[0])}" ry="{p.sy*h/6}" fill="none" stroke="#7b6a59" stroke-width="1.2" stroke-dasharray="4 3"/>'])
        for i in (-2,0,2):items.append(txt(x0-7,ypos(i)+4,str(i),11,"end"))
        for i in (-12,-8,-4,0,4,8,12):items.append(txt(xpos(i),ytop+h+15,str(i),11,"middle"))
        # Common velocity arrow scaling. Arrowheads remain distinct over light shading.
        ref=np.max(np.hypot(full[0],full[1]));unit=20/ref
        for il in range(3,len(xs),6):
            for it in range(9,len(y),15):
                dx=m[0,it,il]*unit;dy=-m[1,it,il]*unit
                length=np.hypot(dx,dy)
                if length<1.0:continue
                xb=xpos(xs[il]);yb=ypos(y[it]);ex=xb+dx;ey=yb+dy
                items.append(ln(xb,yb,ex,ey,INK,.90));scl=min(2.6,length*.37)
                for sign in [-1,1]:
                    items.append(ln(ex,ey,ex-scl*(dx+sign*.65*dy)/length,ey-scl*(dy-sign*.65*dx)/length,INK,.88))
    items += [txt(795,146,"Lower pressure",13,bold=True),txt(795,166,"is shaded blue.",13),
            txt(795,205,"Arrows show",13),txt(795,224,"horizontal flow.",13),
            txt(795,310,"Dashes mark",13),txt(795,328,"one source width",13),txt(795,346,"in x and y.",13),
            txt(795,458,"Axes use the",13),txt(795,476,"equatorial length",13),txt(795,494,"scale.",13),
            img(73,592,200,12,np.linspace(-a,a,200)[None,:],(-a,a),colors),
            txt(73,625,f"−{a:.3f}",12),txt(173,625,"0",12,"middle"),txt(273,625,f"+{a:.3f}",12,"end"),
            txt(296,603,"Nondimensional geopotential. Both x and y axes are in deformation lengths.",13)]
    write(path,953,641,items)

def switches(path,x,t,profiles,rows):
    colors=["fbf8ec","d5e5ce","83c0ac","41979d","315d86","32254d"]
    show=(x>=-18)&(x<=18)
    items=[txt(31,37,"What moves when the source is switched off?",27,bold=True),
           txt(31,65,"Formerly steady modal energy after t = 0   /   uniform damping removed for shape comparison",15)]
    for j,(mat,name) in enumerate(zip(profiles,["Kelvin","Rossby_n1"])):
        x0=67+450*j;y0=110;w=385;h=241
        xx=lambda v:x0+(v-x[show].min()+(x[1]-x[0])/2)/(x[show].max()-x[show].min()+x[1]-x[0])*w
        yy=lambda v:y0+v/12*h
        items+=[txt(x0,y0-13,"Kelvin mode" if j==0 else "First symmetric Rossby mode",17,bold=True),
                img(x0,y0,w,h,mat[:,show],(0,1),colors)]
        r=[a for a in rows if a["mode"]==name]
        pts=" ".join(f"{xx(z['center']):.1f},{yy(z['t']):.1f}" for z in r)
        items.append(f'<polyline points="{pts}" fill="none" stroke="#efaf59" stroke-width="2" stroke-dasharray="4 3"/>')
        for d in (-16,-8,0,8,16):items.append(txt(xx(d),y0+h+19,str(d),12,"middle"))
        for d in (0,3,6,9,12):items.append(txt(x0-7,yy(d)+3,str(d),11,"end"))
        items.append(txt(x0+w/2,y0+h+41,"Zonal distance in deformation lengths",13,"middle"))
    items += [txt(33,429,"Time increases downward in equatorial time units. Gold dashes follow the circular energy centroid.",14),
              txt(33,454,"Absolute modal energy decays as exp(−2rt). Each panel is normalized by its own maximum.",14)]
    write(path,958,478,items)
