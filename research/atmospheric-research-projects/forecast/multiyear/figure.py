"""Plot the external-year comparison and the uncertainty of annual differences."""
from annual import OUT,read
from figures import text,line,dot,wrap,BLUE,RED,INK,SUB

def make():
    yr=read(OUT/'year_contrast.csv');ss=read(OUT/'aggregate_bounds_by_year.csv')
    max22=next(r for r in read(OUT/'2022_maximum_comparable_support.csv') if r['lead_h']=='48')
    exact=next(r for r in yr if r['lead_h']=='48')
    ranges=[]
    for y in (2019,2020,2021,2022):
        b=next(r for r in ss if r['lead_h']=='48' and int(r['year'])==y)
        if y in (2020,2021):lo=hi=float(exact[f'gain_km_{y}'])
        elif y==2022:lo,hi=float(max22['gain_lower_km']),float(max22['gain_upper_km'])
        else:lo,hi=float(b['lower_gain_allowing_jma_rounding_km']),float(b['upper_gain_allowing_jma_rounding_km'])
        ranges.append((y,lo,hi))
    a=[text(36,41,'业务路径预报的优势能否跨年份重现？',26,weight='bold'),
       text(36,70,'左图聚焦 48 小时，右图比较两年逐起报检验的改进率。',15,fill=SUB),
       text(36,115,'组合误差减去业务误差（km）',19,weight='bold'),
       text(569,115,'2021 相对 2020 的降幅变化（百分点）',18,weight='bold')]
    xx=lambda x:100+(x-180)*2.35;xp=lambda x:622+(x+35)*7.6
    for n in (180,210,240,270,300):
        a += [line(xx(n),155,xx(n),365),text(xx(n),383,n,13,'middle',SUB)]
    for n in (-30,-20,-10,0,10):
        a+=[line(xp(n),145,xp(n),365,INK if n==0 else '#d8e4e9',1.7 if n==0 else 1),text(xp(n),383,n,13,'middle',SUB)]
    for i,(y,lo,hi) in enumerate(ranges):
        yy=176+i*52
        a.append(text(45,yy+5,y,16))
        if lo==hi:a+=[dot(xx(lo),yy,BLUE,5),text(xx(lo)+10,yy-7,f'{lo:.1f}',13,fill=BLUE)]
        else:a+=[line(xx(lo),yy,xx(hi),yy,RED,3),line(xx(lo),yy-7,xx(lo),yy+7,RED,2),
                 line(xx(hi),yy-7,xx(hi),yy+7,RED,2),text(xx(lo),yy-12,f'[{lo:.1f}, {hi:.1f}]',13,fill=RED)]
    for i,r in enumerate(yr):
        yy=160+i*44;lo=float(r['change_pp_bootstrap_lo']);hi=float(r['change_pp_bootstrap_hi']);est=float(r['change_pct_points'])
        a+=[text(570,yy+5,r['lead_h']+' h',15),line(xp(lo),yy,xp(hi),yy,BLUE,2),line(xp(lo),yy-5,xp(lo),yy+5,BLUE,2),
                line(xp(hi),yy-5,xp(hi),yy+5,BLUE,2),dot(xp(est),yy,BLUE,4)]
    a += [text(36,427,'蓝点为逐起报均值差。红线为按年报样本数推得的界，表示哪些均值可能与已知数据相容。',14,fill=SUB),
          text(36,452,'右图线段表示各年份内按整场风暴分别重采样的 95% 区间。两类区间含义不同。',14,fill=SUB)]
    (OUT/'external_years.svg').write_text(wrap(1060,475,'四年 48 小时业务优势与两年改进率差异',a),encoding='utf8')
if __name__=='__main__':make()
