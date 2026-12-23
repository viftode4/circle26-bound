"""One three-transition wall with four distinct owners in the T=16 cycle."""
from floor25 import F,block,wall,vertices,envelope,tangent,angles
from math import atan,pi,sqrt
h=F('2.6744');s=F('.14421432');a=F('.237489196132');b=F('.00853099');c=F('.02996199');d=F('-.00636818')
mid=F(".02674")
def marked(m,w,k0):
    s=globals()["s"] if k0 else mid
    B=1-F(k0,4)
    n=m-2-k0
    lines=[(0,(w+s)/2)]
    for j in range(1,81 if m<=7 else 18):
        scale=j/3 if m<=7 else j
        def z(x,price):
            return atan(sqrt(x*x+scale*float(price)))/pi
        l,r=0.,5.
        for _ in range(30):
            x=(l+r)/2
            if z(x,w)+z(x,s)+n*z(x,0)>B:r=x
            else:l=x
        refs=[F(round(z(x,p)*10**7),10**7) for p in (w,s,0)]
        (t,u),(v,y),(g,k)=map(tangent,refs)
        assert min(u,y)>k
        A=k0+t-u*refs[0]+v-y*refs[1]+n*(g-k*refs[2])+k*B
        lmb=max(w/(u-k),s/(y-k))
        lines.append((lmb,-lmb*A))
    return envelope(lines)
def evaluate(m,k,w):
    lo=1+block(m-1,F(3,4)) if k else block(m,F(1))
    Z=marked(m,w,k)
    X=wall(m)
    pts=[(D,x,z) for D,x,z in vertices(lo,X,Z) if D<32]
    pts.append((F(32),min(32*u+v for _,u,v in X),min(32*u+v for _,u,v in Z)))
    return pts
def check(report,w=F('.03113')):
    assert w==F('.03113')
    prices=[F(".262")]
    r=F('.042')
    assert 32*h*r>=1
    caps={p:[[],[]] for p in prices}
    for m in range(3,30):
        for k in (0,1):
            if k and m==3:continue
            pts=evaluate(m,k,w)
            for p in prices:
                far=2*h*r-32*h*h*r*r+p+(w+s)/2
                top=max(far,max((1+p*x/(2*h))**2/D+z for D,x,z in pts))
                caps[p][k].append((a+b*m+2*c+d*k-top,m))

    assert 0<mid<w<s
    for p in prices:report({p:caps[p]},w)
