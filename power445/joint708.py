"""Combine the area and length inequalities in the selected quadrilateral."""
import sys
import wall236 as u
from wall236 import F,wall,vertices,marked,block,tangent,envelope
from math import acos,sqrt,pi
def linked(w,alpha,cut):
    lines=[]
    for j in range(1,100):
        weights=[1-alpha,F(1),F(1)]
        prices=[w,u.s,F(0)]
        l,r=1.,10.
        for _ in range(30):
            k=(l+r)/2
            pt=[acos(sqrt(float(a)/(k+float(p)*j/4)))/pi for a,p in zip(weights,prices)]
            if sum(pt)>.75:r=k
            else:l=k
        x,y,z=[F(round(t*10**7),10**7) for t in pt]
        (tx,ux),(ty,uy),(tz,uz)=map(tangent,(x,y,z))
        dx=(1-alpha)*ux-uz;dy=uy-uz
        assert min(dx,dy)>0
        A=1-alpha+alpha*cut+(1-alpha)*(tx-ux*x)+ty-uy*y+tz+uz*(F(3,4)-z)
        lam=max(w/dx,u.s/dy)
        lines.append((lam,-lam*A))
    return lines
def bound(p):
    w=F('.03113')
    alpha=F('.216')
    lo=1+block(3,F('.75'))
    top=F('4.8')
    for t in map(F,['.06','.40']):
        assert 1+block(1,t)+block(2,F('.75')-t)>top
    # sin(2pi*x)>=.36 on [.06,.4], tan(pi*(x+z)/2)>=.6 for x+z>=.35
    assert 2*F('.36')*F('.6')>=2*alpha
    assert tangent(F('.175'))[0]>F('.6')
    v=F('3.14159265')*F('.12')
    assert v-v**3/6>F('.36')
    X=wall(4);Z=marked(4,w,1)
    def worst(X,Z,L,H):
        L=max([L]+[-b/a for _,a,b in Z if a>0])
        assert L<=H
        pts=[(d,x,z) for d,x,z in vertices(L,X,Z) if d<=H]
        pts.append((H,min(a*H+b for _,a,b in X),min(a*H+b for _,a,b in Z)))
        return max(((1+p*x/(2*u.h))**2/d+z,d,x) for d,x,z in pts)
    far=worst(X,Z,top,F(32))
    print('far',list(map(float,far)))
    cuts=[F(j,100) for j in range(220,320,5)]
    supports=linked(w,alpha,F(0))
    cases=[far]
    for low,high in zip([F(0)]+cuts,cuts+[F(10)]):
        Y=envelope([(a,b) for _,a,b in X]+[(F(0),high)])
        A=envelope([(a,b) for _,a,b in Z]+[(a,b-a*alpha*low) for a,b in supports])
        cases.append(worst(Y,A,lo,top))
    print('peak',list(map(float,max(cases))))
    return max(cases)[0]
if __name__=='__main__':bound()
