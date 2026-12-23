"""Extra perimeter at the opposite ends of both incident sides."""
from verify import Q,ball,incidence
from intervals import Fixed as R
import json
h=Q('2.664445')

def support(cols,prices,anchor,weight,fix=None):
    assert len(cols)==len(anchor)
    z=[Q(x,sum(anchor)) for x in anchor]
    assert sum(z)==1 and min(z)>0 and max(z)<Q(1,2)
    t=[ball(x).tan_pi() for x in z]
    q=1/sum(t)
    g=[-R.pi()*weight*(q*v)**2 for v in t]
    base=weight*q-sum(x*ball(y) for x,y in zip(g,z))
    res=[(x-ball(prices[j])).upper() for x,j in zip(g,cols)]
    if fix is None:return base+sum(sorted(res)[-2:])/2
    x=res.pop(cols.index(fix))
    y=max(res)
    return base+y,x-y

import verify as v
from functools import lru_cache

@lru_cache(None)
def floor(m,n,k):
    f=Q(11,16)
    cap=v.wall_angle_cap(m,n,k,v.s/f**2,sample_steps=28)
    return (v.a+v.b*m+v.c*n+v.d*k-v.budget-f*f*cap)/(2*v.h*(1-f))

def certify(row,proof):
    profile,corners,rim,inner,faces=row
    assert profile==[4]*4 and corners==[0,4,8,12] and v.TARGET==h
    inc,bud,_,cells=incidence(faces,corners,tuple(rim),inner)
    p,x,data=proof
    assert len(p)==len(bud) and len(x)==len(inc)
    p=[Q(z,10**12) for z in p]
    P=[sum(p[i] for i in pair) for pair in inc]
    total=ball(h*h+sum(a*b for a,b in zip(p,bud)))
    used=[0]*len(cells)
    def side(j,left,parts,L,penalty=0):
        cols=cells[inc[j][0]]
        values=[]
        for right,raw in parts:
            end=Q(right,10**6)
            assert left<end<=Q(1,2)
            wt=ball(1-penalty/(2*h))**2
            if L:
                z=end if L>0 else left
                assert z<Q(1,2)
                coeff=(1+ball(L/(2*h))*ball(z).tan_pi()).upper()
                wt=max(R(0),coeff)**2
            A,B=support(cols,P,raw,wt,j)
            values.extend((A+B*ball(y)).upper() for y in (left,end))
            left=end
        return left,max(values)
    original=P.copy()
    balance=[0]*len(P)
    for units,change,*pair in data:
        assert type(units)==int and 0<units<=1000
        w=Q(units,1000)
        assert len(pair) in (8,12)
        j,k,blocks=pair[:3]
        assert 0<=j<102 and 0<=k<102 and j//3==k//3
        i=inc[j][0]
        for l,shift in zip(cells[inc[k][0]],change,strict=True):
            assert type(shift)==int
            balance[l]+=shift
            P[l]=original[l]+Q(shift,10**12)/w
        used[i]+=1000
        used[inc[k][0]]+=units
        assert max(used)<=1000
        if len(pair)==12:
            cut,Us,Vs,mult=pair[8:]
            penalty=Q(mult,10)
            assert 0<penalty<2*h
            f=Q(cut,10000)
        else:
            f=floor(len(cells[i]),2*int(i<16),int(i in corners))
        assert f>0
        left=Q(0)
        values=[]
        z,bad,V0=pair[3:6]
        assert type(z)==int and 0<=z<=90
        delta=Q(z,1000)
        if z:
            end,B=side(k,Q(0),V0,Q(0))
            assert end==Q(1,2)
            others=[idx for idx in cells[i] if idx!=j]
            for idx,raw in zip(others,bad,strict=True):
                end,A=side(idx,Q(0),raw,Q(0))
                assert end==delta
                values.append((A+ball(w)*B).upper())
        cut,W=pair[6:8]
        assert type(cut)==int and 0<cut<=500
        start=Q(cut,1000)
        if cut<500:
            assert z
            end,A=side(j,Q(0),W,Q(0))
            assert end==Q(1,2)
            end,B=side(k,Q(0),V0,Q(0))
            assert end==Q(1,2)
            t0=ball(start).tan_pi()
            d0=ball(delta).tan_pi()
            bonus=ball(h*h*f*f/2)*t0*d0*(t0+d0)
            values.append((A+ball(w)*B-bonus).upper())
        for rate,U,V in blocks:
            L=Q(rate,10**6)
            assert L>=0
            if L:
                right=Q(U[-1][0],10**6)
                assert left<right<=Q(3,10)
                t=ball(left).sin_pi()
                assert ball(L)<ball(f*h*h*(Q(3,2) if left>=start else 1))*(t**2+t*ball(Q(1,2)-left).sin_pi()*ball(delta).tan_pi())
            left,A=side(j,left,U,L)
            end,B=side(k,Q(0),V,-L/w)
            assert end==Q(1,2)
            values.append((A+ball(w)*B).upper())
        assert left==Q(1,2)
        if len(pair)==12:
            end,A=side(j,Q(0),Us,Q(0),penalty)
            assert end==Q(1,2)
            end,B=side(k,Q(0),Vs,Q(0))
            assert end==Q(1,2)
            values.append((A+ball(w)*B+ball(f*penalty)).upper())
        total+=max(values)
    assert not any(balance)
    for i,cols in enumerate(cells):
        assert used[i] in (0,1000)
        if not used[i]:
            total+=support(cols,P,[x[j] for j in cols],R(1))
    return total/ball(2*h)
