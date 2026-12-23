"""Half of each boundary cell per incident wall transition."""
from verify import Q,ball,incidence
from intervals import Fixed as R
import json
h=Q('2.665708')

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

def split(system,proof):
    from rimfloor import floors
    fees,*proof=proof
    fees=[Q(x,10**12) for x in fees]
    assert len(fees)==4 and min(fees)>=0 and max(fees)<=Q('.06')
    def extra(j):return ball(price*(1+int(j%4==0))/(2*h))
    inc,bud,_,cells=system
    p,a,d,delta,rows=proof
    assert len(delta)==16
    delta=[ball(Q(z,10**12)) for z in delta]
    assert len(p)==len(bud) and len(d)==len(inc)==len(a) and len(rows)==16
    p=[Q(x,10**12) for x in p]
    P=[sum(p[k] for k in pair) for pair in inc]
    total=ball(h*h-sum(fees)/2+sum(x*y for x,y in zip(p,bud)))
    for i,parts in enumerate(rows):
        price=fees[i//4]
        j=102+2*i
        k=(i+1)%16
        assert inc[j]==(i,60+i) and inc[j+1]==(k,60+i)
        g=P.copy()
        for col in cells[i]:g[col]+=Q(d[col],10**12)
        for col in cells[k]:g[col]-=Q(d[col],10**12)
        l=Q(0);caps=[]
        for right,rate,u,w in parts:
            r=Q(right,10**6)
            T=Q(rate,10**6)
            assert l<r<=Q(1,2) and abs(T)<=Q('.034')
            if T:
                L,H=(l,r) if T>0 else (Q(1,2)-r,Q(1,2)-l)
                assert Q('.15')<=L<H<=Q('.35')
                payer,partner=(k,i) if T>0 else (i,k)
                def allowance(idx,cosine):
                    e=int(idx%4==0)
                    return ball(h*floors[len(cells[idx]),e])-ball(2*price/h)*(1+cosine+e)
                height=allowance(payer,ball(2*H-Q(1,2)).sin_pi())
                other=allowance(partner,ball(Q(1,2)-2*L).sin_pi())
                cost=ball(4*abs(T))
                if L>=Q(1,4):
                    assert cost<height*ball(Q(1,2)-H).tan_pi()
                else:
                    assert H<=Q(1,4)
                    debt=ball(Q(1,2)-2*L).sin_pi()
                    assert cost*(1+debt)<height
                    assert cost*debt<other*ball(L).tan_pi()
                C=ball(2*(l if T>0 else r)-Q(1,2)).sin_pi()
            else:C=R(0)
            nearest=max(l,min(r,Q(1,4)))
            off=ball(price/(2*h))*(ball(2*min(nearest,Q(1,2)-nearest)).sin_pi()-1)
            A=(1+off+extra(i)+delta[i]-ball(T)*(1+C))**2
            B=(1+off+extra(k)-delta[k]+ball(T)*(1-C))**2
            X,Y=support(cells[i],g,u,A,j)
            U,V=support(cells[k],g,w,B,j+1)
            caps.append(max((X+U+Y*ball(z)+V*ball(Q(1,2)-z)).upper() for z in (l,r)))
            l=r
        assert l==Q(1,2)
        total+=max(caps)/2
    for cols in cells[16:]:
        total+=support(cols,P,[a[j] for j in cols],R(1))
    return total/ball(2*h)
