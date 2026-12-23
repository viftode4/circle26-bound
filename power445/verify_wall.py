"""Interval and rational verification of one prescribed wall on a mesh."""
import sys,json
sys.path[:0]=['circle26/high','circle26/low']
import verify as v
from short import lines
from itertools import accumulate
from fractions import Fraction as F
from intervals import Fixed as arb
from verify import ball
from functools import lru_cache

h=F('2.667')
p=F('.06')

@lru_cache(None)
def endpoints(m):
    # q'=1/D. Complete the square in the physical radius.
    return [(1/d,(1+p*x/(2*h))**2/d) for _,d,x,_ in lines(m,0)]+[(F(0),p),(F(1,24),p+F(1,24))]

def bound(row,proof):
    prof,word,inner,faces,_=row
    assert prof[0]==3 and sum(prof)==16 and len(prof)==4 and min(prof)>=3
    corners=list(accumulate([0,*prof[:-1]]))
    inc,bud,_,cells=v.incidence(faces,corners,tuple(word),inner)
    prices=list(map(F,proof[0]))
    assert len(prices)==len(bud)
    pts=[(list(map(F,u)),list(map(F,w))) for u,w in proof[1]]
    total=ball(h*h-p+sum(x*y for x,y in zip(prices,bud)))
    for i,cols in enumerate(cells):
        weights=[max(F(0),w[i]) for u,w in pts]
        assert min(weights)>=0 and (i<4 or sum(weights)>0)
        if i>=4:
            weights=[x/sum(weights) for x in weights]
        else:
            total+=ball(max(y-sum(weights)*x for x,y in endpoints(len(cols))))
        grad=[arb(0) for _ in cols]
        for (u,_),weight in zip(pts,weights):
            if not weight:continue
            z=[max(F(0),u[j])+F(1,10**9) for j in cols]
            z=[x/sum(z) for x in z]
            assert sum(z)==1 and max(z)<F(1,2)
            t=[ball(x).tan_pi() for x in z]
            q=1/sum(t)
            total+=ball(weight)*q
            for k,(x,y) in enumerate(zip(z,t)):
                g=-arb.pi()*ball(weight)*(q*y)**2
                total-=g*ball(x)
                grad[k]+=g
        residual=[(g-ball(sum(prices[a] for a in inc[j]))).upper() for g,j in zip(grad,cols)]
        total+=sum(sorted(residual)[-2:])/2
    return total/ball(2*h)

if __name__=='__main__':
    rows=json.load(open('deep.json'))
    weights=json.load(open('weights.json'))
    assert len(rows)==len(weights)==13
    for row,w in zip(rows,weights):
        cap=bound(row,w)
        print(row[0],cap,flush=True)
        assert cap<ball(F("2.66625"))
