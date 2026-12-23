"""Price the four selected cells, two off-wall corner triples, six plain and ten interior cells."""
import sys
import verify as v,wall236 as u
from itertools import combinations_with_replacement
from fractions import Fraction as F
def run(caps,w):
    v.table=v.fill(None)
    p,(plain,corner)=next(iter(caps.items()))
    single=lambda k:[(v.unit(m,k),m) for m in range(3,30)]
    triple=[(v.price(k,m,n),k+m+n) for k in range(4,30) for m,n in combinations_with_replacement(range(3,30),2)]
    def fixed(items):return [(x*v.DEN//1,m) for x,m in items]
    dp={0:(0,())}
    for group in [fixed(plain)]*2+[fixed(corner)]*2+[triple]*2+[single(0)]*6+[single(-1)]*10:
        cheapest={}
        for cost,m in group:cheapest[m]=min(cheapest.get(m,cost),cost)
        nxt={}
        for j,(value,word) in dp.items():
            for m,cost in cheapest.items():
                if j+m<=138 and (j+m not in nxt or nxt[j+m][0]>value+cost):
                    nxt[j+m]=(value+cost,word+(m,))
        dp=nxt
    loss=F(dp[138][0],v.DEN)+p-(3*u.s-2*w-u.mid)/2
    upper=(u.h**2+26*u.a+138*u.b+32*u.c+4*u.d-8*u.s-loss)/(2*u.h)
    assert upper<F("2.665708")
    print(dp[138],loss,upper,float(upper))
u.check(run)
