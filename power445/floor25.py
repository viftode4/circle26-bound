"""Independent 25-disk upper certificate. Python standard library only."""
import csv
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from itertools import combinations
from math import ceil

if not __debug__:
    raise RuntimeError("Run without -O")
P = F("3.14159265")
# Machin identity, alternating series brackets
def atan_partial(n, terms):
    return sum(F((-1)**i, (2*i+1)*n**(2*i+1)) for i in range(terms))
assert P < 16*atan_partial(5,8)-4*atan_partial(239,3)

@lru_cache(None)
def tangent(x):
    """Lower affine support t + u*(y-x) to tan(pi*y), y in [0,1/2)."""
    assert 0 <= x < F(1,2)
    a = P*x
    v = F(1)
    sin = cos = F(0)
    for i in range(20):
        if i%2: sin += v
        else:
            if i <= 16: cos += v
        v *= (-a if i%2 else a)/(i+1)
    assert cos > 0 and sin >= 0
    t = F((sin/cos*10**10)//1,10**10)
    return t, P*(1+t*t)

def block(n, total):
    assert n>0
    return n*tangent(total/n)[0]

def envelope(lines):
    # Minimum of affine upper estimates, sorted by decreasing slope
    hull = []
    for a,b in sorted(set(lines),key=lambda l:(-l[0],l[1])):
        if hull and hull[-1][1]==a: continue
        while hull:
            start,u,v=hull[-1]
            cross = (b-v)/(u-a)
            if cross>start: break
            hull.pop()
        hull.append((cross if hull else F(0),a,b))
    return hull

@lru_cache(None)
def wall(m):
    # For A/r^2 = D, each wall edge length is at most r X(D).
    lines=[]
    for i in range(1,100):
        a = F(1,m)+(F(1,2)-F(1,m))*F(i,100)
        b = (1-2*a)/(m-2)
        t,u=tangent(a)
        v,w=tangent(b)
        s=1-w/u
        assert 0<s<1
        q=2*(1-s)*t+(m-2)*v
        lines.append((1/s,-q/s))
    return envelope(lines)

@lru_cache(None)
def angles(fixed, total, n, offset=F(0)):
    # two marked angles of sum z-offset, n remaining angles;
    # all in units of pi. Sum of these n+2 angles is total.
    zmax=offset+total
    lines=[(0,zmax)]
    if not n: return lines
    for i in range(1,100):
        y=total*(F(2,n+2)+F(i,100)*(1-F(2,n+2)))
        t,u=tangent(y/2)
        v,w=tangent((total-y)/n)
        assert u>w
        lines.append((1/(u-w),offset+y-(fixed+2*t+n*v)/(u-w)))
    return lines

def shapes(m):
    one=F(1)
    yield 'plain',block(m,one),envelope(angles(0,one,m-2))
    yield 'corner',1+block(m-1,F(3,4)),envelope(angles(1,F(3,4),m-3))
    if m<4:return
    # j vertices on the short arc between adjacent square walls.
    for j in range(2,min(m-1,4)):
        near=block(j,F(1,4))
        far=block(m-j,F(3,4))
        # For j>2 use an unrestricted split of the four transitions
        # and m-4 other turns, plus the two arc minima.
        if j==2:
            lines=angles(near,F(3,4),m-4,F(1,4))
        else:
            near=min(block(i,F(1,4))+block(m-i,F(3,4)) for i in range(3,m-1))
            far=0
            lines=generic_four(m)
        yield 'double',near+far,envelope(lines)

@lru_cache(None)
def generic_four(m):
    lines=[(0,F(1))]
    for i in range(1,100):
        y=F(4,m)+F(i,100)*(1-F(4,m))
        t,u=tangent(y/4)
        v,w=tangent((1-y)/(m-4))
        lines.append((1/(u-w),y-(4*t+(m-4)*v)/(u-w)))
    return lines

def vertices(lo,X,Z):
    i=j=0
    for d in sorted({lo,F(64)}|{d for d,_,_ in X+Z if lo<d<64}):
        while i+1<len(X) and X[i+1][0]<=d:i+=1
        while j+1<len(Z) and Z[j+1][0]<=d:j+=1
        x=X[i][1]*d+X[i][2]
        z=Z[j][1]*d+Z[j][2]
        assert x>=0 and 0<=z<=1
        yield d,x,z

def prove(h,b,p,s):
    best={k:(F(-1),0) for k in ('inside','plain','corner','double')}
    for m in range(3,30):
        def include(kind,value):
            best[kind]=max(best[kind],(value-b*m,m))
        include('inside',1/block(m,F(1)))
        X=wall(m)
        for kind,lo,Z in shapes(m):
            e=1 if kind=='plain' else 2
            # D>=64 by L<=e, z<=1 (<=3/4 with a corner).
            top=F(1,64)+p*e+s*(F(3,4) if kind=='corner' else 1)
            for d,x,z in vertices(lo,X,Z):
                top=max(top,(1+p*e*x/(2*h))**2/d+s*z)
            include(kind,top)
    print({k:(ceil(v*10**8),m) for k,(v,m) in best.items()},flush=True)
    a,l,c,d=(F(ceil(v*10**8),10**8) for v,m in best.values())
    l=max(l,F(ceil((d+a)*5*10**7),10**8))
    def allowance(e,k):
        return a+(l-a)*(e-2*k)+(c-a)*k
    assert allowance(2,0)>=d and h*h-2*p>=2*h
    for e in range(2,5):
        for k in range(e+1):
            if e==2 and k: continue
            assert p*(e-2)+s*(1-F(k,4))<=allowance(e,k)+3*b
    def score(n,T):
        assert 24<=n<=26
        return (h*h+n*a+b*(6*n-2-T)+(l-a)*(T-4)+4*(c-a)-4*p-s*T/2)/(2*h)
    return score

def witness():
    with (Path(__file__).parent/'audit-source'/'exact.csv').open() as f:
        disks=[tuple(F(row[key]) for key in ('x','y','radius')) for row in csv.DictReader(f)]
    assert len(disks)==26
    for x,y,r in disks: assert 0<r<=min(x,1-x,y,1-y)
    for (x,y,r),(u,v,t) in combinations(disks,2):
        assert (x-u)**2+(y-v)**2>=(r+t)**2
    return sum(r for _,_,r in disks)

if __name__=='__main__':
    low=prove(*map(F,('2.716','.01092','.1296','.0554')))
    high=prove(*map(F,('2.625','.00882','0','.14')))
    L=witness()
    for n in (24,25,26):
        assert low(n,13)<=low(n,14) and high(n,15)>=high(n,16)
        upper=max(low(n,14),high(n,15))
        print(n,'T<=14, T>=15',low(n,14),high(n,15))
        print('upper in trillionths',ceil(upper*10**12))
        if n<26:
            print('deletion floor in trillionths',(L-upper)*10**12//1)
        if n==25:
            assert upper<F('2.622330761224') and L-upper>F('.015148269011')
