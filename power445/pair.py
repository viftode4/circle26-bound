"""One bound for all repeated boundary owners, via the innermost pocket."""
from certify import Q, wall_angle_cap, wall_angle_group_cap, wall_angle_tan, one_angle_cap, PI_LOWER

if not __debug__:
    raise RuntimeError("Enable assertions")

def solve(b=Q('.00853099'), s=Q('.14421432')):
    ordinary = {}
    marked = {v: {} for v in map(Q, (".35", ".365", ".385", ".4"))}
    for k in (0,1):
        for m in range(3,30):
            ordinary[m,k] = wall_angle_cap(m,2,k,s,sample_steps=28)-b*m
            if k and m==3:
                continue
            for v, charges in marked.items():
                charges[m,k] = one_angle_cap(m,k,s,v,Q(1,2),Q(1))-b*m
    a=max(wall_angle_cap(m,0,0,s)-b*m for m in range(3,30))
    l,c=[max(ordinary[m,k] for m in range(3,30)) for k in (0,1)]
    triangle=c-ordinary[3,1]
    # The two near-end neighbours either coincide in a triangular corner
    # or are distinct, with marked turns summing to at least 3/4.
    def cost(v):
        return min((c if k else l)-value for (_,k),value in marked[Q(v)].items())
    assert min(cost(v) for v in marked)>0
    pay=min(triangle, cost(".4"),cost(".385")+cost(".35"),2*cost(".365"))
    pairs={}
    for m in range(4,30):
        for j in (2,3):
            n=m-j-2
            if n<0:
                continue
            fixed=tuple(2*t for t in wall_angle_tan(Q(1,8))) if j==2 else (PI_LOWER/4,PI_LOWER/4)
            if n:
                cap=s/4+wall_angle_group_cap(2,n,Q(3,4),fixed,s,None,28)
            else:
                cap=s+1/(fixed[0]+2*wall_angle_tan(Q(3,8))[0])
            pairs[m,j]=2*l-a+b*m-cap
    g=min(pairs.values())
    span=min(a+(e-2*k)*(l-a)+k*(c-a)+3*b-s*(1-Q(k,4))
             for e in range(2,5) for k in range(e+1))
    print("a,l,c",*map(float,(a,l,c)))
    print("adjacent,mark,span",*map(float,(g,pay,span)), min(pairs,key=pairs.get))
    assert min(pay,g,span,b,s)>0 and l-a-b-s/2<0
    gap=min(span,g+pay)
    def sq(T):
        return 26*a+(T-4)*(l-a)+4*(c-a)+(154-T)*b-T*s/2-gap
    for t in range(15,18):
        print(t,float(sq(t))**.5)
    assert sq(15)<Q("2.6626")**2
    assert sq(16)<Q("2.6587")**2
    assert sq(17)<Q("2.6548")**2
    return sq

if __name__=="__main__":
    solve()
