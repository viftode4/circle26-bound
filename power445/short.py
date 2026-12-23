from corner import corner,wall,block,F
from math import ceil
from functools import lru_cache

@lru_cache(None)
def lines(m,kind):
    W=wall(m)
    C=corner(m) if kind else W
    lo=1+block(m-1,F(3,4)) if kind else block(m,F(1))
    i=j=0
    points=[]
    assert lo < 24
    for d in sorted({lo,F(24)}|{d for d,_,_ in W+C if lo<d<24}):
        while i+1<len(W) and W[i+1][0]<=d:i+=1
        while j+1<len(C) and C[j+1][0]<=d:j+=1
        points.append((m,d,W[i][1]*d+W[i][2],C[j][1]*d+C[j][2]))
    return points

