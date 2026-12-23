"""Any one-run boundary cell, using its own affine deficit to bound its radius."""
import sys
from verify import a,b,c,d,s,h,budget,Q,wall_angle_cap
rows=[]
for k in (0,1):
    for m in range(3+k,30):
        f=Q(11,16)
        cap=wall_angle_cap(m,2,k,s/f**2,sample_steps=28)
        floor=(a+b*m+2*c+d*k-budget-f*f*cap)/(2*h*(1-f))
        rows.append((floor,m,k))
assert min(rows)[0]>Q(".056995")
print([(float(x),m,k) for x,m,k in sorted(rows)[:5]])
floors={(m,k):Q(x*10**6//1,10**6) for x,m,k in rows}
