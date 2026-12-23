"""Price simultaneous lower bounds on the longest three ordered wall segments."""
from verify import *
sq,loss=transition_plane(26,h,prices=(s,b,c,d))
@lru_cache(None)
def edge(t):
    return loss(t,Q(0),Q(0),1,False)
# Any wall with <=3 owners has longest l>=1/3. If l<.40, second
# is >=(1-l)/2. Third length is at least 1-l-second if positive.
tests=[(edge(Q('.40')),400,0)]
for j in range(333,400,2):
    l=max(Q(1,3),Q(j,1000))
    u=Q(j+2,1000)
    for k in range((1000-j-2)//2,j+3,2):
        second=Q(k,1000)
        third=1-u-Q(k+2,1000)
        tests.append((edge(l)+edge(second)+(edge(third) if third>0 else 0),j,k))
best=min(tests)
print(best,edge.cache_info(),float((h*h+sq(16)-best[0])/(2*h)))
