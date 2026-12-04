import itertools
from collections import Counter
RANKS='AKQJT98765432'; SUITS='shdc'
DECK=[r+s for r in RANKS for s in SUITS]
def hand(a,b):
    return a[0]+b[0]+('' if a[0]==b[0] else 's' if a[1]==b[1] else 'o')
def rank5(cards):
    v=[14-RANKS.index(c[0]) for c in cards]; counts=Counter(v)
    groups=sorted(((n,r) for r,n in counts.items()),reverse=True)
    distinct=sorted(counts,reverse=True)
    straight=5 if distinct==[14,5,4,3,2] else (distinct[0] if len(distinct)==5 and distinct[0]-distinct[-1]==4 else 0)
    flush=len({c[1] for c in cards})==1
    if flush and straight:return (8,straight)
    if groups[0][0]==4:return (7,groups[0][1],groups[1][1])
    if groups[0][0]==3 and groups[1][0]==2:return (6,groups[0][1],groups[1][1])
    if flush:return (5,*sorted(v,reverse=True))
    if straight:return (4,straight)
    if groups[0][0]==3:return (3,groups[0][1],*sorted((r for r in counts if counts[r]==1),reverse=True))
    if groups[0][0]==2 and groups[1][0]==2:return (2,max(groups[0][1],groups[1][1]),min(groups[0][1],groups[1][1]),groups[2][1])
    if groups[0][0]==2:return (1,groups[0][1],*sorted((r for r in counts if counts[r]==1),reverse=True))
    return (0,*sorted(v,reverse=True))
def rank7(cards):return max(rank5(c) for c in itertools.combinations(cards,5))
