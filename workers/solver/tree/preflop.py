"""Two-player preflop push/fold abstraction; sampled showdown equity, exact card removal."""
import random, threading, functools
import numpy as np
R='AKQJT98765432'
H=[R[i]+R[j]+('' if i==j else 's') if i<=j else R[j]+R[i]+'o' for i in range(13) for j in range(13)]
C=[[] for _ in H]; idx={h:i for i,h in enumerate(H)}
for a in range(52):
    for b in range(a+1,52):
        h=R[a//4]+R[b//4]+('' if a//4==b//4 else 's' if a%4==b%4 else 'o')
        C[idx[h]].append((a,b))
N=np.array([len(c) for c in C],dtype=float)
I=np.zeros((169,52))
for i,cs in enumerate(C):
    for a,b in cs:I[i,a]+=1;I[i,b]+=1
J=np.outer(N,N)-I@I.T+np.diag(N)
J/=J.sum()
def straight(mask):
    for h in range(12,3,-1):
        if (mask>>(h-4))&31==31:return h+2
    return 5 if mask&4111==4111 else 0
def rank(cards):
    counts=[0]*13; suits=[0]*4; masks=[0]*4; m=0
    for c in cards:
        r=12-c//4;s=c%4;counts[r]+=1;suits[s]+=1;m|=1<<r;masks[s]|=1<<r
    fs=next((s for s in range(4) if suits[s]>=5),-1)
    if fs>=0:
        st=straight(masks[fs])
        if st:return (8,st)
    rs=[r for r in range(12,-1,-1) if counts[r]]
    q=[r for r in rs if counts[r]==4]; t=[r for r in rs if counts[r]>=3]; p=[r for r in rs if counts[r]>=2]
    if q:return (7,q[0],next(r for r in rs if r!=q[0]))
    if t and any(r!=t[0] for r in p):return (6,t[0],next(r for r in p if r!=t[0]))
    if fs>=0:return (5,*[r for r in range(12,-1,-1) if masks[fs]&(1<<r)][:5])
    st=straight(m)
    if st:return (4,st)
    if t:return (3,t[0],*[r for r in rs if r!=t[0]][:2])
    if len(p)>=2:return (2,p[0],p[1],next(r for r in rs if r not in p[:2]))
    if p:return (1,p[0],*[r for r in rs if r!=p[0]][:3])
    return (0,*rs[:5])
@functools.lru_cache(maxsize=1)
def equity_matrix():
    rng=random.Random(74128); E=np.eye(169)*.5; deck=tuple(range(52)); samples=32
    for i in range(169):
        for j in range(i+1,169):
            wins=0.
            for _ in range(samples):
                while True:
                    a,b=rng.choice(C[i]);c,d=rng.choice(C[j])
                    if len({a,b,c,d})==4:break
                board=rng.sample([x for x in deck if x not in (a,b,c,d)],5)
                x=rank([a,b,*board]);y=rank([c,d,*board])
                wins+=(1 if x>y else .5 if x==y else 0)
            E[i,j]=wins/samples;E[j,i]=1-E[i,j]
    return E
def policy(r):
    s=r.sum(axis=1,keepdims=True)
    return np.divide(r,s,out=np.full_like(r,.5),where=s>0)
def equilibrium(E,stack,ante,it):
    # SB payoff including posted blinds. BB payoff is ante minus SB payoff.
    F=-.5; W=1+ante; A=E*(2*stack+ante)-stack
    rs=np.zeros((169,2));rb=rs.copy();avs=rs.copy();avb=rs.copy()
    row=J.sum(1);col=J.sum(0)
    for t in range(1,it+1):
        s=policy(rs);b=policy(rb)
        v=np.column_stack((row*F,(J*(W*b[None,:,0]+A*b[None,:,1])).sum(1)))
        rs=np.maximum(0,rs+v-(v*s).sum(1,keepdims=True))
        avs+=t*s
        s=policy(rs);reach=J*s[:,1,None]
        v=np.column_stack((-W*reach.sum(0),-(reach*A).sum(0)))
        rb=np.maximum(0,rb+v-(v*b).sum(1,keepdims=True))
        avb+=t*b
    s=policy(avs);b=policy(avb)
    sv=np.column_stack((np.full(169,F),(J*(W*b[None,:,0]+A*b[None,:,1])).sum(1)/row))
    reach=J*s[:,1,None];den=reach.sum(0)
    bv=np.column_stack((np.full(169,ante-W),np.divide((reach*(ante-A)).sum(0),den,out=np.zeros(169),where=den>0)))
    # Unreachable BB hands retain arbitrary policy; no conditional EV.
    val=float((row*(s*sv).sum(1)).sum())
    brs=float((row*sv.max(1)).sum())
    brb=float((den*bv.max(1)).sum()+((J*s[:,0,None]).sum())*(ante-F))
    gap=max(0.,brs+brb-ante)
    return {'hands':[{'hand':h,'push':float(s[i,1]),'call':float(b[i,1]),'push_ev':float(sv[i,1]),'fold_sb_ev':F,'call_ev':float(bv[i,1]) if den[i]>1e-12 else None,'fold_bb_ev':ante-W} for i,h in enumerate(H)],'push_pct':float((row*s[:,1]).sum()),'call_pct':float((col*b[:,1]).sum()),'exploitability_bb':gap/2,'sb_ev_bb':val}
def solve_preflop(stack,ante,it=400):
    if not 1<=stack<=30 or not 0<=ante<=3 or not 10<=it<=1000:raise ValueError('Stack 1–30 BB, ante muerto 0–3 BB, iteraciones 10–1000')
    out=equilibrium(equity_matrix(),stack,ante,it)
    return dict(out,stack_bb=stack,ante_bb=ante,iterations=it,samples_per_matchup=32,model='heads-up push/fold ChipEV; sampled equity, class abstraction')
def selftest():
    assert len(H)==169 and sum(N)==1326 and abs(J.sum()-1)<1e-10
    assert rank([0,4,8,12,16,21,30])[0]==8
    assert rank([0,48,44,40,36,21,30])[0]==8
    x=equilibrium(np.full((169,169),.5),10,0,20)
    assert all(0<=h['push']<=1 and 0<=h['call']<=1 for h in x['hands'])
    assert np.isfinite(x['exploitability_bb'])
