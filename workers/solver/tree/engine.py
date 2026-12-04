"""Finite public-tree NLHE heads-up solver. Full traversal CFR or alternating CFR+."""
from __future__ import annotations
import itertools, json, math, sys, time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cfr'))
from river import DECK, rank7, hand

STREETS={3:'flop',4:'turn',5:'river'}
@dataclass
class Node:
    id:int; kind:str; board:tuple; invested:tuple; history:tuple
    actor:int=-1; actions:list=field(default_factory=list); children:list=field(default_factory=list)
    chance:list=field(default_factory=list); payoff:object=None
    regret:object=None; average:object=None; strategy:object=None

class Solver:
    def __init__(self,cfg):
        self.cfg=cfg; self.board=tuple(cfg['board']); self.P=float(cfg['pot_bb']); self.S=float(cfg['stack_bb'])
        if len(self.board) not in STREETS or len(set(self.board))!=len(self.board) or not set(self.board)<=set(DECK):raise ValueError('Board inválido')
        if not math.isfinite(self.P+self.S) or not 0<self.P<=10000 or not 0<self.S<=10000:raise ValueError('Bote/stack inválidos')
        self.deck=tuple(cfg.get('runout_deck') or [c for c in DECK if c not in self.board]); self.restricted=set(self.deck)!=set(DECK)-set(self.board)
        if len(set(self.deck))!=len(self.deck) or not set(self.deck)<=set(DECK)-set(self.board):raise ValueError('Runouts inválidos')
        self.ranges=[]; weights=[]
        for p in ['oop_range','ip_range']:
            entries=cfg[p]; combos=[]; ws=[]
            if not isinstance(entries,dict):raise ValueError('Rango debe ser objeto')
            for k,v in entries.items():
                v=float(v)
                if not math.isfinite(v) or not 0<=v<=1:raise ValueError('Peso fuera de [0,1]')
                if len(k)==4 and k[:2] in DECK and k[2:] in DECK:
                    a,b=sorted((k[:2],k[2:]),key=DECK.index)
                    if a==b:raise ValueError('Combo duplicado de carta')
                    if a in self.board or b in self.board:continue
                    cs=[(a,b)]
                else:
                    cs=[(a,b) for a,b in itertools.combinations(DECK,2) if hand(a,b)==k and a not in self.board and b not in self.board]
                    if not cs:raise ValueError('Clase no válida o bloqueada: '+k)
                for c in cs:
                    if v==0:continue
                    if c in combos:raise ValueError('Combo repetido: '+''.join(c))
                    combos.append(c); ws.append(v)
            if not 1<=len(combos)<=150:raise ValueError('Cada rango debe contener 1–150 combos activos')
            self.ranges.append(combos); weights.append(np.array(ws))
        self.shape=tuple(map(len,self.ranges)); self.joint=np.outer(*weights)
        self.private=[[set(a)|set(b) for b in self.ranges[1]] for a in self.ranges[0]]
        for i,a in enumerate(self.ranges[0]):
            for j,b in enumerate(self.ranges[1]):
                if set(a)&set(b) or len(set(self.deck)-self.private[i][j])<5-len(self.board):self.joint[i,j]=0
        if self.joint.sum()<=0:raise ValueError('No hay repartos compatibles con suficientes runouts')
        self.joint/=self.joint.sum(); self.nodes=[]; self.rank_cache={}; self.chance_cache={}; self.equity_cache={}
        self.max_nodes=min(15000,int(cfg.get('max_nodes',4000)))
        self.settings=cfg.get('streets',{}); self.root=self.build(self.board,(0.,0.),0,False,0,0,())
    def new(self,kind,board,inv,h,actor=-1):
        if len(self.nodes)>=self.max_nodes or (len(self.nodes)+1)*math.prod(self.shape)>12_000_000:raise ValueError('Árbol demasiado grande: reduce rangos, tamaños o runouts')
        n=Node(len(self.nodes),kind,board,inv,h,actor); self.nodes.append(n); return n
    def terminal(self,board,inv,h,fold=None):
        n=self.new('terminal',board,inv,h)
        if fold is not None:n.payoff=np.full(self.shape,-inv[0] if fold==0 else self.P+inv[1]);return n
        if board not in self.rank_cache:
            ranks=[]
            for rr in self.ranges:ranks.append([rank7((*board,*c)) if not set(board)&set(c) else None for c in rr])
            self.rank_cache[board]=np.array([[.5 if a is None or b is None or a==b else float(a>b) for b in ranks[1]] for a in ranks[0]])
        n.payoff=self.rank_cache[board]*(self.P+sum(inv))-inv[0];return n
    def advance(self,board,inv,h):
        if len(board)==5:return self.terminal(board,inv,h)
        n=self.new('chance',board,inv,h)
        if board not in self.chance_cache:
            cs=[c for c in self.deck if c not in board]; masks=[np.array([[c not in p for p in row] for row in self.private],float) for c in cs]
            den=np.sum(masks,axis=0); self.chance_cache[board]=[(c,np.divide(m,den,out=np.zeros_like(m),where=den>0)) for c,m in zip(cs,masks) if np.any(m*self.joint)]
        for c,w in self.chance_cache[board]:
            b=(*board,c); hh=(*h,f'{STREETS[len(b)]}: {c}')
            n.actions.append({'id':c,'label':c,'kind':'deal','amount_bb':None});n.chance.append(w)
            n.children.append(self.advance(b,inv,hh) if min(inv)>=self.S-1e-8 else self.build(b,inv,0,False,0,0,hh))
        return n
    def build(self,b,inv,p,checked,raises,last_raise,h):
        n=self.new('decision',b,inv,h,p); other=1-p; pot=self.P+sum(inv); call=max(0.,inv[other]-inv[p]); remain=self.S-inv[p]
        cfg=self.settings.get(STREETS[len(b)],{}); bet_sizes=cfg.get('bet',[.5,.75]); raise_sizes=cfg.get('raise',[.75]); cap=int(cfg.get('max_raises',1))
        if not 0<=cap<=2:raise ValueError('Máximo de resubidas 0–2')
        if len(bet_sizes)>4 or len(raise_sizes)>3 or any(not math.isfinite(float(x)) or not 0<float(x)<=10 for x in [*bet_sizes,*raise_sizes]):raise ValueError('Sizing inválido: hasta 4 apuestas, 3 raises, 0–1000% del bote')
        def add(kind,amount,child):
            label={'check':'Check','fold':'Fold','call':'Call','bet':'Bet','raise':'Raise'}[kind]+(f' {amount:.3g} BB' if amount else '')
            n.actions.append({'id':f'{kind}_{amount:.6g}' if amount else kind,'kind':kind,'label':label,'amount_bb':amount or None}); n.children.append(child(label))
        def invest(a):
            ii=list(inv);ii[p]=round(min(self.S,ii[p]+a),9);return tuple(ii)
        def hist(label):return (*h,('OOP' if p==0 else 'IP')+' '+label)
        if call>1e-8:
            add('fold',0,lambda l:self.terminal(b,inv,hist(l),p))
            add('call',call,lambda l:self.advance(b,invest(call),hist(l)))
            if raises<cap and remain>call+1e-8:
                sizes=sorted(set(round(min(remain,call+max(last_raise,float(x)*(pot+call))),9) for x in raise_sizes))
                for a in sizes:
                    if a>call+1e-8:add('raise',a,lambda l,a=a:self.build(b,invest(a),other,False,raises+1,a-call,hist(l)))
        else:
            add('check',0,lambda l:self.advance(b,inv,hist(l)) if checked else self.build(b,inv,other,True,raises,last_raise,hist(l)))
            sizes=sorted(set(round(min(remain,max(1.,float(x)*pot)),9) for x in bet_sizes)) if remain>1e-8 else []
            for a in sizes:
                if a>1e-8:add('bet',a,lambda l,a=a:self.build(b,invest(a),other,False,raises,a,hist(l)))
        n.regret=np.zeros((self.shape[p],len(n.actions)));n.average=n.regret.copy();n.strategy=np.full_like(n.regret,1/len(n.actions)); return n
    @staticmethod
    def policy(r):
        pos=np.maximum(r,0);s=pos.sum(axis=1,keepdims=True);return np.divide(pos,s,out=np.full_like(pos,1/r.shape[1]),where=s>0)
    @staticmethod
    def axis(p,v):return v[:,None] if p==0 else v[None,:]
    def walk(self,n,w,r,update=-1,weight=0,plus=False,br=-1,export=None):
        if n.kind=='terminal':return n.payoff
        if n.kind=='chance':
            out=np.zeros(self.shape)
            for c,q in zip(n.children,n.chance):out+=q*self.walk(c,w*q,r,update,weight,plus,br,export)
            return out
        p=n.actor; s=n.strategy; vals=[]
        for j,c in enumerate(n.children):
            rr=list(r)
            if p!=br:rr[p]=r[p]*s[:,j]
            vals.append(self.walk(c,w,rr,update,weight,plus,br,export))
        if p==br:
            cf=w*self.axis(1-p,r[1-p]);v=np.stack([(cf*(x if p==0 else self.P-x)).sum(axis=1-p) for x in vals],1)
            best=v.argmax(1);return sum(self.axis(p,best==j)*x for j,x in enumerate(vals))
        out=sum(self.axis(p,s[:,j])*v for j,v in enumerate(vals))
        if p==update or export is not None:
            cf=w*self.axis(1-p,r[1-p]); v=np.stack([(cf*(x if p==0 else self.P-x)).sum(axis=1-p) for x in vals],1)
            if p==update:
                n.regret+=v-(v*s).sum(1,keepdims=True)
                if plus:np.maximum(n.regret,0,out=n.regret)
                n.average+=weight*r[p][:,None]*s
            if export is not None:self.export_node(n,w,r,v,export)
        return out
    def solve(self,it=500,algorithm='cfr+'):
        if algorithm not in ('cfr','cfr+') or not 1<=it<=100000:raise ValueError('Algoritmo/iteraciones inválidos')
        if len(self.nodes)*it*math.prod(self.shape)>450_000_000:raise ValueError('Presupuesto de cálculo excedido: reduce iteraciones o árbol')
        t0=time.monotonic();ones=[np.ones(x) for x in self.shape];ds=[n for n in self.nodes if n.kind=='decision']; plus=algorithm=='cfr+'
        for t in range(1,it+1):
            for p in [0,1]:
                self.walk(self.root,self.joint,ones,p,t if plus else 1,plus)
                for n in ds:
                    if n.actor==p:n.strategy=self.policy(n.regret)
        for n in ds:n.strategy=self.policy(n.average)
        out={}; value=float((self.joint*self.walk(self.root,self.joint,ones,export=out)).sum()); b0=float((self.joint*self.walk(self.root,self.joint,ones,br=0)).sum()); b1=float((self.joint*(self.P-self.walk(self.root,self.joint,ones,br=1))).sum()); nc=max(0.,b0+b1-self.P)
        nodes=[]
        for n in self.nodes:
            q={'id':n.id,'kind':n.kind,'board':list(n.board),'invested_bb':list(n.invested),'pot_bb':self.P+sum(n.invested),'history':list(n.history),'actor':('OOP' if n.actor==0 else 'IP') if n.actor>=0 else None,'actions':[dict(a,child=c.id) for a,c in zip(n.actions,n.children)]}
            if n.id in out:q.update(out[n.id])
            nodes.append(q)
        return {'schema_version':'2.0.0','source':{'kind':'solver','algorithm':algorithm,'iterations':it,'restricted_runouts':self.restricted,'nashconv_bb':nc,'exploitability_bb':nc/2,'root_ev_bb':[value,self.P-value],'seconds':round(time.monotonic()-t0,3),'compatible_deals':int(np.count_nonzero(self.joint)),'nodes':len(nodes),'decision_nodes':len(ds)},'config':self.cfg,'root':0,'nodes':nodes}
    def showdown_equity(self,board):
        if board in self.equity_cache:return self.equity_cache[board]
        if len(board)==5:
            if board not in self.rank_cache:
                ranks=[[rank7((*board,*c)) if not set(board)&set(c) else None for c in rr] for rr in self.ranges]
                self.rank_cache[board]=np.array([[.5 if a is None or b is None or a==b else float(a>b) for b in ranks[1]] for a in ranks[0]])
            eq=self.rank_cache[board]
        else:
            eq=sum(q*self.showdown_equity((*board,c)) for c,q in self.chance_cache[board])
        self.equity_cache[board]=eq;return eq
    def export_node(self,n,w,r,v,out):
        p=n.actor;cf=w*self.axis(1-p,r[1-p]);den=cf.sum(axis=1-p); reach=den*r[p]; combos={}
        eq=self.showdown_equity(n.board); eq=eq if p==0 else 1-eq
        eq_by_combo=(cf*eq).sum(axis=1-p)
        for i,c in enumerate(self.ranges[p]):
            if den[i]<=1e-15:continue
            ev=v[i]/den[i]+n.invested[p]
            combos[''.join(c)]={'hand':hand(*c),'reach_weight':float(reach[i]),'frequency':n.strategy[i].tolist(),'ev_bb':ev.tolist(),'equity':float(eq_by_combo[i]/den[i])}
        out[n.id]={'combos':combos,'reach_probability':float(reach.sum())}

def solve(cfg,iterations=500,algorithm='cfr+'):return Solver(cfg).solve(iterations,algorithm)
