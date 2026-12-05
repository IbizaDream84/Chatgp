from pathlib import Path
import json,sys,threading,os
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse,FileResponse
from pydantic import BaseModel,Field
from typing import Literal
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'workers/solver/tree'))
from engine import solve
from preflop import solve_preflop, selftest as preflop_selftest
app=FastAPI(title='Ibiza GTO Lab',version='0.7.0')
checks={}
@app.on_event('startup')
def verify_solver():
    import math
    preflop_selftest()
    checks['preflop']={'ok':True,'model':'push/fold'}
    print('PREFLOP SELFTEST OK',flush=True)
    for street,board in [('river',['Jh','7c','2s','9d','4h']),('turn',['Jh','7c','2s','9d']),('flop',['Jh','7c','2s'])]:
        cfg={'name':'startup test','board':board,'pot_bb':6.5,'stack_bb':20,'oop_range':{'AsKd':1,'QcQd':1},'ip_range':{'AhKh':1,'TcTd':1},'streets':{x:{'bet':[.5],'raise':[],'max_raises':0} for x in ['flop','turn','river']}}
        if len(board)<5:cfg['runout_deck']=['4h','6s','8c']
        result=solve(cfg,8,'cfr+')
        assert result['nodes'][0]['actor']=='OOP'
        assert math.isfinite(result['source']['exploitability_bb'])
        assert abs(sum(result['source']['root_ev_bb'])-6.5)<1e-8
        for node in result['nodes']:
            for combo in node.get('combos',{}).values():
                assert abs(sum(combo['frequency'])-1)<1e-7
                assert all(math.isfinite(x) for x in combo['ev_bb'])
        checks[street]={'ok':True,'nodes':len(result['nodes'])}
        print('CFR SELFTEST '+street+' OK: '+str(len(result['nodes']))+' nodes',flush=True)
lock=threading.Lock()
class Request(BaseModel):
    config:dict
    iterations:int=Field(default=500,ge=1,le=3000)
    algorithm:Literal['cfr','cfr+']='cfr+'
@app.api_route('/',methods=['GET','HEAD'])
@app.get('/analyzer.html')
def analyzer():
    html=(ROOT/'analyzer.html').read_text(encoding='utf-8').replace('IBIZA GTO LAB · 0.6','IBIZA GTO LAB · 0.7').replace('<nav class="nav">','<nav class="nav"><a href="/preflop">Solver preflop</a>')
    return HTMLResponse(html,headers={'Cache-Control':'no-store'})
@app.get('/index.html')
def index():
    html=(ROOT/'index.html').read_text(encoding='utf-8')
    html=html.replace('location.protocol!=="file:" && (location.hostname==="localhost"||location.hostname==="127.0.0.1")','true')
    html=html.replace('servidor local','servidor Render')
    html=html.replace("${a?'':'disabled'}", "")
    html=html.replace("$('#matrix').querySelectorAll('button:not(:disabled)').forEach(b=>b.onclick=()=>{hand=b.dataset.hand;combo=null;renderMatrix();});", """$('#matrix').querySelectorAll('button').forEach(b=>b.onclick=()=>{
      const chosen=b.dataset.hand;
      if(entries().some(([,x])=>x.hand===chosen)){hand=chosen;combo=null;renderMatrix();return;}
      if(busy)return;
      if(node().kind!=='decision'){alert('Selecciona un nodo de decisión.');return;}
      hand=chosen;combo=null;
      const cfg=JSON.parse(JSON.stringify(sol().config));
      const key=node().actor==='IP'?'ip_range':'oop_range';
      cfg[key]={[chosen]:1};
      cfg.name='Personalizado · '+chosen+' · '+(key==='ip_range'?'IP':'OOP');
      if(node().board.length!==cfg.board.length){cfg.board=[...node().board];cfg.pot_bb=node().pot_bb;cfg.stack_bb=Math.min(...node().invested_bb.map(x=>sol().config.stack_bb-x));if(cfg.runout_deck)cfg.runout_deck=cfg.runout_deck.filter(c=>!cfg.board.includes(c));}
      $('#config').value=JSON.stringify(cfg,null,2);
      $('#config').closest('details').open=true;
      $('#iterations').value=100;
      $('#hand').textContent=chosen;
      $('#detail').textContent='Calculando '+chosen+' con CFR…';
      $('#config').closest('details').scrollIntoView({block:'center',behavior:'smooth'});
      $('#solve').click();
    });""")
    html=html.replace("Gris: combo fuera del rango o sin peso al llegar al nodo.", "Gris: pulsa para preparar un cálculo personalizado con esa mano. Se reinicia el árbol en la calle seleccionada.")
    html=html.replace(".cell.empty{background:#202b39;color:#738095;cursor:default}", ".cell.empty{background:#202b39;color:#aab8ca;cursor:pointer}")
    html=html.replace("Gris: pulsa para preparar un cálculo personalizado con esa mano. Se reinicia el árbol en la calle seleccionada.", "Gris: pulsa para calcular esa mano automáticamente. Se usa un rango propio de una sola clase, no el rango original completo.")
    html=html.replace("GTO POKER LAB / 0.3", "GTO POKER LAB / 0.4")
    html=html.replace(".toolbar>label{display:grid;gap:4px;flex:1;min-width:130px}", ".toolbar>label{display:grid;gap:4px;flex:1;min-width:130px;max-width:100%}.toolbar select{width:100%;min-width:0}")
    html=html.replace("$('#status').textContent='Solución calculada y cargada.';", "$('#status').textContent='Solución calculada y cargada.';$('#matrix').scrollIntoView({block:'start',behavior:'smooth'});")
    html=html.replace('<div id="root"></div>','<a href="/" style="display:block;padding:12px;color:#65dfb6">← Analizador de manos</a><div id="root"></div>')
    html=html.replace('selectScenario(0);return', 'selectScenario(0);if(new URLSearchParams(location.search).get("mode")==="train"){$("#mode").value="train";mode="train";render();}return')
    return HTMLResponse(html,headers={'Cache-Control':'no-store'})
@app.get('/manos.html')
def notes():
    html=(ROOT/'manos.html').read_text(encoding='utf-8').replace('← Visor CFR+ y entrenador','← Visor CFR+ y entrenador').replace('<header>','<header><p><a href="/">← Analizador de manos</a></p>')
    html=html.replace('renderSaved();renderNotes();','renderSaved();renderNotes();if(new URLSearchParams(location.search).get("tab")==="players")$("showNotes").click();')
    return HTMLResponse(html,headers={'Cache-Control':'no-store'})
@app.get('/api/health')
def health():return {'status':'ok','version':'0.7.0','algorithms':['cfr','cfr+'],'selftests':checks}
@app.post('/api/solve')
def calculate(req:Request):
    try:
        if len(json.dumps(req.config,allow_nan=False))>100000:raise ValueError('Configuración demasiado grande')
        if not lock.acquire(blocking=False):raise HTTPException(429,'Solver ocupado')
        try:return solve(req.config,req.iterations,req.algorithm)
        finally:lock.release()
    except (ValueError,TypeError,KeyError,OverflowError,AttributeError) as e:raise HTTPException(422,str(e)) from e

class PreflopRequest(BaseModel):
    stack_bb:float=Field(ge=1,le=30)
    ante_bb:float=Field(default=0,ge=0,le=3)
    iterations:int=Field(default=400,ge=10,le=1000)
@app.get('/preflop')
def preflop_page():
    return HTMLResponse((ROOT/'preflop.html').read_text(encoding='utf-8'),headers={'Cache-Control':'no-store'})
@app.post('/api/preflop')
def preflop_calculate(req:PreflopRequest):
    if not lock.acquire(blocking=False):raise HTTPException(429,'Solver ocupado')
    try:return solve_preflop(req.stack_bb,req.ante_bb,req.iterations)
    except ValueError as e:raise HTTPException(422,str(e)) from e
    finally:lock.release()
