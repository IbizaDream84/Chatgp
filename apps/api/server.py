from pathlib import Path
import json,sys,threading,os
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse,FileResponse
from pydantic import BaseModel,Field
from typing import Literal
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'workers/solver/tree'))
from engine import solve
app=FastAPI(title='GTO Poker Lab',version='0.3.0')
lock=threading.Lock()
class Request(BaseModel):
    config:dict
    iterations:int=Field(default=500,ge=1,le=3000)
    algorithm:Literal['cfr','cfr+']='cfr+'
@app.get('/')
@app.get('/index.html')
def index():
    html=(ROOT/'index.html').read_text(encoding='utf-8')
    html=html.replace('location.protocol!=="file:" && (location.hostname==="localhost"||location.hostname==="127.0.0.1")','true')
    html=html.replace('servidor local','servidor Render')
    return HTMLResponse(html)
@app.get('/manos.html')
def notes():return FileResponse(ROOT/'manos.html')
@app.get('/api/health')
def health():return {'status':'ok','version':'0.3.0','algorithms':['cfr','cfr+']}
@app.post('/api/solve')
def calculate(req:Request):
    try:
        if len(json.dumps(req.config,allow_nan=False))>100000:raise ValueError('Configuración demasiado grande')
        if not lock.acquire(blocking=False):raise HTTPException(429,'Solver ocupado')
        try:return solve(req.config,req.iterations,req.algorithm)
        finally:lock.release()
    except (ValueError,TypeError,KeyError,OverflowError,AttributeError) as e:raise HTTPException(422,str(e)) from e
