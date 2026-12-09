"""Búsqueda independiente CV10. No lee resultados del profesor ni mejores parámetros externos."""
from __future__ import annotations
import argparse, hashlib, itertools, json, os, platform, sqlite3, sys, time
from pathlib import Path
from datetime import datetime
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score,accuracy_score,roc_auc_score,f1_score
from sklearn.metrics.pairwise import rbf_kernel
from threadpoolctl import threadpool_limits
from filelock import FileLock, Timeout
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'motor'))
from Permutacion_16_profesor import cargar,NOMBRES
from Permutacion_SONAR_profesor import normalizar_perm,folds_desde_perm
from dual_rbf import Problema,FalloNumerico,predecir
import configuracion as cfg
from titanic_agrupado import kernel_agrupado, ProblemaAgrupado
MODELOS=('NPSVM','NPSVM_mod')
NAMES=dict(Liver='Bupa',Iono='Ionosphere',WBC='BreastCancer',AUS='Australian',DIA='Diabetes',GC='GermanCredit',Waveform='WaveformBin')
DATOS=ROOT/'Bases_Tesis_16_Colab.zip'
SALIDA=ROOT/'resultados_RBF_INDEPENDIENTE'
GRID=tuple(itertools.product(cfg.P,cfg.EPS,cfg.C))
PILOT=((2.,.2,1.),(2.,.4,2.))  # rejilla fija de diagnóstico, no seleccionada con resultados externos
assert len(GRID)==1350 and len(set(GRID))==1350 and len(NOMBRES)==16
VERSION='CV10_RBF_TITANIC_AGRUPADO_EXACTO_1'


def sha(a):return hashlib.sha256(a).hexdigest()
def jwrite(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def csvwrite(path,df):
    tmp=path.with_suffix(path.suffix+'.tmp');df.to_csv(tmp,index=False,encoding='utf-8-sig');os.replace(tmp,path)
def canon(b):
    if b.upper()=='TODAS':return 'TODAS'
    for k in NOMBRES:
        if b.lower() in (k.lower(),NAMES.get(k,k).lower()):return k
    raise ValueError(f'Base desconocida {b}')

def cargar_base(b):
    # Opcional: proporcionar los MAT de datos reales (X,Y,perm), nunca MAT de resultados.
    override=ROOT/'datos_mat_originales'/f'{b}.mat'
    if override.is_file():
        d=loadmat(override)
        if 'X' not in d or 'Y' not in d:raise ValueError(f'{override.name}: se requiere X,Y de la base, no resultados')
        X=np.asarray(d['X'],dtype=float);y=np.asarray(d['Y']).ravel()
        if set(np.unique(y))=={1,2}:y=np.where(y==1,1,-1)
        if X.ndim!=2 or len(X)!=len(y) or not np.isfinite(X).all() or set(np.unique(y))!={-1,1}:raise ValueError('Datos MAT inválidos')
        y=y.astype(np.int64);perm,origin=normalizar_perm(d.get('perm'),len(y))
        folds=folds_desde_perm(y,perm,10)
        info=dict(fuente_XY=str(override.name),origen=origin,sha256_mat=sha(override.read_bytes()))
    else:
        d=cargar(DATOS,b,solar_fuente=cfg.SOLAR_FUENTE,solar_data_home=ROOT/'cache_solar')
        X,y,perm,folds,info=(d[k] for k in ('X','y','perm','folds','info'))
    return X,y,perm,folds,info

def protocolo(b,X,y,perm,info,grid,piloto):
    files=['ejecutar_rbf.py','configuracion.py','motor/dual_rbf.py','motor/titanic_agrupado.py','motor/Permutacion_16_profesor.py','motor/Permutacion_SONAR_profesor.py','motor/NPSVM_Cap5_auditado.py']
    return dict(version=VERSION,base=b,piloto=piloto,n=len(y),d=X.shape[1],fuente=info['fuente_XY'],origen_perm=info['origen'],
        hash_X=sha(np.ascontiguousarray(X,dtype='<f8').tobytes()),hash_Y=sha(np.ascontiguousarray(y,dtype='<i8').tobytes()),hash_perm_0=sha(np.ascontiguousarray(perm,dtype='<i8').tobytes()),
        grid=[list(g) for g in grid],modelos=list(MODELOS),folds=10,regla='geometrica; empate +1; norma casi nula falla',kernel='exp(-dist2/(2*p)); p=sigma^2',
        escalado='sin escalado adicional',seleccion='max BACCU media CV10 completa; desempate orden lineal MATLAB: C, p, epsilon ascendentes',
        motor_busqueda='agrupacion exacta de X,y identicos dentro de train; cotas C multiplicidad; fallback completo',
        cpu_time='refit frio original sin agrupar 10 folds; kernel train/test + construccion QP + solve + certificacion + prediccion; excluye metricas',
        tol_fact=cfg.TOL_FACT,tol_gap=cfg.TOL_GAP,hilos=cfg.HILOS,python=platform.python_version(),
        librerias={k:version(k) for k in ('numpy','scipy','pandas','osqp','scikit-learn')},hash_codigo={f:sha((ROOT/f).read_bytes()) for f in files},
        equipo=platform.platform(),procesador=platform.processor(),nombre_equipo=platform.node())

def open_db(path):
    db=sqlite3.connect(path,timeout=30);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS cv (gid INTEGER, modelo TEXT, fold INTEGER, estado TEXT, dato TEXT, PRIMARY KEY(gid,modelo,fold))')
    db.execute('CREATE TABLE IF NOT EXISTS tiempos (gid INTEGER, modelo TEXT, fold INTEGER, estado TEXT, dato TEXT, PRIMARY KEY(gid,modelo,fold))')
    db.execute('CREATE TABLE IF NOT EXISTS sesiones (inicio TEXT, cpu REAL, wall REAL)');db.commit();return db

def save(db,table,gid,m,f,r):
    assert table in ('cv','tiempos')
    with db: db.execute(f'INSERT OR REPLACE INTO {table} VALUES(?,?,?,?,?)',(gid,m,f,r['estado'],json.dumps(r,allow_nan=False,ensure_ascii=False)))

def estado(folder,db,total,stage,**extra):
    done,ok=db.execute("SELECT count(*),coalesce(sum(estado='OK'),0) FROM cv").fetchone()
    times=db.execute("SELECT count(*),coalesce(sum(estado='OK'),0) FROM tiempos").fetchone()
    jwrite(folder/'estado.json',dict(Estado=stage,Esperados=total,Guardados=done,Validos=ok,Fallidos=done-ok,Pendientes=total-done,Refits_registrados=times[0],Refits_validos=times[1],fecha=datetime.now().isoformat(timespec='seconds'),**extra))

def kernel(X,tr,te,p):
    ram=16.*len(tr)**2*8/1024**3
    if ram>cfg.RAM_MAX_GB:raise MemoryError(f'RAM estimada {ram:.2f} GB > limite {cfg.RAM_MAX_GB}. No se reduce la base.')
    K=rbf_kernel(X[tr],X[tr],gamma=1/(2*p));K=(K+K.T)*.5
    T=rbf_kernel(X[te],X[tr],gamma=1/(2*p))
    if not np.isfinite(K).all() or not np.isfinite(T).all():raise ValueError('Gram no finito')
    return K,T

def medir(ps,ms,T,yt,eps,c):
    a=ps.resolver(eps,c,cfg.TOL_FACT,cfg.TOL_GAP);b=ms.resolver(eps,c,cfg.TOL_FACT,cfg.TOL_GAP)
    pred,score=predecir(T,a,b)
    return pred,score,a.diag,b.diag

def metricas(pred,score,y):
    return dict(BACCU=float(balanced_accuracy_score(y,pred)),ACCU=float(accuracy_score(y,pred)),AUC=float(roc_auc_score(y,score)),F1=float(f1_score(y,pred,zero_division=0)))

def evaluate(ps,ms,T,yt,eps,c):
    start=time.process_time();wall=time.perf_counter()
    try:
        pred,score,a,b=medir(ps,ms,T,yt,eps,c)
        cpu=time.process_time()-start;elapsed=time.perf_counter()-wall
        return dict(estado='OK',**metricas(pred,score,yt),CPU_busqueda_s=cpu,Wall_busqueda_s=elapsed,plano_positivo=a,plano_negativo=b)
    except FalloNumerico as e:return dict(estado='FALLIDA',causa=str(e),CPU_busqueda_s=time.process_time()-start,Wall_busqueda_s=time.perf_counter()-wall)

def parametros(gid,grid):
    p,eps,c=grid[gid-1]
    return dict(config_id=gid,p_kernel=p,sigma=float(np.sqrt(p)),gamma=1/(2*p),epsilon=eps,C=c,C1=c,C2=c,C3=c,C4=c)

def agregar(b,db,grid):
    hist=[];fallos=[]
    rows=db.execute('SELECT gid,modelo,fold,estado,dato FROM cv ORDER BY gid,modelo,fold')
    for (gid,m),g in itertools.groupby(rows,key=lambda r:(r[0],r[1])):
        rr=list(g);ok=[json.loads(r[4]) for r in rr if r[3]=='OK'];n=len(ok)
        h=dict(Base=NAMES.get(b,b),Modelo=m,**parametros(gid,grid),folds_registrados=len(rr),folds_validos=n,folds_fallidos=len(rr)-n,Estado='OK' if n==10 and len(rr)==10 else 'INCOMPLETA' if len(rr)<10 else 'FALLIDA')
        for k in ('BACCU','ACCU','AUC','F1','CPU_busqueda_s','Wall_busqueda_s'):
            v=[x[k] for x in ok];h[k+'_media']=float(np.mean(v)) if v else np.nan;h[k+'_de']=float(np.std(v,ddof=1)) if len(v)>1 else np.nan
        hist.append(h)
        for r in rr:
            if r[3]!='OK':fallos.append(dict(Base=h['Base'],Modelo=m,**parametros(gid,grid),fold=r[2],causa=json.loads(r[4])['causa']))
    return hist,fallos

def exportar_busqueda(folder,b,db,grid):
    hist,fallos=agregar(b,db,grid)
    csvwrite(folder/'historial_CV10_configuraciones.csv',pd.DataFrame(hist))
    csvwrite(folder/'incidencias.csv',pd.DataFrame(fallos,columns=['Base','Modelo','config_id','p_kernel','sigma','gamma','epsilon','C','C1','C2','C3','C4','fold','causa']))
    return hist

def select_best(hist,metric='BACCU'):
    out=[]
    for m in MODELOS:
        valid=[r for r in hist if r['Modelo']==m and r['Estado']=='OK']
        if valid:out.append(min(valid,key=lambda r:(-r[metric+'_media'],r['C'],r['p_kernel'],r['epsilon'])))
    return out

def finalizar(folder,b,db,grid,X,y,folds,piloto):
    total=2*len(grid)*10
    if db.execute('SELECT count(*) FROM cv').fetchone()[0]!=total:raise RuntimeError('Rejilla incompleta')
    hist=exportar_busqueda(folder,b,db,grid); winners=select_best(hist)
    csvwrite(folder/'mejores_ACCU_CV10.csv',pd.DataFrame(select_best(hist,'ACCU')))
    if piloto:
        if len(winners)!=2:raise RuntimeError('Piloto sin 10 folds válidos para ambos modelos: revisar incidencias')
        csvwrite(folder/'mejores_BACCU_PILOTO_NO_TESIS.csv',pd.DataFrame(winners))
        estado(folder,db,total,'PILOTO_APROBADO');print('PILOTO APROBADO (no usar para tesis)');return
    estado(folder,db,total,'MIDIENDO_CPU')
    bestfolds=[];timefolds=[];summary=[]
    for w in winners:
        gid,m=w['config_id'],w['Modelo'];p,eps,c=grid[gid-1]
        print(f'{b} {m}: mejor BACCU={w["BACCU_media"]:.6f}, p={p}, eps={eps}, C={c}. Midiendo CPU en frio.',flush=True)
        for fold,(tr,te) in enumerate(folds,1):
            raw=db.execute('SELECT dato FROM cv WHERE gid=? AND modelo=? AND fold=?',(gid,m,fold)).fetchone()[0]
            r=json.loads(raw);bestfolds.append(dict(Base=w['Base'],Modelo=m,fold=fold,**parametros(gid,grid),**r))
            previous=db.execute('SELECT dato FROM tiempos WHERE gid=? AND modelo=? AND fold=?',(gid,m,fold)).fetchone()
            if previous:r=json.loads(previous[0])
            else:
                start=time.process_time();wall=time.perf_counter()
                try:
                    K,T=kernel(X,tr,te,p);ps=Problema(K,y[tr],1,m=='NPSVM_mod');ms=Problema(K,y[tr],-1,m=='NPSVM_mod')
                    pred,score,a,bb=medir(ps,ms,T,y[te],eps,c)
                    cpu=time.process_time()-start;elapsed=time.perf_counter()-wall
                    r=dict(estado='OK',CPU_time_s=cpu,Wall_time_s=elapsed,CPU_QP_s=a['CPU_QP_s']+bb['CPU_QP_s'],**metricas(pred,score,y[te]))
                except FalloNumerico as e:r=dict(estado='FALLIDA',causa=str(e))
                finally:
                    # Libera objetos entre folds; no conservar factorizaciones densas.
                    for key in ('ps','ms','K','T'):
                        if key=='ps':ps=None
                        elif key=='ms':ms=None
                        elif key=='K':K=None
                        else:T=None
                save(db,'tiempos',gid,m,fold,r)
            timefolds.append(dict(Base=w['Base'],Modelo=m,fold=fold,**parametros(gid,grid),**r))
            estado(folder,db,total,'MIDIENDO_CPU')
        t=[r for r in timefolds if r['Modelo']==m and r['config_id']==gid and r['estado']=='OK']
        row=w.copy();row['CPU_folds_validos']=len(t);row['CPU_time_s']=float(np.mean([r['CPU_time_s'] for r in t])) if len(t)==10 else np.nan;row['CPU_time_de_s']=float(np.std([r['CPU_time_s'] for r in t],ddof=1)) if len(t)==10 else np.nan
        row['CPU_QP_s']=float(np.mean([r['CPU_QP_s'] for r in t])) if len(t)==10 else np.nan
        row['BACCU_refit']=float(np.mean([r['BACCU'] for r in t])) if len(t)==10 else np.nan;row['ACCU_refit']=float(np.mean([r['ACCU'] for r in t])) if len(t)==10 else np.nan
        row['delta_BACCU_refit_menos_busqueda']=row['BACCU_refit']-w['BACCU_media']
        row['delta_ACCU_refit_menos_busqueda']=row['ACCU_refit']-w['ACCU_media']
        row['BACCU_pct']=100*w['BACCU_media'];row['ACCU_pct']=100*w['ACCU_media']
        row['Configuraciones_validas']=sum(h['Modelo']==m and h['Estado']=='OK' for h in hist)
        summary.append(row)
    # Deja filas explícitas cuando un modelo carece de configuraciones válidas.
    for m in MODELOS:
        if not any(r['Modelo']==m for r in summary):summary.append(dict(Base=NAMES.get(b,b),Modelo=m,Estado='SIN_CONFIG_VALIDAS',Configuraciones_validas=0))
    csvwrite(folder/'mejores_BACCU_CV10_SELECCION.csv',pd.DataFrame(summary));csvwrite(folder/'folds_mejores_BACCU.csv',pd.DataFrame(bestfolds));csvwrite(folder/'CPU_time_mejores_folds.csv',pd.DataFrame(timefolds))
    stage='FINAL_CV10_SELECCION' if all(r['Estado']=='OK' and r.get('CPU_folds_validos')==10 for r in summary) else 'FINAL_INCOMPLETO'
    estado(folder,db,total,stage,Configuraciones_validas=sum(r['Estado']=='OK' for r in hist),Modelos_con_mejor=len(winners))
    print(f'{b}: {stage}',flush=True)

def ejecutar(b,piloto=False,retry=False):
    if b!='Titanic':raise ValueError('Esta version es exclusiva de Titanic')
    grid=PILOT if piloto else GRID;total=len(grid)*2*10
    folder=SALIDA/('PILOTOS_NO_TESIS' if piloto else 'CV10_FORMAL')/b;folder.mkdir(parents=True,exist_ok=True)
    X,y,perm,folds,info=cargar_base(b)
    prot=protocolo(b,X,y,perm,info,grid,piloto);fp=folder/'protocolo.json'
    if fp.exists() and json.loads(fp.read_text(encoding='utf-8'))!=prot:raise RuntimeError('Protocolo/PC/versiones cambiaron. Usa carpeta nueva; no mezclar checkpoints.')
    jwrite(fp,prot);jwrite(folder/'indices_10folds.json',dict(perm_0=perm.tolist(),folds=[dict(fold=i,train=tr.tolist(),test=te.tolist()) for i,(tr,te) in enumerate(folds,1)]))
    db=open_db(folder/'checkpoint.sqlite3');start=time.process_time();wall=time.perf_counter();now=datetime.now().isoformat(timespec='seconds')
    try:
        if retry:
            with db:
                db.execute("DELETE FROM cv WHERE estado='FALLIDA'");db.execute("DELETE FROM tiempos WHERE estado='FALLIDA'")
        existing=set(db.execute('SELECT gid,modelo,fold FROM cv'))
        print(f'{b}: {len(y)} filas; {len(grid)} configuraciones/modelo; {len(existing)}/{total} folds guardados',flush=True)
        estado(folder,db,total,'EN_CURSO')
        for p,group in itertools.groupby(enumerate(grid,1),key=lambda r:r[1][0]):
            configs=list(group)
            for f,(tr,te) in enumerate(folds,1):
                if all((gid,m,f) in existing for gid,_ in configs for m in MODELOS):continue
                K,T,Y,N=kernel_agrupado(X,y,tr,te,p)
                for m in MODELOS:
                    work=[(gid,t) for gid,t in configs if (gid,m,f) not in existing]
                    if not work:continue
                    ps=ProblemaAgrupado(K,Y,1,m=='NPSVM_mod',N);ms=ProblemaAgrupado(K,Y,-1,m=='NPSVM_mod',N)
                    full=None
                    for i,(gid,(_,eps,c)) in enumerate(work,1):
                        r=evaluate(ps,ms,T,y[te],eps,c)
                        if r['estado']!='OK':
                            causa=r['causa']
                            if full is None:
                                KF,TF=kernel(X,tr,te,p)
                                full=(Problema(KF,y[tr],1,m=='NPSVM_mod'),Problema(KF,y[tr],-1,m=='NPSVM_mod'),TF)
                                del KF,TF
                            r=evaluate(*full,y[te],eps,c)
                            r['fallback_motor_original']=True;r['causa_agrupado']=causa
                        save(db,'cv',gid,m,f,r);existing.add((gid,m,f))
                        if i%10==0 or i==len(work):
                            print(f'{b} | p={p:g} | fold {f}/10 | {m} | {len(existing)}/{total} ({100*len(existing)/total:.1f}%)',flush=True);estado(folder,db,total,'EN_CURSO')
                    del ps,ms,full
                del K,T
        finalizar(folder,b,db,grid,X,y,folds,piloto)
    finally:
        with db:db.execute('INSERT INTO sesiones VALUES(?,?,?)',(now,time.process_time()-start,time.perf_counter()-wall))
        sessions=pd.read_sql_query('SELECT * FROM sesiones',db);csvwrite(folder/'tiempo_total_sesiones.csv',sessions)
        db.close()

def resumen():
    SALIDA.mkdir(exist_ok=True);rows=[]
    for b in NOMBRES:
        d=SALIDA/'CV10_FORMAL'/b;f=d/'mejores_BACCU_CV10_SELECCION.csv';s=d/'estado.json'
        if not s.exists() or not f.exists() or json.loads(s.read_text())['Estado'] not in ('FINAL_CV10_SELECCION','FINAL_INCOMPLETO'):continue
        rows.extend(pd.read_csv(f).to_dict('records'))
    df=pd.DataFrame(rows);csvwrite(SALIDA/'RESUMEN_RBF_16_BASES.csv',df)
    print(f'Resumen: {len(rows)}/32 filas base-modelo. No se rellenan pendientes.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',default=cfg.BASE_ELEGIDA);ap.add_argument('--piloto',action='store_true');ap.add_argument('--reintentar-fallidas',action='store_true');ap.add_argument('--resumen',action='store_true');ap.add_argument('--estado',action='store_true');a=ap.parse_args()
    if a.resumen: return resumen()
    b=canon(a.base);bases=(b,)
    if b!='Titanic':raise ValueError('Esta version es exclusiva de Titanic')
    if a.estado:
        for b in bases:
            f=SALIDA/('PILOTOS_NO_TESIS' if a.piloto else 'CV10_FORMAL')/b/'estado.json';print(b, f.read_text() if f.exists() else 'SIN EJECUCION')
        return
    import osqp  # fallo de dependencia antes de cualquier registro
    errors=[]
    with threadpool_limits(limits=cfg.HILOS):
        for b in bases:
            lock=SALIDA/'BLOQUEOS'/f'{b}_{a.piloto}.lock';lock.parent.mkdir(parents=True,exist_ok=True)
            try:
                with FileLock(str(lock),timeout=1):ejecutar(b,a.piloto,a.reintentar_fallidas)
            except KeyboardInterrupt:raise
            except Exception as e:
                print(f'ERROR {b}: {type(e).__name__}: {e}',file=sys.stderr,flush=True);errors.append(b)
                if len(bases)==1:raise
    if not a.piloto:resumen()
    if errors:raise RuntimeError(f'Bases no terminadas: {errors}')

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('INTERRUMPIDO; se conservan checkpoints.');sys.exit(130)
    except Exception as e:print(f'ERROR: {type(e).__name__}: {e}',file=sys.stderr);sys.exit(1)
