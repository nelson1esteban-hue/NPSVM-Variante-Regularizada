"""CV10 lineal Solar / Yeast4, QP explícito con CLARABEL y checkpoint SQLite."""
from pathlib import Path
import argparse, csv, hashlib, importlib.metadata as md, json, platform, sqlite3, sys, time, zipfile
import numpy as np
from scipy.stats import rankdata
from filelock import FileLock
from threadpoolctl import threadpool_limits
from npsvm_solver import ajustar_predecir, matrices_qp, TOL_SOLVER,TOL_FACT,TOL_KKT

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'resultados_nuevos'
BASES=('Solar','Yeast4'); MODELOS=('NPSVM','NPSVM_mod')
GRID=tuple((e,2.**i,2.**j) for j in range(-7,8) for i in range(-7,8) for e in (.05,.1,.2,.3,.4,.5))
METRICAS=('BACCU','ACCU','AUC','F1','F1_original','Sens','Spec','CPU_s','Wall_s')
EXPECTED={'Solar':(1389,32,68,1321),'Yeast4':(1484,8,51,1433)}
assert len(GRID)==1350 and len(set(GRID))==1350


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def sha_array(a,dtype): return hashlib.sha256(np.ascontiguousarray(a,dtype=dtype).tobytes()).hexdigest()
def write_json(p,obj):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def export(p,rows,cols):
    t=p.with_suffix('.tmp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
    t.replace(p)


def cargar(base):
    ficha=json.loads((ROOT/'datos/procedencia.json').read_text(encoding='utf-8'))[base]
    p=ROOT/'datos'/f'{base}.npz'
    with np.load(p,allow_pickle=False) as a: X=a['X']; y=a['y']; perm=a['perm_1']
    n,d,pos,neg=EXPECTED[base]
    if X.shape!=(n,d) or y.shape!=(n,) or perm.shape!=(n,) or not np.isfinite(X).all() or set(y)!=set((-1,1)) or ((y==1).sum(),(y==-1).sum())!=(pos,neg): raise ValueError('Datos no coinciden con las dimensiones/clases originales')
    if not np.array_equal(np.sort(perm),np.arange(1,n+1)):raise ValueError('Permutación inválida')
    hashes={k:sha_array(v,t) for k,v,t in [('X',X,'<f8'),('y',y,'<i8'),('perm_1',perm,'<i8')]}
    if hashes!=ficha['hashes']:raise ValueError('Cambió la matriz, las etiquetas o la permutación')
    folds=[];indices=[]
    for k in range(10):
        te=perm[k::10]-1;tr=np.setdiff1d(np.arange(n),te,assume_unique=True)
        if set(y[te])!={-1,1} or set(y[tr])!={-1,1}:raise ValueError(f'Fold {k+1} sin ambas clases')
        folds.append((X[tr],y[tr],X[te],y[te]))
        indices.append(dict(fold=k+1,train_idx_0=tr.tolist(),test_idx_0=te.tolist(),n_pos=int((y[te]==1).sum()),n_neg=int((y[te]==-1).sum())))
    if not np.array_equal(np.sort(np.concatenate([f['test_idx_0'] for f in indices])),np.arange(n)):raise ValueError('Cobertura CV10 incorrecta')
    return folds,indices,hashes


def referencia(base):
    with (ROOT/'datos/referencia_CV10.csv').open(encoding='utf-8',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['Base']==base]
    if len(rows)!=2 or {r['Modelo'] for r in rows}!=set(MODELOS):raise ValueError('Referencia incompleta')
    for r in rows:
        pars=tuple(float(r[k]) for k in ('epsilon','C1','C3'))
        if GRID[int(r['config_id'])-1]!=pars:raise ValueError('ID de referencia distinto de la rejilla')
    return rows


def metricas(y,yp,score):
    tp,tn,fp,fn=(int(v.sum()) for v in ((y==1)&(yp==1),(y==-1)&(yp==-1),(y==-1)&(yp==1),(y==1)&(yp==-1)))
    sens,spec=tp/(tp+fn),tn/(tn+fp)
    p,n=tp+fn,tn+fp
    auc=float((rankdata(score,method='average')[y==1].sum()-p*(p+1)/2)/(p*n))
    f1=2*tp/(2*tp+fp+fn)
    return dict(BACCU=(sens+spec)/2,ACCU=(tp+tn)/len(y),AUC=auc,F1=f1,F1_original=f1 if tp else None,Sens=sens,Spec=spec,TP=tp,TN=tn,FP=fp,FN=fn)


def evaluar(fold,pars,modelo):
    xt,yt,xv,yv=fold
    yp,score,p,cpu,wall=ajustar_predecir(xt,yt,xv,*pars,modelo=='NPSVM_mod')
    r=dict(valido=1,error='',**metricas(yv,yp,score),CPU_s=cpu,Wall_s=wall,n_test=len(yv),norm_w1=p[0][2],norm_w2=p[1][2],b1=p[0][1],b2=p[1][1],norma_casi_nula=int(min(p[0][2],p[1][2])<=1e-8))
    for i,pl in enumerate(p,1):r.update({f'{k}_{i}':v for k,v in pl[3].items()})
    return r


def db_open(p):
    db=sqlite3.connect(p,timeout=30);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS folds (modelo TEXT,config_id INTEGER,fold INTEGER,payload TEXT NOT NULL,PRIMARY KEY(modelo,config_id,fold))');return db


def resumen(base,folder,db,plan):
    grouped={};detail=[];inc=[]
    for m,c,k,p in db.execute('SELECT modelo,config_id,fold,payload FROM folds ORDER BY modelo,config_id,fold'):
        r=json.loads(p);e,c1,c3=GRID[c-1];row=dict(Base=base,Modelo=m,config_id=c,fold=k,epsilon=e,C1=c1,C2=c1,C3=c3,C4=c3,**r)
        detail.append(row);grouped.setdefault((m,c),[]).append(r)
        if not r['valido']:inc.append(row)
    cols=['Base','Modelo','config_id','fold','epsilon','C1','C2','C3','C4','valido','error',*METRICAS,'TP','TN','FP','FN','n_test','norm_w1','norm_w2','b1','b2','norma_casi_nula']+[f'{v}_{i}' for i in (1,2) for v in ('estado','objetivo','objetivo_dual','violacion','residuo','gap','complementariedad')]
    hist=[]
    for (m,c),fs in grouped.items():
        e,c1,c3=GRID[c-1];ok=[f for f in fs if f['valido']]
        h=dict(Base=base,Modelo=m,config_id=c,epsilon=e,C1=c1,C2=c1,C3=c3,C4=c3,folds_registrados=len(fs),folds_validos=len(ok),folds_fallidos=len(fs)-len(ok),elegible_CV10=int(len(ok)==10))
        for met in METRICAS:
            a=[f[met] for f in ok if f[met] is not None]
            h[met+'_media']=float(np.mean(a)) if a else None;h[met+'_de']=float(np.std(a,ddof=1)) if len(a)>1 else (0. if len(a)==1 else None)
        hist.append(h)
    hc=['Base','Modelo','config_id','epsilon','C1','C2','C3','C4','folds_registrados','folds_validos','folds_fallidos','elegible_CV10']+[met+s for met in METRICAS for s in ('_media','_de')]
    best=[]
    for m in MODELOS:
        good=[r for r in hist if r['Modelo']==m and r['elegible_CV10']]
        if good:
            for met in ('BACCU','ACCU','AUC'):best.append(dict(Seleccion=met,**min(good,key=lambda r:(-r[met+'_media'],r['config_id']))))
    export(folder/'detalle_10folds.csv',detail,cols);export(folder/'incidencias.csv',inc,cols);export(folder/'historial_configuraciones.csv',hist,hc);export(folder/'mejores_CV10.csv',best,['Seleccion']+hc)
    if folder.parent.name=='PRUEBA':
        comp=[]
        for r in referencia(base):
            c=int(r['config_id']);v=next((h for h in hist if h['Modelo']==r['Modelo'] and h['config_id']==c),None)
            value=v['BACCU_media'] if v and v['elegible_CV10'] else None
            comp.append(dict(Base=base,Modelo=r['Modelo'],config_id=c,epsilon=r['epsilon'],C1=r['C1'],C3=r['C3'],BACCU_referencia_pct=float(r['BACCU_pct']),BACCU_CLARABEL_pct=100*value if value is not None else None,delta_pp=100*value-float(r['BACCU_pct']) if value is not None else None,folds_validos=v['folds_validos'] if v else 0))
        export(folder/'comparacion.csv',comp,list(comp[0]))
        for r in comp:print('COMPARACIÓN',r,flush=True)
    state=dict(Base=base,modo=folder.parent.name,folds_registrados=len(detail),folds_planeados=10*len(plan),folds_fallidos=len(inc),configuraciones_completas=sum(h['elegible_CV10'] for h in hist),rejilla_registrada=len(detail)==10*len(plan))
    write_json(folder/'estado.json',state);print(state,flush=True);return state


def ejecutar(base,modo):
    folds,indices,hashes=cargar(base); refs=referencia(base)
    plan=[(r['Modelo'],int(r['config_id'])) for r in refs] if modo=='PRUEBA' else [(m,c) for m in MODELOS for c in range(1,1351)]
    folder=OUT/modo/base;folder.mkdir(parents=True,exist_ok=True)
    proto=dict(base=base,modo=modo,hashes=hashes,grid=[list(v) for v in GRID],plan=[list(v) for v in plan],solver='CLARABEL',tolerancias=[TOL_SOLVER,TOL_FACT,TOL_KKT],python=platform.python_version(),platform=platform.platform(),deps={p:md.version(p) for p in ('numpy','scipy','clarabel','filelock','threadpoolctl')},codigo={p:sha(ROOT/p) for p in ('ejecutar.py','npsvm_solver.py','requirements.txt','datos/referencia_CV10.csv')})
    with FileLock(str(folder/'ejecucion.lock'),timeout=0):
        f=folder/'protocolo.json';dbpath=folder/'checkpoint.sqlite3'
        if f.exists():
            if json.loads(f.read_text(encoding='utf-8'))!=proto:raise RuntimeError('Protocolo cambiado. No mezclar checkpoints. Conserva la carpeta anterior.')
        else:
            if dbpath.exists():raise RuntimeError('Checkpoint sin protocolo')
            write_json(f,proto)
        write_json(folder/'indices_10folds.json',indices)
        db=db_open(dbpath)
        try:
            registrados=set(db.execute('SELECT modelo,config_id,fold FROM folds'))
            if not registrados<={ (m,c,k) for m,c in plan for k in range(1,11)}:raise RuntimeError('Checkpoint incompatible')
            print(f'{base} | {modo} | {len(registrados)}/{len(plan)*10} folds guardados',flush=True)
            with threadpool_limits(limits=1):
                for j,(m,c) in enumerate(plan,1):
                    for k,fold in enumerate(folds,1):
                        if (m,c,k) in registrados:continue
                        try:r=evaluar(fold,GRID[c-1],m)
                        except Exception as exc:r=dict(valido=0,error=f'{type(exc).__name__}: {exc}',n_test=len(fold[3]))
                        with db:db.execute('INSERT INTO folds VALUES (?,?,?,?)',(m,c,k,json.dumps(r,allow_nan=False)))
                        registrados.add((m,c,k))
                        if not r['valido']:print(f'INCIDENCIA {m} config={c} fold={k}: {r["error"]}',flush=True)
                    if modo=='PRUEBA' or j==1 or j%10==0 or j==len(plan):print(f'{base} | {m} | {j}/{len(plan)} configuraciones | {len(registrados)} folds',flush=True)
                    if j%50==0:resumen(base,folder,db,plan)
            state=resumen(base,folder,db,plan)
            return state
        except KeyboardInterrupt:
            resumen(base,folder,db,plan);raise
        finally:db.close()


def verificar():
    for base in BASES:
        f,idx,_=cargar(base);ref=referencia(base)
        # Comprobación de la función objetivo y restricciones con un vector factible conocido.
        X,y,_,_=f[0]
        for clase in (1,-1):
            own,other=X[y==clase],X[y!=clase];a,b,d=len(own),len(other),X.shape[1]
            for reg in (False,True):
                P,q,G,h=matrices_qp(own,other,.05,2.**-7,2.**-7,reg,clase)
                w=np.arange(1,d+1,dtype=float)/(100*d);bias=.2
                u=own@w+bias;v=other@w+bias
                e1=np.maximum(u-.05,0);e2=np.maximum(-u-.05,0);xi=np.maximum(1+clase*v,0)
                z=np.r_[w,bias,e1,e2,xi]
                assert np.max(G@z-h)<1e-10
                assert np.isclose(.5*z@(P@z)+q@z,.5*(w@w+reg*bias*bias)+2.**-7*(e1.sum()+e2.sum()+xi.sum()))
        print(f'{base}: datos, 10 folds, rejilla, matrices QP y referencias OK')
    print('Verificación estructural. No se han ejecutado entrenamientos.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',nargs='?',choices=(*BASES,'Ambas'),default='Ambas');g=p.add_mutually_exclusive_group();g.add_argument('--prueba',action='store_true');g.add_argument('--verificar',action='store_true');g.add_argument('--estado',action='store_true');g.add_argument('--comprimir',action='store_true');a=p.parse_args()
    bases=BASES if a.base=='Ambas' else (a.base,)
    if a.verificar:return verificar()
    if a.estado:
        for modo in ('PRUEBA','FORMAL'):
            for b in bases:
                f=OUT/modo/b/'checkpoint.sqlite3'
                if not f.exists():print(modo,b,'SIN EJECUCIÓN');continue
                with sqlite3.connect(f.resolve().as_uri()+'?mode=ro',uri=True) as db:
                    print(modo,b,list(db.execute('SELECT modelo, count(*) FROM folds GROUP BY modelo')),flush=True)
        return
    if a.comprimir:
        OUT.mkdir(exist_ok=True)
        from contextlib import ExitStack
        with ExitStack() as stack:
            folders=[]
            for modo in ('PRUEBA','FORMAL'):
                for b in bases:
                    f=OUT/modo/b
                    if f.exists():stack.enter_context(FileLock(str(f/'ejecucion.lock'),timeout=0));folders.append(f)
            if not folders:raise RuntimeError('No existen resultados')
            nombre=ROOT/('Resultados_CLARABEL_'+time.strftime('%Y%m%d_%H%M%S')+'.zip')
            with zipfile.ZipFile(nombre,'w',zipfile.ZIP_DEFLATED) as z:
                for f in folders:
                    for pth in sorted(f.iterdir()):
                        if pth.is_file() and not pth.name.endswith(('.lock','.tmp')):z.write(pth,pth.relative_to(ROOT))
                for pth in sorted((ROOT/'datos').iterdir()):z.write(pth,pth.relative_to(ROOT))
                for name in ('ejecutar.py','npsvm_solver.py','requirements.txt','LEEME_PRIMERO.md'):z.write(ROOT/name,name)
            print(nombre)
        return
    import clarabel
    print('CLARABEL',clarabel.__version__)
    for b in bases:ejecutar(b,'PRUEBA' if a.prueba else 'FORMAL')

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('Interrumpido: folds guardados. Repite el mismo comando.');sys.exit(130)
