"""Solar lineal: CV10 y rejilla de EJECUCION_LINEAL.m, con QP nativo Python."""
from pathlib import Path
import argparse, importlib.metadata, json, platform, sqlite3, sys, time, zipfile
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from filelock import FileLock

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'motor'))
from solar_datos import cargar_solar
from npsvm_primal_qp import ajustar_predecir
from ejecutar import db_open, valores, guardar_db, guardar_json, sha_file, exportar_csv, finalizar, resumir_estado

OUT=ROOT/'resultados_nuevos'/'LINEAL_MATLAB_PORT'
MODELOS=('NPSVM','NPSVM_mod')
GRID=tuple((e,c1,c3) for c3 in (2.**i for i in range(-7,8)) for c1 in (2.**i for i in range(-7,8)) for e in (.05,.1,.2,.3,.4,.5))
HASHES=('1e0bd894caa88befe07299c58294eb48cd5c4d49dabaabe9a35d166363c2c98e','d5593ab2a9325863fa3ae5a2a814b56b8eb47c73ac4ee3b6f686bfcea1e99056','1dcbe717114b2763d2acd967279f7b53856dd8110f819d94e646edec295f4ed2')
assert len(GRID)==1350 and len(set(GRID))==1350 and GRID[72]==(.05,32.,2.**-7)


def protocolo(d,modo):
    info=d['info']
    actual=tuple(info[k] for k in ('sha256_X','sha256_Y','sha256_perm_0'))
    if actual!=HASHES: raise RuntimeError('X, Y o perm no coinciden con la corrida MATLAB de referencia')
    files=['ejecutar_lineal_matlab.py','motor/npsvm_primal_qp.py','ejecutar.py','motor/solar_datos.py','motor/Permutacion_SONAR_profesor.py','referencias_profesor/perm_matlab_1.npy','requirements.txt']
    return dict(version='SOLAR_LINEAL_MATLAB_PORT_001',modo=modo,base='Solar',solver='Clarabel QP directo; no MATLAB quadprog',datos=info,grid=[list(x) for x in GRID],archivos={p:sha_file(ROOT/p) for p in files},python=platform.python_version(),plataforma=platform.platform(),dependencias={p:importlib.metadata.version(p) for p in ('numpy','scipy','scikit-learn','pandas','clarabel','cvxpy','threadpoolctl','filelock','imbalanced-learn')},criterio='maximo BACCU/ACCU/AUC independientes; diez folds; primer ID en empate',sin_semilla=True)


def evaluar(cid,modelo,pars,folds):
    e,c1,c3=pars
    detalle=[]
    t0=time.perf_counter()
    for k,(xt,yt,xv,yv) in enumerate(folds,1):
        try:
            yp,score,p,cpu,wall=ajustar_predecir(xt,yt,xv,e,c1,c3,modelo=='NPSVM_mod')
            tp,tn,fp,fn=(int(v.sum()) for v in ((yv==1)&(yp==1),(yv==-1)&(yp==-1),(yv==-1)&(yp==1),(yv==1)&(yp==-1)))
            sens,spec=tp/(tp+fn),tn/(tn+fp)
            detalle.append(dict(fold=k,valido=True,BACCU=(sens+spec)/2,ACCU=(tp+tn)/len(yv),AUC=float(roc_auc_score(yv,score)),F1=2*tp/(2*tp+fp+fn),F1_original=None if tp==0 else 2*tp/(2*tp+fp+fn),TIME_s=wall,TIME_CPU_s=cpu,TP=tp,TN=tn,FP=fp,FN=fn,sensibilidad=sens,especificidad=spec,n_test=len(yv),norma_positiva=p[0][2],norma_negativa=p[1][2],sesgo_positivo=p[0][1],sesgo_negativo=p[1][1],norma_casi_nula=min(p[0][2],p[1][2])<=1e-8,detalles_solver=[p[0][3],p[1][3]]))
        except Exception as exc:
            detalle.append(dict(fold=k,valido=False,error=f'{type(exc).__name__}: {exc}'))
    valid=[r for r in detalle if r['valido']]
    out=dict(config_id=cid,Modelo=modelo,Estado='OK' if len(valid)==10 else 'FALLIDA',epsilon=e,C1=c1,C2=c1,C3=c3,C4=c3,folds_validos=len(valid),folds_fallidos=10-len(valid),segundos_transcurridos=time.perf_counter()-t0)
    out['detalle_10folds' if len(valid)==10 else 'detalle_parcial']=detalle
    if len(valid)==10:
        for met in ('BACCU','ACCU','AUC','F1','TIME_s','TIME_CPU_s','sensibilidad','especificidad'):
            a=np.array([r[met] for r in valid]); key=met.removesuffix('_s'); suf='_s' if met.startswith('TIME') else ''
            out[key+'_media'+suf]=float(a.mean());out[key+'_de'+suf]=float(a.std(ddof=1))
    else:
        fail=[r for r in detalle if not r['valido']];out.update(fold_fallido=fail[0]['fold'],error=' | '.join(f"fold {r['fold']}: {r['error']}" for r in fail))
    return out


def ejecutar(dest,modo):
    print('Verificando datos y permutación histórica de Solar...',flush=True)
    d=cargar_solar(ROOT/'Bases_Tesis_16_Colab.zip',ROOT/'cache_solar')
    p=protocolo(d,modo);dest.mkdir(parents=True,exist_ok=True)
    meta=dest/'protocolo.json'; dbpath=dest/'checkpoint.sqlite3'
    if meta.exists():
        if json.loads(meta.read_text(encoding='utf-8'))!=p: raise RuntimeError('Cambió el protocolo; no mezclar checkpoints.')
    else:
        if dbpath.exists(): raise RuntimeError('Checkpoint sin protocolo; no mezclar resultados.')
        guardar_json(meta,p)
    guardar_json(dest/'indices_10folds.json',d['info']['folds'])
    X,y=d['X'],d['y']; folds=[(X[tr],y[tr],X[te],y[te]) for tr,te in d['folds']]
    nmax=1 if modo=='PILOTO' else len(GRID)
    db=db_open(dbpath)
    try:
        rows=valores(db)
        if any(cid>nmax for cid,_ in rows): raise RuntimeError('Checkpoint incompatible con el modo')
        print(f'Solar | {modo} | {len(rows)}/{2*nmax} configuraciones registradas',flush=True)
        with threadpool_limits(limits=1):
            for cid,pars in enumerate(GRID[:nmax],1):
                for m in MODELOS:
                    if (cid,m) in rows: continue
                    r=evaluar(cid,m,pars,folds);guardar_db(db,r);rows[cid,m]=r
                    print(f'{m} | {cid}/{nmax} | folds={r["folds_validos"]}/10 | BACCU={r.get("BACCU_media",float("nan")):.4f}',flush=True)
                if cid==1 or cid%10==0 or cid==nmax: resumir_estado(dest,db,'Solar',modo)
        details=[]
        for (cid,m),r in sorted(rows.items()):
            for f in r.get('detalle_10folds',r.get('detalle_parcial',[])):
                details.append(dict(config_id=cid,Modelo=m,**{k:v for k,v in f.items() if k!='detalles_solver'}))
        exportar_csv(dest/'detalle_10folds.csv',details)
        if modo=='FORMAL': finalizar(dest,db,'Solar',modo)
        else:
            ok=all(r['Estado']=='OK' for r in rows.values())
            resumir_estado(dest,db,'Solar',modo,'PRUEBA_COMPLETA' if ok else 'PRUEBA_CON_INCIDENCIAS')
            if not ok: raise RuntimeError('Piloto con incidencias; revisar detalle_10folds.csv')
            print('Piloto completo. No es resultado definitivo.')
    finally: db.close()


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    g=pa.add_mutually_exclusive_group();g.add_argument('--prueba',action='store_true');g.add_argument('--estado',action='store_true');g.add_argument('--comprimir',action='store_true')
    a=pa.parse_args();modo='PILOTO' if a.prueba else 'FORMAL';dest=OUT/modo
    if a.estado:
        p=dest/'checkpoint.sqlite3'
        if not p.exists(): print('SIN EJECUCIÓN FORMAL');return
        with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as db:
            for row in db.execute('SELECT modelo,estado,count(*) FROM ejecuciones GROUP BY modelo,estado'): print(*row)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/(modo+'.lock')),timeout=0):
        if a.comprimir:
            if not (dest/'checkpoint.sqlite3').exists(): raise RuntimeError('No hay ejecución formal')
            nombre=OUT/'Resultados_Solar_LINEAL_MATLAB_PORT.zip'
            with zipfile.ZipFile(nombre,'w',zipfile.ZIP_DEFLATED) as z:
                for f in sorted(dest.rglob('*')):
                    if f.is_file(): z.write(f,f.relative_to(OUT))
                for f in ('ejecutar_lineal_matlab.py','motor/npsvm_primal_qp.py','LEEME_PRIMERO.md'):
                    z.write(ROOT/f,f)
            print(nombre);return
        ejecutar(dest,modo)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nInterrumpido. Checkpoints conservados.');sys.exit(130)
