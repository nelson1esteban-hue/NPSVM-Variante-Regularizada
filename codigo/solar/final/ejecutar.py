"""Ejecución REESCRITA: NPSVM original vs NPSVM regularizado LINEAL.

Protocolo: 16 bases, 10 folds (test=perm[k::10]), 6 eps x 15 C1 x 15 C3,
2 modelos; misma partición para ambos. Métricas CV usadas para selección:
NO es estimación externa, ni validación cruzada anidada.

Implementación 2026: base SQLite transaccional por configuración, reanudable;
configuraciones fallidas explícitas, solvers de respaldo con verificación KKT.
Este proyecto NO lee ni mezcla checkpoints del código anterior.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score,f1_score
from threadpoolctl import threadpool_limits
from filelock import FileLock,Timeout

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'motor'))
from npsvm_solver import NPSVMLineal
from Permutacion_16_profesor import cargar,NOMBRES
from configuracion import BASE_ELEGIDA,SOLAR_FUENTE

VERSION='SOLAR_PERM_JULIO_LINEAL_002'
ZIP_BD=ROOT/'Bases_Tesis_16_Colab.zip'
SALIDA=ROOT/'resultados_nuevos'
MODELOS=('NPSVM','NPSVM_mod')
EPS=(.05,.1,.2,.3,.4,.5)
CVALS=tuple(2.**i for i in range(-7,8))
GRID=tuple(itertools.product(EPS,CVALS,CVALS))  # (epsilon,C1=C2,C3=C4)
TOTAL=2*len(GRID)


def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):return sha_bytes(Path(p).read_bytes())

def guardar_json(p,obj):
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,p)


def id_protocolo(base,datos,modo):
    archivos=['ejecutar.py','motor/npsvm_solver.py',
              'motor/NPSVM_Cap5_auditado.py','motor/Permutacion_16_profesor.py',
              'motor/Permutacion_SONAR_profesor.py','motor/solar_datos.py','referencias_profesor/perm_matlab_1.npy']
    deps={}
    for lib in ['numpy','pandas','scipy','scikit-learn','cvxpy','clarabel','osqp','scs','imbalanced-learn']:
        try:deps[lib]=importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:deps[lib]='NO_INSTALADO'
    return dict(version=VERSION,base=base,modo=modo,kernel='lineal',
       n=int(len(datos['y'])),p=int(datos['X'].shape[1]),
       sha256_zip_datos=sha_file(ZIP_BD),
       sha256_x=datos['info']['sha256_X'],sha256_y=datos['info']['sha256_Y'],
       sha256_perm=datos['info']['sha256_perm_0'],
       origen_perm=datos['info']['origen'],fuente_XY=datos['info']['fuente_XY'],
       solar_fuente=SOLAR_FUENTE if base=='Solar' else None,
       archivos_sha256={nombre:sha_file(ROOT/nombre) for nombre in archivos},
       python=platform.python_version(),dependencias=deps,folds=10,
       epsilon=EPS,C=CVALS,modelo=MODELOS,
       configuraciones_por_modelo=len(GRID),repeticiones_por_configuracion=10,
       preprocesamiento='ninguno_X_original (Solar codificación fuente)',
       regla_decision='distancia_geometrica_norma_mas_epsilon_maquina',
       criterio_seleccion='BACCU_ACCU_AUC_independientes_media_10folds',
       cv_anidada=False,validacion_externa_independiente=False,
       politica_fallo='alternativas_numéricas verificadas; si no, declarar FALLIDA y continuar',
       nota='No comparar directamente con resultados de otro protocolo sin auditoría.')


def db_open(path):
    db=sqlite3.connect(path,timeout=30)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.execute('''CREATE TABLE IF NOT EXISTS ejecuciones(
      config_id INTEGER NOT NULL, modelo TEXT NOT NULL, estado TEXT NOT NULL,
      resultado TEXT NOT NULL, fecha TEXT NOT NULL,
      PRIMARY KEY(config_id,modelo))''')
    return db


def valores(db):
    rows={}
    for cid,m,st,payload in db.execute('SELECT config_id,modelo,estado,resultado FROM ejecuciones'):
        if not (1<=cid<=len(GRID) and m in MODELOS and st in ('OK','FALLIDA')):
            raise RuntimeError('Registro SQLite inválido')
        r=json.loads(payload)
        if r['config_id']!=cid or r['Modelo']!=m or r['Estado']!=st:
            raise RuntimeError('Registro SQLite incoherente')
        rows[(cid,m)]=r
    return rows


def guardar_db(db,r):
    with db:
        db.execute('INSERT INTO ejecuciones(config_id,modelo,estado,resultado,fecha) VALUES(?,?,?,?,?)',
                   (r['config_id'],r['Modelo'],r['Estado'],json.dumps(r,ensure_ascii=False,allow_nan=False),
                    datetime.now().isoformat(timespec='seconds')))


def evaluar(cid,modelo,pars,folds):
    eps,cown,csep=pars
    detalle=[]
    inicio=time.perf_counter()
    for k,(Xt,yt,Xv,yv) in enumerate(folds,1):
        try:
            m=NPSVMLineal(eps,cown,csep,regularizado=modelo=='NPSVM_mod').fit(Xt,yt)
            scores=m.decision_function(Xv)
            if not np.isfinite(scores).all():raise RuntimeError('Score no finito')
            yp=np.where(scores>=0,1,-1)
            rr=dict(fold=k,BACCU=float(balanced_accuracy_score(yv,yp)),
              ACCU=float(accuracy_score(yv,yp)),AUC=float(roc_auc_score(yv,scores)),
              F1=float(f1_score(yv,yp,zero_division=0)),
              TIME_s=float(m.segundos_entrenamiento_),TIME_CPU_s=float(m.segundos_cpu_),
              TP=int(((yv==1)&(yp==1)).sum()),TN=int(((yv==-1)&(yp==-1)).sum()),
              FP=int(((yv==-1)&(yp==1)).sum()),FN=int(((yv==1)&(yp==-1)).sum()),
              sensibilidad=float(np.mean(yp[yv==1]==1)),especificidad=float(np.mean(yp[yv==-1]==-1)),
              norma_positiva=float(m.planos[0].norma),norma_negativa=float(m.planos[1].norma),
              sesgo_positivo=float(m.planos[0].b),sesgo_negativo=float(m.planos[1].b),
              norma_casi_nula=bool(min(v.norma for v in m.planos)<=1e-8),
              n_test=len(yv),n_pos_test=int((yv==1).sum()),n_neg_test=int((yv==-1).sum()),
              max_gap_kkt=max(v.diagnostico['gap_relativo'] for v in m.planos),
              max_residuo_b=max(v.diagnostico['residuo_b'] for v in m.planos),
              max_residuo_w=max(v.diagnostico['residuo_w_rel'] for v in m.planos),
              max_violacion_primal=max(v.diagnostico['violacion_primal'] for v in m.planos),
              detalles_solver=[v.diagnostico for v in m.planos])
            detalle.append(rr)
        except Exception as exc:
            return dict(config_id=cid,Modelo=modelo,Estado='FALLIDA',epsilon=eps,
                C1=cown,C2=cown,C3=csep,C4=csep,folds_validos=len(detalle),
                fold_fallido=k,error=f'{type(exc).__name__}: {exc}',
                detalle_parcial=detalle,segundos_transcurridos=time.perf_counter()-inicio)
    out=dict(config_id=cid,Modelo=modelo,Estado='OK',epsilon=eps,
             C1=cown,C2=cown,C3=csep,C4=csep,folds_validos=len(detalle),
             detalle_10folds=detalle,segundos_transcurridos=time.perf_counter()-inicio)
    for met in ['BACCU','ACCU','AUC','F1','TIME_s','TIME_CPU_s']:
        arr=np.array([r[met] for r in detalle],dtype=float)
        key={'TIME_s':'TIME','TIME_CPU_s':'TIME_CPU'}.get(met,met)
        out[key+'_media_s' if met.startswith('TIME') else key+'_media']=float(arr.mean())
        out[key+'_de_s' if met.startswith('TIME') else key+'_de']=float(arr.std(ddof=1))
    for k in ['max_gap_kkt','max_residuo_b','max_residuo_w','max_violacion_primal']:
        out[k]=float(max(r[k] for r in detalle))
    return out


def resumir_estado(folder,db,base,mode='FORMAL',mensaje='EN_PROGRESO'):
    records=valores(db)
    n_ok=sum(r['Estado']=='OK' for r in records.values())
    n_fail=sum(r['Estado']=='FALLIDA' for r in records.values())
    estado=dict(Estado=mensaje,Base=base,Modo=mode,configuraciones_registradas=len(records),
                configuraciones_validas=n_ok,configuraciones_fallidas=n_fail,
                configuraciones_totales=TOTAL if mode=='FORMAL' else 2,
                configuraciones_pendientes=(TOTAL if mode=='FORMAL' else 2)-len(records),
                ruta=str(folder))
    guardar_json(folder/'estado.json',estado)
    return estado


def exportar_csv(path,rows):
    df=pd.DataFrame(rows)
    tmp=path.with_suffix(path.suffix+'.tmp')
    df.to_csv(tmp,index=False,encoding='utf-8-sig')
    os.replace(tmp,path)


def finalizar(folder,db,base,modo):
    records=valores(db)
    nmax=len(GRID) if modo=='FORMAL' else 1
    esperadas={(cid,m) for cid in range(1,nmax+1) for m in MODELOS}
    if set(records)!=esperadas:raise RuntimeError('La rejilla no ha sido cubierta completamente')
    allrows=[records[(cid,m)] for cid in range(1,nmax+1) for m in MODELOS]
    flat=[];fallidas=[]
    for r in allrows:
        d={k:v for k,v in r.items() if k not in ('detalle_10folds','detalle_parcial')}
        flat.append(d)
        if r['Estado']=='FALLIDA':fallidas.append(d)
    exportar_csv(folder/'historial_CV10_configuraciones.csv',flat)
    exportar_csv(folder/'incidencias.csv',fallidas)
    mejores=[];folds=[]
    for model in MODELOS:
        good=[r for r in allrows if r['Modelo']==model and r['Estado']=='OK' and r['folds_validos']==10]
        if not good:raise RuntimeError(f'{model}: ninguna configuración completa y verificable')
        winner=min(good,key=lambda r:(-r['BACCU_media'],r['C3'],r['C1'],r['epsilon']))
        mejores.append({k:v for k,v in winner.items() if k not in ('detalle_10folds','detalle_parcial')})
        for f in winner['detalle_10folds']:
            d={k:v for k,v in f.items() if k!='detalles_solver'}
            folds.append(dict(Base=base,Modelo=model,epsilon=winner['epsilon'],C1=winner['C1'],
                              C2=winner['C2'],C3=winner['C3'],C4=winner['C4'],**d))
    independientes=[]
    for met in ('BACCU','ACCU','AUC'):
        for model in MODELOS:
            good=[r for r in allrows if r['Modelo']==model and r['Estado']=='OK' and r['folds_validos']==10]
            w=min(good,key=lambda r:(-r[met+'_media'],r['C3'],r['C1'],r['epsilon']))
            independientes.append(dict(Seleccion=met,**{k:v for k,v in w.items() if k not in ('detalle_10folds','detalle_parcial')}))
    exportar_csv(folder/'mejores_METRICAS_INDEPENDIENTES.csv',independientes)
    exportar_csv(folder/'mejores_BACCU_CV10_SELECCION.csv',mejores)
    exportar_csv(folder/'folds_de_las_mejores_configuraciones.csv',folds)
    final='FINAL_CV10_SELECCION' if not fallidas else 'FINAL_CON_INCIDENCIAS_CV10'
    estado=resumir_estado(folder,db,base,modo,final)
    estado['BACCU_NPSVM']=mejores[0]['BACCU_media']
    estado['BACCU_NPSVM_mod']=mejores[1]['BACCU_media']
    estado['Delta_BACCU_mod_menos_original']=mejores[1]['BACCU_media']-mejores[0]['BACCU_media']
    estado['nota']='BACCU usada para SELECCION sobre los mismos folds; no validación externa.'
    guardar_json(folder/'estado.json',estado)
    a,b=mejores
    tex=('\\begin{table}[H]\n\\centering\n'
       f'\\caption{{{base}: BACCU de NPSVM lineal (CV10 utilizada para seleccion).}}\n'
       f'\\label{{tab:{base.lower()}_bac_npsvm_lineal}}\n'
       '\\begin{tabular}{lcc}\n\\hline\nModelo & BACCU (\\%) & Desv. (pp) \\\\\n\\hline\n'
       f'NPSVM original & {a["BACCU_media"]*100:.2f} & {a["BACCU_de"]*100:.2f} \\\\\n'
       f'NPSVM regularizado & {b["BACCU_media"]*100:.2f} & {b["BACCU_de"]*100:.2f} \\\\\n'
       '\\hline\n\\end{tabular}\n\\end{table}\n')
    (folder/f'tabla_BACCU_{base}.tex').write_text(tex,encoding='utf-8')
    print('\n'+final)
    print(f'BACCU original={100*a["BACCU_media"]:.2f}%, regularizado={100*b["BACCU_media"]:.2f}%')
    print(f'Incidencias: {len(fallidas)} modelo-config; ver incidencias.csv')
    print('Resultados:',folder)
    return estado


def ejecucion(base,modo):
    if base != 'Solar':raise ValueError('Paquete dedicado exclusivamente a Solar')
    # Los datos reproducen las fuentes, el orden y la permutación del proyecto inicial.
    datos=cargar(ZIP_BD,base,solar_fuente=SOLAR_FUENTE,solar_data_home=ROOT/'cache_solar')
    out=SALIDA/('LINEAL_FORMAL' if modo=='FORMAL' else 'PRUEBAS')/base
    out.mkdir(parents=True,exist_ok=True)
    proto=id_protocolo(base,datos,modo)
    ficha=out/'protocolo.json'
    if ficha.exists():
        anterior=json.loads(ficha.read_text(encoding='utf-8'))
        if anterior!=json.loads(json.dumps(proto)):raise RuntimeError('Cambió código, entorno, datos o configuración. NO se mezclan checkpoints. Usa una carpeta nueva.')
    else:guardar_json(ficha,proto)
    idx=out/'indices_10folds.json'
    if not idx.exists():guardar_json(idx,datos['info']['folds'])
    else:
        if json.loads(idx.read_text(encoding='utf-8'))!=datos['info']['folds']:
            raise RuntimeError('Los 10 folds cambiaron. NO mezclar datos')
    X=datos['X'];y=datos['y']
    cache=[(X[tr].copy(),y[tr].copy(),X[te].copy(),y[te].copy()) for tr,te in datos['folds']]
    limite=len(GRID) if modo=='FORMAL' else 1
    db=db_open(out/'checkpoint.sqlite3')
    try:
        rows=valores(db)
        print(f'BASE {base} | {len(y)} observaciones | {X.shape[1]} variables | {modo}')
        print(f'Guardadas: {len(rows)} | Rejilla: {2*limite} modelo-config')
        with threadpool_limits(limits=1):
            for cid in range(1,limite+1):
                pars=GRID[cid-1]
                for model in MODELOS:
                    if (cid,model) in rows:continue
                    try:
                        r=evaluar(cid,model,pars,cache)
                    except KeyboardInterrupt:raise
                    guardar_db(db,r)
                    rows[(cid,model)]=r
                    if r['Estado']=='FALLIDA':
                        print(f'AVISO config={cid}, {model}: FALLIDA (fold {r["fold_fallido"]}). '
                              'Se registra y se continúa; ver incidencias.',flush=True)
                if cid==1 or cid%10==0 or cid==limite:
                    est=resumir_estado(out,db,base,modo)
                    print(f'  Rejilla {cid}/{limite} | guardadas {est["configuraciones_registradas"]}/{2*limite}'
                          f' | incidencias {est["configuraciones_fallidas"]}',flush=True)
        if modo=='FORMAL':
            return finalizar(out,db,base,modo)
        if not all(r['Estado']=='OK' and r['folds_validos']==10 for r in rows.values()):
            raise RuntimeError('Piloto lineal con incidencias; revisar checkpoint antes de continuar')
        print('PRUEBA terminada. Esta carpeta NO sirve para reportar BACCU definitivo.')
        return resumir_estado(out,db,base,modo,'PRUEBA_COMPLETA')
    finally:db.close()


def resumen_global():
    registros=[];finalizados=[];pend=[]
    for nombre in NOMBRES:
        path=SALIDA/'LINEAL_FORMAL'/nombre
        if not (path/'estado.json').exists():pend.append(nombre);continue
        state=json.loads((path/'estado.json').read_text(encoding='utf-8'))
        if state.get('Estado') not in ('FINAL_CV10_SELECCION','FINAL_CON_INCIDENCIAS_CV10'):
            pend.append(nombre);continue
        m=pd.read_csv(path/'mejores_BACCU_CV10_SELECCION.csv')
        if len(m)!=2 or set(m['Modelo'])!=set(MODELOS):raise ValueError(f'Inconsistencia {nombre}')
        for r in m.to_dict('records'):
            registros.append(dict(Base=nombre,Modelo=r['Modelo'],BACCU_media=r['BACCU_media'],
                 BACCU_de=r['BACCU_de'],ACCU_media=r['ACCU_media'],AUC_media=r['AUC_media'],
                 F1_media=r['F1_media'],epsilon=r['epsilon'],C1=r['C1'],C2=r['C2'],
                 C3=r['C3'],C4=r['C4'],Estado=state['Estado'],
                 configuraciones_fallidas=state['configuraciones_fallidas']))
        finalizados.append(nombre)
    path=SALIDA/'RESUMEN_GLOBAL';path.mkdir(parents=True,exist_ok=True)
    exportar_csv(path/'resultados_lineales_nuevos.csv',registros)
    guardar_json(path/'estado_global.json',{'completadas':finalizados,'pendientes':pend})
    print('Bases completas:', ', '.join(finalizados) or '(ninguna)')
    print('Pendientes:',', '.join(pend) or '(ninguna)')
    print('Archivo:',path/'resultados_lineales_nuevos.csv')


def main():
    pa=argparse.ArgumentParser(description='NPSVM lineal NUEVO, 16 bases, CV10')
    pa.add_argument('--base',choices=NOMBRES,default=BASE_ELEGIDA)
    pa.add_argument('--prueba',action='store_true',help='Piloto independiente, no usar para tesis')
    pa.add_argument('--estado',action='store_true',help='Imprimir estado local de la base')
    pa.add_argument('--resumen',action='store_true',help='Consolidar bases terminadas bajo el código NUEVO')
    a=pa.parse_args()
    if a.resumen:return resumen_global()
    if a.estado:
        path=SALIDA/'LINEAL_FORMAL'/a.base/'estado.json'
        print(path.read_text(encoding='utf-8') if path.exists() else 'SIN EJECUCIÓN');return
    lock=SALIDA/'BLOQUEOS'/f'{a.base}_{"PILOTO" if a.prueba else "FORMAL"}.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    try:
        with FileLock(lock,timeout=1):ejecucion(a.base,'PILOTO' if a.prueba else 'FORMAL')
    except Timeout:raise RuntimeError('Esa base ya se está ejecutando en este proyecto')

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('\nINTERRUMPIDO: los checkpoints en SQLite permanecen en disco.');sys.exit(130)
    except Exception as e:
        print('\nERROR:',type(e).__name__+':',e,file=sys.stderr)
        raise
