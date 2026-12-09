"""Diagnostico dirigido antes de ejecutar una rejilla formal; resultados separados."""
from pathlib import Path
import argparse,json,sys,subprocess,zipfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'motor'))
from solar_datos import cargar_solar
from filelock import FileLock

D=ROOT/'diagnostico_solar'; D.mkdir(exist_ok=True)
def cargar():return cargar_solar(ROOT/'Bases_Tesis_16_Colab.zip',ROOT/'cache_solar')
def identidad(d):return {k:d['info'][k] for k in ('sha256_X','sha256_Y','sha256_perm_0','fuente_XY','sha256_mat')}

def diagnostico():
    import ejecutar as lin
    d=cargar();X,y=d['X'],d['y'];info=d['info'];print(info['fuente_XY'],flush=True)
    (D/'datos_y_folds.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    old=pd.read_csv(ROOT/'auditoria_anterior/historial_CV10_configuraciones.csv')
    rows=[]; details=[]
    cache=[(X[tr],y[tr],X[te],y[te]) for tr,te in d['folds']]
    for model in lin.MODELOS:
        files=list((ROOT/'referencias_profesor'/('Results_'+model)/'Linear').glob('Best_Linear*.csv'))
        assert len(files)==1
        refs=pd.read_csv(files[0]);assert set(refs.BestMetric)=={'BACCU','ACCU','AUC'}
        for r in refs.to_dict('records'):
            pars=(float(r['Epsilon']),float(r['C1_value']),float(r['C3_value']));cid=lin.GRID.index(pars)+1
            print(f'{model} | {r["BestMetric"]} | {pars} | 10 folds',flush=True)
            with threadpool_limits(limits=1): result=lin.evaluar(cid,model,pars,cache)
            row=dict(Modelo=model,Seleccion_profesor=r['BestMetric'],config_id=cid,epsilon=pars[0],C1=pars[1],C3=pars[2],Estado=result['Estado'],folds_validos=result['folds_validos'])
            oldr=old[(old.Modelo==model)&(old.config_id==cid)]
            assert len(oldr)==1
            for k in ('BACCU','ACCU','AUC'):
                row[k+'_profesor']=r[k+'_mean'];row[k+'_anterior']=float(oldr.iloc[0][k+'_media']);row[k+'_perm_profesor']=result.get(k+'_media',np.nan);row[k+'_delta_pp']=100*(row[k+'_perm_profesor']-row[k+'_profesor'])
            if result['Estado']!='OK':row['error']=result.get('error')
            rows.append(row);details.append(dict(Seleccion=r['BestMetric'],**result));pd.DataFrame(rows).to_csv(D/'comparacion_prueba_dirigida.csv',index=False,encoding='utf-8-sig')
    (D/'detalle_prueba_dirigida.json').write_text(json.dumps(details,indent=2,allow_nan=False),encoding='utf-8')
    complete=len(rows)==6 and all(r['Estado']=='OK' and r['folds_validos']==10 for r in rows)
    marker=dict(identidad(d),completa=complete,configs=6,folds_validos=sum(r['folds_validos'] for r in rows),nota='Prueba dirigida de hiperparametros del profesor; no es busqueda completa ni valida equivalencia numerica por si sola.')
    (D/'estado_prueba.json').write_text(json.dumps(marker,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows)[['Modelo','Seleccion_profesor','BACCU_profesor','BACCU_perm_profesor','ACCU_profesor','ACCU_perm_profesor','Estado']].to_string(index=False))
    if not complete:raise RuntimeError('Prueba dirigida incompleta; revisar fallos antes de rejilla formal')

def formal(kernel,provisional,retry):
    d=cargar();marker=D/'estado_prueba.json'
    if not marker.exists():raise RuntimeError('Ejecuta PRUEBA_DIRIGIDA.bat primero y revisa comparacion_prueba_dirigida.csv')
    m=json.loads(marker.read_text(encoding='utf-8'))
    if not m['completa'] or any(m.get(k)!=v for k,v in identidad(d).items()):raise RuntimeError('Prueba dirigida ausente, incompleta o realizada con otra matriz/perm; repetir diagnostico')
    if not d['info']['mat_original_disponible'] and not provisional:raise RuntimeError('Falta datos_originales/x18data.mat. Usa solo diagnostico o ejecucion PROVISIONAL explicita; no declarar reproduccion exacta.')
    if kernel=='lineal' and retry:raise RuntimeError('Reintento automatico solo habilitado para RBF; no eliminar registros lineales manualmente')
    print('Ejecucion formal de rejilla. Fuente:',d['info']['fuente_XY'],flush=True)
    cmd=[sys.executable,'-u',str(ROOT/('ejecutar.py' if kernel=='lineal' else 'ejecutar_rbf_windows.py')),'--base','Solar']
    if retry:cmd.append('--reintentar-fallidas')
    subprocess.run(cmd,cwd=ROOT,check=True)

def comprimir():
    dest=ROOT/'Resultados_Solar_PERM_JULIO.zip';paths=[D,ROOT/'resultados_nuevos',ROOT/'resultados_RBF_INDEPENDIENTE']
    # Solo ejecutar cuando no haya ninguna corrida activa. Evita copiar WAL vivo.
    locks=[ROOT/'resultados_nuevos/BLOQUEOS/Solar_FORMAL.lock',ROOT/'resultados_RBF_INDEPENDIENTE/BLOQUEOS/Solar_False.lock']
    for p in locks:p.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(locks[0]),timeout=0),FileLock(str(locks[1]),timeout=0):
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for p in paths:
                for f in p.rglob('*'):
                    if f.is_file() and f.suffix not in ('.lock','.tmp') and 'BLOQUEOS' not in f.parts:z.write(f,f.relative_to(ROOT))
    print(dest)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('accion',choices=('diagnostico','lineal','rbf','comprimir'));ap.add_argument('--provisional',action='store_true');ap.add_argument('--retry',action='store_true');a=ap.parse_args()
    with FileLock(str(ROOT/'control_solar.lock'),timeout=0):
        if a.accion=='diagnostico':diagnostico()
        elif a.accion=='comprimir':comprimir()
        else:formal(a.accion,a.provisional,a.retry)
if __name__=='__main__':main()
