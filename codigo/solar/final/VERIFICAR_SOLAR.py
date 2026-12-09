"""Verifica identidad de datos, permutacion, rejillas y cobertura; no entrena."""
from pathlib import Path
from scipy.io import loadmat
import sys,json,hashlib,zipfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'motor'))
from solar_datos import cargar_solar,sha
from Permutacion_SONAR_profesor import folds_desde_perm

def verificar(solo_archivos=False):
    p=np.load(ROOT/'referencias_profesor/perm_matlab_1.npy',allow_pickle=False).astype(np.int64)
    assert np.array_equal(np.sort(p),np.arange(1,1390))
    h=sha(p-1,'<i8');prov=json.loads((ROOT/'referencias_profesor/permutacion_procedencia.json').read_text())
    assert h==prov['sha256_perm_0']
    mats=[]
    for f in sorted((ROOT/'referencias_profesor').rglob('*.mat')):
        m=loadmat(f,simplify_cells=True);assert np.array_equal(m['perm'].ravel(),p) and m['CV']==10
        mats.append(dict(archivo=str(f.relative_to(ROOT)),modelo= f.parent.parent.name,hash_archivo=hashlib.sha256(f.read_bytes()).hexdigest(),configs_sin_fallo=int(np.sum(m['FailedFolds']==0)) if 'FailedFolds' in m else None))
    assert len(mats)==5
    with zipfile.ZipFile(ROOT/'Bases_Tesis_16_Colab.zip') as z:y=pd.read_csv(z.open('Bases_Tesis_16_Colab/datos/10_Solar.csv')).y.to_numpy(dtype=np.int64)
    old=json.loads((ROOT/'auditoria_anterior/protocolo.json').read_text());assert sha(y,'<i8')==old['sha256_y'];assert (y==1).sum()==68
    folds=folds_desde_perm(y,p-1,10)
    assert all(np.intersect1d(tr,te).size==0 for tr,te in folds)
    resumen=[dict(fold=i,n_train=len(tr),n_test=len(te),positivos=int((y[te]==1).sum()),negativos=int((y[te]==-1).sum())) for i,(tr,te) in enumerate(folds,1)]
    assert sum(r['n_test'] for r in resumen)==1389
    print(pd.DataFrame(resumen).to_string(index=False))
    print('Permutacion de 5 MAT identica. Etiquetas y cobertura verificadas.')
    if solo_archivos:return
    import ejecutar as lin, ejecutar_rbf as rbf, cvxpy, osqp
    assert len(lin.GRID)==len(rbf.GRID)==1350 and len(set(lin.GRID))==len(set(rbf.GRID))==1350
    assert 'CLARABEL' in cvxpy.installed_solvers()
    d=cargar_solar(ROOT/'Bases_Tesis_16_Colab.zip',ROOT/'cache_solar')
    assert np.array_equal(d['y'],y) and np.array_equal(d['perm'],p-1)
    assert all(np.array_equal(a,c) and np.array_equal(b,e) for (a,b),(c,e) in zip(folds,d['folds']))
    out=ROOT/'diagnostico_solar';out.mkdir(exist_ok=True)
    report=dict(datos=d['info'],mat_referencias=mats,folds_resumen=resumen,configuraciones_por_modelo_kernel=1350,nota='Equivalencia exacta con x18data.mat no acreditada.')
    (out/'verificacion_previa.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PREVERIFICACION APROBADA. X e Y coinciden con hashes anteriores. No se ha entrenado.')
if __name__=='__main__':verificar('--solo-archivos' in sys.argv)
