from pathlib import Path
import hashlib,json
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from Permutacion_SONAR_profesor import folds_desde_perm
ROOT=Path(__file__).resolve().parent.parent

def sha(a, dtype):return hashlib.sha256(np.ascontiguousarray(a,dtype=dtype).tobytes()).hexdigest()

def cargar_solar(zpath,solar_data_home=None):
    ref=ROOT/'referencias_profesor'
    p1=np.load(ref/'perm_matlab_1.npy',allow_pickle=False)
    if not np.array_equal(np.sort(p1),np.arange(1,1390)):raise ValueError('perm historica invalida')
    perm=p1.astype(np.int64)-1
    prov=json.loads((ref/'permutacion_procedencia.json').read_text())
    if sha(perm,'<i8')!=prov['sha256_perm_0']:raise ValueError('hash de perm historica incorrecto')
    old=json.loads((ROOT/'auditoria_anterior/protocolo.json').read_text(encoding='utf-8'))
    with ZipFile(zpath) as z:
        catalogo=pd.read_csv(z.open('Bases_Tesis_16_Colab/datos/10_Solar.csv')).y.to_numpy(dtype=np.int64)
    if sha(catalogo,'<i8')!=old['sha256_y']:raise ValueError('etiquetas del catalogo cambiaron')
    original=ROOT/'datos_originales/x18data.mat'
    if original.is_file():
        mat=loadmat(original)
        if not {'X','Y'}<=set(mat):raise ValueError('x18data.mat debe contener X,Y, no es un MAT de resultados')
        x=np.asarray(mat['X'],dtype=np.float64);y=np.asarray(mat['Y']).ravel()
        if not np.array_equal(np.unique(y),[-1,1]):raise ValueError('MAT original: Y debe estar en -1,+1; no se recodifica sin autorizacion')
        y=y.astype(np.int64)
        if 'perm' in mat and not np.array_equal(np.asarray(mat['perm']).ravel(),p1):raise ValueError('perm del MAT de datos no coincide con la perm historica; consultar al profesor')
        fuente='MAT_DATOS_ORIGINAL_APORTADO_x18data';mat_hash=hashlib.sha256(original.read_bytes()).hexdigest()
    else:
        from imblearn.datasets import fetch_datasets
        ds=fetch_datasets(filter_data=('solar_flare_m0',),shuffle=False,data_home=str(solar_data_home or ROOT/'cache_solar'))['solar_flare_m0']
        x=np.asarray(ds.data,dtype=np.float64); raw=np.asarray(ds.target).ravel(); clases,n=np.unique(raw,return_counts=True)
        if len(clases)!=2:raise ValueError('Solar no binaria')
        y=np.where(raw==clases[np.argmin(n)],1,-1).astype(np.int64)
        if x.shape!=(1389,32) or sha(x,'<f8')!=old['sha256_x'] or sha(y,'<i8')!=old['sha256_y']:raise ValueError('Benchmark distinto a corrida anterior; NO usar perm hasta identificar origen')
        fuente='BENCHMARK_IMBLEARN_VERIFICADO_ANTERIOR_EQUIVALENCIA_MAT_PENDIENTE';mat_hash=None
    if x.ndim!=2 or x.shape[0]!=1389 or y.shape!=(1389,) or not np.isfinite(x).all() or int((y==1).sum())!=68 or int((y==-1).sum())!=1321:raise ValueError('Solar X/Y no cumplen dimensiones o clases esperadas')
    folds=folds_desde_perm(y,perm,10)
    info=dict(Base='Solar',origen='MAT_resultados_Julio_5_archivos_perm_identica_indice_0',fuente_XY=fuente,sha256_mat=mat_hash,sha256_X=sha(x,'<f8'),sha256_Y=sha(y,'<i8'),sha256_perm_0=sha(perm,'<i8'),n=len(y),p=x.shape[1],etiquetas_iguales_catalogo=bool(np.array_equal(y,catalogo)),mat_original_disponible=original.is_file(),X_igual_corrida_anterior=sha(x,'<f8')==old['sha256_x'],folds=[dict(fold=i,train_idx_0=tr.tolist(),test_idx_0=te.tolist(),n_train=len(tr),n_test=len(te),n_pos=int(sum(y[te]==1)),n_neg=int(sum(y[te]==-1))) for i,(tr,te) in enumerate(folds,1)])
    return dict(X=x,y=y,perm=perm,folds=folds,info=info)
