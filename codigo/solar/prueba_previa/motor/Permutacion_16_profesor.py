"""Carga X,Y y perm de 16 bases. Conserva X,Y de los MAT originales cuando existen.

El CSV es la referencia del catálogo, pero si hay MAT se contrasta fila a fila
sin alterar el orden ni la representación. No se aplica StandardScaler.
Para tres bases numéricas sin MAT, usar datos del CSV y perm NumPy con semilla 1.
Solar: dos fuentes seleccionables: benchmark solar_flare_m0 de imbalanced-learn
(1389 x 32, fuente indicada por Julio), o los archivos UCI entregados por usuario
(codificación one-hot explícita). Se audita cuál fue utilizada; nunca se mezclan.
No se atribuye identidad a la codificación MATLAB x18data.mat ausente.
"""
from __future__ import annotations
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.io import loadmat
from Permutacion_SONAR_profesor import normalizar_perm, folds_desde_perm
import NPSVM_Cap5_auditado as base

ROOT='Bases_Tesis_16_Colab/fuentes/mat/'
MAT_FILES={
    'Sonar':'sonar.mat','Heart':'heart_statlogN.mat','Liver':'bupa_liverN.mat',
    'Iono':'ionosphereN.mat','WBC':'breastcancer.mat','AUS':'australian.mat',
    'DIA':'diabetes.mat','GC':'german_credit.mat','Splice':'splice.mat',
    'Titanic':'titanic.mat','Image':'image.mat','Waveform':'waveformBin.mat',
}
SIN_MAT_NUMERICAS=('Yeast3','Yeast4','Segment0')
NOMBRES=tuple(base.NOMBRES)
METODO='MATLAB_perm_folds_10_20261126'


def cargar(zpath: str|Path, nombre: str, solar_zip: str|Path|None=None,
           solar_fuente: str='uci', solar_data_home: str|Path|None=None):
    if nombre == 'Solar':
        from solar_datos import cargar_solar
        return cargar_solar(zpath, solar_data_home)
    if nombre not in NOMBRES:
        raise ValueError(f'Base desconocida: {nombre}')
    ficha=base.cargar_bases(zpath)[nombre]
    yc=ficha['y'];n=len(yc)
    xcsv=ficha['X']
    mpath=MAT_FILES.get(nombre)
    if nombre=='Solar' and solar_fuente=='imblearn':
        # Benchmark indicado por el enlace de Julio: ID 17, solar_flare_m0.
        # fetch_datasets descarga el archivo .npz preprocesado original de Zenodo.
        try:
            from imblearn.datasets import fetch_datasets
            import imblearn
        except ImportError as exc:
            raise ImportError('Instala imbalanced-learn para usar Solar oficial: pip install imbalanced-learn') from exc
        cache=Path(solar_data_home).resolve() if solar_data_home is not None else None
        data=fetch_datasets(filter_data=('solar_flare_m0',), shuffle=False,
                            data_home=str(cache) if cache is not None else None)
        ds=data['solar_flare_m0']
        x=np.asarray(ds.data,dtype=np.float64)
        raw_y=np.asarray(ds.target).ravel()
        clases,recuentos=np.unique(raw_y,return_counts=True)
        if len(clases)!=2:raise ValueError(f'Solar oficial: se esperaban dos clases, no {clases}')
        # La clase minoritaria se considera +1, conforme al protocolo del capítulo 5.
        minoritaria=clases[np.argmin(recuentos)]
        y=np.where(raw_y==minoritaria,1,-1).astype(np.int64)
        if x.shape!=(1389,32) or (y==1).sum()!=68 or (y==-1).sum()!=1321:
            raise ValueError('Solar oficial no cumple (1389,32) y distribución 68/1321')
        # Reutilizar exactamente la permutacion archivada; no generar otra semilla.
        archivo=Path(__file__).resolve().parent.parent/'auditoria_anterior'/'indices_10folds.json'
        prev=json.loads(archivo.read_text(encoding='utf-8'))
        perm=np.empty(len(y),dtype=np.int64)
        for j,f in enumerate(prev):perm[j::10]=f['test_idx_0']
        ref=json.loads((archivo.parent/'protocolo.json').read_text(encoding='utf-8'))
        for k,arr in [('sha256_x',np.ascontiguousarray(x,dtype=np.float64)),('sha256_y',np.ascontiguousarray(y,dtype=np.int64)),('sha256_perm',perm)]:
            if hashlib.sha256(arr.tobytes()).hexdigest()!=ref[k]:raise ValueError('Solar: no coincide el hash archivado '+k)
        origen='permutacion_archivada_corrida_lineal_anterior_sin_generar_semilla_nueva'
        fuente='IMBLEARN_ZENODO_solar_flare_m0_ID17_1389_32_shuffle_false'
        mat_hash=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
        nombres_columnas=None
        version_fuente=imblearn.__version__
    elif nombre=='Solar' and solar_fuente=='uci':
        # Fuente primaria: los 2 archivos de UCI dentro del ZIP entregado por usuario.
        # Leer sin introducir recodificaciones arbitrarias de clases de Zurich.
        external=Path(solar_zip) if solar_zip else Path(__file__).resolve().parent/'solar_flare_usuario.zip'
        if not external.is_file():
            raise FileNotFoundError(f'No está el ZIP Solar Flare aportado: {external}')
        raw=external.read_bytes()
        rows=[]
        with ZipFile(BytesIO(raw)) as z:
            for fname,n_esperado in [('flare.data1',323),('flare.data2',1066)]:
                if fname not in z.namelist():raise ValueError(f'Solar fuente sin {fname}')
                tramo=[]
                for linea in z.read(fname).decode('latin1').splitlines():
                    linea=linea.strip()
                    if not linea or linea.startswith('*'):continue
                    parts=linea.split()
                    if len(parts)!=13:raise ValueError(f'Fila de Solar con {len(parts)} campos: {linea!r}')
                    tramo.append(parts)
                if len(tramo)!=n_esperado:
                    raise ValueError(f'{fname}: esperábamos {n_esperado} filas y llegaron {len(tramo)}')
                rows.extend(tramo)
        if len(rows)!=1389:raise ValueError('Solar fuente no tiene las 1389 observaciones previstas')
        originales=pd.DataFrame([r[:10] for r in rows],columns=xcsv.columns,dtype=str)
        catalogo=xcsv.astype(str)
        if not originales.equals(catalogo):
            raise ValueError('Solar: las 10 columnas originales difieren del catálogo en filas u orden')
        # Positiva si el recuento de llamaradas M (12a columna, índice 11) es > 0.
        y=np.where(np.array([int(r[11]) for r in rows])>0,1,-1).astype(np.int64)
        if not np.array_equal(y,yc):
            raise ValueError('Solar: definición M>0 incompatible con las etiquetas del catálogo')
        if (y==1).sum()!=68 or (y==-1).sum()!=1321:
            raise ValueError('Solar: distribución binaria inesperada')
        # Todas las variables originales son categóricas, inclusive las codificadas 1/2/3.
        # dummies usa los nombres de categorías observadas, sin asumir distancias ordinales.
        encoded=pd.get_dummies(originales,columns=list(originales.columns),dtype=float)
        if encoded.shape!=(1389,32):
            raise ValueError(f'Solar: esperábamos one-hot (1389,32); obtuvimos {encoded.shape}')
        x=encoded.to_numpy(dtype=np.float64)
        # No tenemos perm de Julio para esta fuente: perm reproducible (pero no MATLAB-bit-a-bit).
        perm=np.random.default_rng(1).permutation(n)
        origen='generada_numpy_default_rng_semilla_1_Solar_UCI_sin_perm_MATLAB'
        fuente='ZIP_USUARIO_flare.data1_mas_flare.data2_1389_onehot_32_M_positive'
        mat_hash=hashlib.sha256(raw).hexdigest()
        nombres_columnas=encoded.columns.tolist()
        version_fuente=None
    elif nombre=='Solar':
        raise ValueError('solar_fuente debe ser imblearn o uci')
    elif mpath:
        with ZipFile(zpath) as z:
            ruta=ROOT+mpath
            if ruta not in z.namelist():raise RuntimeError(f'Archivo MAT requerido no encontrado: {ruta}')
            raw=z.read(ruta)
        M=loadmat(BytesIO(raw))
        x=np.asarray(M.get('X'),dtype=float)
        y=np.asarray(M.get('Y')).ravel().astype(np.int64)
        xc=xcsv.to_numpy(dtype=np.float64)
        if x.shape!=xc.shape or not np.allclose(x,xc,rtol=0,atol=1e-12):
            raise ValueError(f'{nombre}: X del MAT no coincide con CSV en orden/valores')
        if not np.array_equal(y,yc):
            raise ValueError(f'{nombre}: Y del MAT no coincide con CSV en orden/etiquetas')
        perm,origen=normalizar_perm(M.get('perm'),len(y))
        # normalizar_perm viene del módulo Sonar y devuelve una etiqueta fija.
        # La etiqueta describe este archivo, nunca modifica el vector perm.
        if origen == 'extraida_de_sonar.mat_y_convertida_a_indice_0':
            origen=f'extraida_de_{mpath}_y_convertida_a_indice_0'
        fuente='MAT_original_verificado_fila_a_fila'
        mat_hash=hashlib.sha256(raw).hexdigest()
    else:
        if nombre not in SIN_MAT_NUMERICAS:
            raise RuntimeError(f'{nombre}: falta un archivo MAT compatible')
        if len(xcsv.select_dtypes(exclude='number').columns):
            raise ValueError(f'{nombre}: CSV no numérico; evitar codificación implícita')
        x=xcsv.to_numpy(dtype=np.float64)
        y=yc.copy()
        perm=np.random.default_rng(1).permutation(n)
        origen='generada_numpy_default_rng_semilla_1_MAT_NO_DISPONIBLE'
        fuente='CSV_curado_del_paquete_sin_MAT_original'
        mat_hash=None
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('X no finita o de dimensión incorrecta')
    if not np.array_equal(np.unique(y),[-1,1]):raise ValueError('Y no codificada ±1')
    folds=folds_desde_perm(y,perm,10)
    audit=dict(Base=nombre,origen=origen,fuente_XY=fuente,sha256_mat=mat_hash,
       sha256_csv=ficha['hash'], sha256_perm_0=hashlib.sha256(perm.tobytes()).hexdigest(),
       n=int(n),p=int(x.shape[1]),pos=int((y==1).sum()),neg=int((y==-1).sum()),
       matlab_y_numpy_generan_perm_distinta_si_falta=True,
       columnas_onehot_solar=nombres_columnas if nombre=='Solar' else None,
       version_imblearn=version_fuente if nombre=='Solar' else None,
       sha256_X=np.ascontiguousarray(x,dtype=np.float64).tobytes().hex()[:0] + hashlib.sha256(np.ascontiguousarray(x,dtype=np.float64).tobytes()).hexdigest(),
       sha256_Y=hashlib.sha256(np.ascontiguousarray(y,dtype=np.int64).tobytes()).hexdigest(),
       advertencia=('Cuando falta perm, default_rng(1) reproduce Python, no exactamente rng(1,twister) de MATLAB.'),
       folds=[dict(fold=i,train_idx_0=tr.tolist(),test_idx_0=te.tolist(),
           n_train=len(tr),n_test=len(te),n_pos=int(sum(y[te]==1)),n_neg=int(sum(y[te]==-1)))
           for i,(tr,te) in enumerate(folds,1)])
    return dict(X=x,y=y,perm=perm,folds=folds,info=audit)
