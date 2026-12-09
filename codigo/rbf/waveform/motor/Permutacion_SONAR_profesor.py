"""Permutacion de Sonar conforme a CV_Lin_SVM.m de Julio: tst = perm(k:folds:m).
MATLAB 1-based -> Python 0-based, test=perm[k::K], train=setdiff(0:m,test).
"""
from __future__ import annotations
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np
from scipy.io import loadmat

RUTA_MAT = 'Bases_Tesis_16_Colab/fuentes/mat/sonar.mat'
METODO = 'CV_Lin_SVM_matlab_perm_k_10_m_v1'


def normalizar_perm(mat_perm, m):
    """Regla de Julio: perm en MAT se pasa de MATLAB 1-based a Python 0-based.

    Si falta o tiene longitud distinta, genera con np.random.default_rng(1).
    El RNG de NumPy NO reproduce bit-a-bit rng(1,'twister') de MATLAB.
    """
    if mat_perm is None or np.size(mat_perm) != m:
        return np.random.default_rng(1).permutation(m).astype(np.int64), 'generada_en_numpy_con_semilla_1'
    ar=np.asarray(mat_perm).ravel()
    if not np.issubdtype(ar.dtype,np.number) or np.any(~np.isfinite(ar)) or np.any(ar!=np.floor(ar)):
        raise ValueError('perm en .mat no es un vector válido de índices enteros')
    p=ar.astype(np.int64)-1
    if not np.array_equal(np.sort(p),np.arange(m,dtype=np.int64)):
        raise ValueError('perm no es permutación válida de 1,...,m en base MATLAB')
    return p,'extraida_de_sonar.mat_y_convertida_a_indice_0'


def cargar_perm_sonar(zip_path, ficha_sonar):
    """Verifica que X,Y del MAT coinciden exactamente con las filas usadas por el modelo."""
    with ZipFile(zip_path) as z:
        if RUTA_MAT not in z.namelist():
            raise ValueError(f'Falta el MAT original: {RUTA_MAT}')
        raw=z.read(RUTA_MAT)
    m=loadmat(BytesIO(raw))
    x=np.asarray(m['X'],dtype=float)
    y=np.asarray(m['Y']).ravel().astype(np.int64)
    data=ficha_sonar
    if x.shape!=data['X'].shape or not np.allclose(x,data['X'].to_numpy(dtype=float),rtol=0,atol=1e-12):
        raise ValueError('El X del MAT y el X del CSV no coinciden en orden: no se puede utilizar perm')
    if not np.array_equal(y,data['y']):
        raise ValueError('Las etiquetas Y del MAT y CSV no coinciden en orden: no se puede utilizar perm')
    perm,origen=normalizar_perm(m.get('perm'),len(y))
    return perm,{'origen':origen,'metodo_de_folds':METODO,
                 'hash_perm_indices_0':hashlib.sha256(perm.tobytes()).hexdigest(),
                 'hash_mat_original':hashlib.sha256(raw).hexdigest(),
                 'semilla_para_perm_faltante':1,
                 'reproduccion_MATLAB_exacta_de_folds_confirmada':True}


def folds_desde_perm(y, perm, k, disponibles=None):
    """Mismo reparto que CV_Lin_SVM.m: `tst = perm(k:folds:m)`.

    Se conserva el argumento 'disponibles' solo para compatibilidad y se
    prohíben subconjuntos internos: MATLAB hace una única CV de K folds.
    """
    y=np.asarray(y,dtype=np.int64).ravel()
    perm=np.asarray(perm,dtype=np.int64).ravel()
    n=len(y)
    if not np.array_equal(np.sort(perm),np.arange(n)):
        raise ValueError('perm no es una permutación 0..m-1')
    if k<2 or k>n:
        raise ValueError('Número de folds inválido')
    if disponibles is not None and not np.array_equal(np.sort(disponibles),np.arange(n)):
        raise ValueError('CV anidada no pertenece al protocolo CV_Lin_SVM.m')
    folds=[]
    for j in range(k):
        test=perm[j::k].copy()  # MATLAB: perm(k:folds:m), k=1..folds
        train=np.setdiff1d(np.arange(n,dtype=np.int64),test,assume_unique=True)
        if set(np.unique(y[test]))!={-1,1} or set(np.unique(y[train]))!={-1,1}:
            raise ValueError(f'Fold MATLAB {j+1} carece de ambas clases; BACCU no definido')
        folds.append((train,test))
    all_test=np.concatenate([te for _,te in folds])
    if not np.array_equal(np.sort(all_test),np.arange(n)):
        raise ValueError('No se cubrieron todas las observaciones una vez')
    return folds
