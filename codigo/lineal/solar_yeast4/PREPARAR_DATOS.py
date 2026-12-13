"""Recupera matrices y permutaciones de los archivos de la ejecución propia."""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'datos'
SHA_ZIP = '414b1b374cecfc9ab676292b86edf4d123b334d8b8d29a637280a4ea1d04c629'

def sha(a, dtype):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archivo', type=Path, help='Resultados_Solar_Yeast4_Rescate.zip o NPSVM_LINEAL_CLARABEL.zip')
    a = p.parse_args()
    ficha = json.loads((DATA / 'procedencia.json').read_text(encoding='utf-8'))
    datos = {}
    with zipfile.ZipFile(a.archivo) as z:
        if z.testzip() is not None:
            raise RuntimeError('Archivo ZIP corrupto')
        for base in ('Solar','Yeast4'):
            npz = [n for n in z.namelist() if n.endswith('/datos/'+base+'.npz') or n=='datos/'+base+'.npz']
            if len(npz)==1:
                with np.load(io.BytesIO(z.read(npz[0])),allow_pickle=False) as d:
                    X,y,perm=d['X'],d['y'],d['perm_1']
            else:
                if hashlib.sha256(a.archivo.read_bytes()).hexdigest()!=SHA_ZIP:
                    raise RuntimeError('ZIP de respaldo distinto al original')
                n='Resultados_Lineales_MATLAB_CV10_v2/'+base+'/NPSVM_mod/checkpoint_1.mat'
                meta=loadmat(io.BytesIO(z.read(n)),simplify_cells=True)['S']['meta']
                X,y,perm=meta['X'],meta['Y'],meta['perm']
            X=np.asarray(X,dtype='<f8');y=np.asarray(y,dtype='<i8').ravel();perm=np.asarray(perm,dtype='<i8').ravel()
            h={'X':sha(X,'<f8'),'y':sha(y,'<i8'),'perm_1':sha(perm,'<i8')}
            if h!=ficha[base]['hashes']:
                raise RuntimeError(base+': datos o permutación diferentes')
            datos[base]=(X,y,perm)
    for base,(X,y,perm) in datos.items():
        dest=DATA/(base+'.npz')
        tmp=DATA/(base+'.tmp.npz')
        np.savez_compressed(tmp,X=X,y=y,perm_1=perm)
        tmp.replace(dest)
        print(base+': datos y permutación verificados')

if __name__=='__main__':
    main()
