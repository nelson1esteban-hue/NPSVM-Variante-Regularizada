"""Opcional, después de calcular tus resultados. Lee referencias únicamente para comparación descriptiva."""
import argparse,io,zipfile,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from ejecutar_rbf import SALIDA,NOMBRES,NAMES

def main():
    a=argparse.ArgumentParser();a.add_argument('--original',required=True);a.add_argument('--regularizado',required=True);args=a.parse_args()
    own=pd.read_csv(SALIDA/'RESUMEN_RBF_16_BASES.csv');rows=[]
    for path,model in ((args.original,'NPSVM'),(args.regularizado,'NPSVM_mod')):
        refs={}
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not Path(name).name.startswith('Results_RBF_') or not name.endswith('.mat'):continue
                d=loadmat(io.BytesIO(z.read(name)),simplify_cells=True)
                base=str(d['datasetName']);m=np.asarray(d['meanBACCU']);fail=np.asarray(d['FailedFolds']);acc=np.asarray(d['meanACCU']);eps=np.ravel(d['epsilon_list']);p=np.ravel(d['sigma_values']);c=np.ravel(d['C_values'])
                if int(d['CV'])!=10 or m.shape!=(len(eps),len(p),len(c)):raise ValueError(f'Rejilla desconocida {name}')
                mask=(fail==0)&np.isfinite(m)&np.isfinite(acc)
                if not np.any(mask):continue
                # Ejes epsilon, p, C comprobados en ambos ZIP recibidos.
                k=np.unravel_index(np.argmax(np.where(mask,m,-np.inf).ravel(order='F')),m.shape,order='F')
                perm=np.asarray(d['perm'],dtype='<i8').ravel()-1
                ref=dict(BACCU_Julio=float(m[k]),ACCU_Julio=float(acc[k]),epsilon_Julio=float(eps[k[0]]),p_Julio=float(p[k[1]]),C_Julio=float(c[k[2]]),mat_Julio=str(d['dataFile']),perm_Julio=hashlib.sha256(perm.tobytes()).hexdigest(),archivo_Julio=name,validas_Julio=int(mask.sum()))
                if base in refs:raise ValueError(f'Hay dos referencias válidas para {base}/{model}; separar los ZIP manualmente')
                refs[base]=ref
        for b in NOMBRES:
            name=NAMES.get(b,b);r=own[(own.Base==name)&(own.Modelo==model)]
            if r.empty or name not in refs or r.iloc[0]['Estado']!='OK':continue
            t=r.iloc[0].to_dict();ref=refs[name];prot=json.loads((SALIDA/'CV10_FORMAL'/b/'protocolo.json').read_text(encoding='utf-8'))
            rows.append(dict(Base=name,Modelo=model,BACCU_Python=t['BACCU_media'],ACCU_Python=t['ACCU_media'],C_Python=t['C'],p_Python=t['p_kernel'],epsilon_Python=t['epsilon'],CPU_Python_s=t['CPU_time_s'],**ref,
                delta_BACCU_pp=100*(t['BACCU_media']-ref['BACCU_Julio']),delta_ACCU_pp=100*(t['ACCU_media']-ref['ACCU_Julio']),perm_coincide=prot['hash_perm_0']==ref['perm_Julio'],fuente_Python=prot['fuente'],comparabilidad='PRELIMINAR: verificar X,Y,preprocesamiento,solver y protocolo'))
    pd.DataFrame(rows).to_csv(SALIDA/'COMPARACION_JULIO_PRELIMINAR.csv',index=False,encoding='utf-8-sig');print(f'{len(rows)} comparaciones descriptivas; no certifican equivalencia de datos ni CPU.')
if __name__=='__main__':main()
