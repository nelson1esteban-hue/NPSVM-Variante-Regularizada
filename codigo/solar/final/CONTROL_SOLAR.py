from pathlib import Path
import argparse, json, subprocess, sys, zipfile
from filelock import FileLock
from contextlib import ExitStack
ROOT=Path(__file__).resolve().parent

def run(script,*args):
    subprocess.run([sys.executable,'-u',str(ROOT/script),*args],cwd=ROOT,check=True)

def comprobar_final():
    files=[ROOT/'resultados_nuevos/LINEAL_FORMAL/Solar/estado.json',ROOT/'resultados_RBF_INDEPENDIENTE/CV10_FORMAL/Solar/estado.json']
    for p in files:
        print(p.relative_to(ROOT));print(p.read_text(encoding='utf-8') if p.exists() else 'SIN EJECUCION')

def comprimir():
    dest=ROOT/'Resultados_Solar_CORRECCION_JULIO.zip'
    dirs=[ROOT/'diagnostico_solar',ROOT/'resultados_nuevos',ROOT/'resultados_RBF_INDEPENDIENTE']
    locks=[ROOT/'resultados_nuevos/BLOQUEOS/Solar_FORMAL.lock',ROOT/'resultados_RBF_INDEPENDIENTE/BLOQUEOS/Solar_False.lock',ROOT/'resultados_nuevos/BLOQUEOS/Solar_PILOTO.lock',ROOT/'resultados_RBF_INDEPENDIENTE/BLOQUEOS/Solar_True.lock']
    with ExitStack() as stack:
        for l in locks:
            l.parent.mkdir(parents=True,exist_ok=True);stack.enter_context(FileLock(str(l),timeout=0))
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for d in dirs:
                for f in d.rglob('*'):
                    if f.is_file() and f.suffix not in ('.lock','.tmp') and 'BLOQUEOS' not in f.parts:z.write(f,f.relative_to(ROOT))
            for f in ('referencias_profesor/permutacion_procedencia.json','referencias_profesor/perm_matlab_1.npy','LEEME_PRIMERO.md'):
                z.write(ROOT/f,f)
    print(dest)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('accion',choices=('verificar','piloto','lineal','rbf','ambos','retry','estado','comprimir'));a=ap.parse_args()
    if a.accion=='estado':return comprobar_final()
    with FileLock(str(ROOT/'control_solar.lock'),timeout=0):
        if a.accion=='comprimir':return comprimir()
        run('VERIFICAR_SOLAR.py')
        if a.accion=='verificar':return
        if a.accion=='piloto':
            run('ejecutar_rbf_windows.py','--lineal','--base','Solar','--prueba')
            run('ejecutar_rbf_windows.py','--base','Solar','--piloto')
        if a.accion in ('lineal','ambos'):run('ejecutar_rbf_windows.py','--lineal','--base','Solar')
        if a.accion in ('rbf','ambos','retry'):run('ejecutar_rbf_windows.py','--base','Solar',*(['--reintentar-fallidas'] if a.accion=='retry' else []))
        comprobar_final()
        if a.accion=='ambos':comprimir()
if __name__=='__main__':main()
