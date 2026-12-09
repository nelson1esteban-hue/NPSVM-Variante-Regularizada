from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from ejecutar_rbf import SALIDA,ROOT,resumen
from filelock import FileLock,Timeout
from contextlib import ExitStack
from ejecutar_rbf import NOMBRES

def main():
    if not SALIDA.exists():raise RuntimeError('Todavía no hay resultados')
    with ExitStack() as stack:
        for b in NOMBRES:
            p=SALIDA/'BLOQUEOS'/f'{b}_False.lock';p.parent.mkdir(exist_ok=True,parents=True);stack.enter_context(FileLock(str(p),timeout=1))
        resumen()
        dst=ROOT/'Resultados_RBF_Independientes.zip';tmp=dst.with_suffix('.tmp')
        with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=6) as z:
            for p in SALIDA.rglob('*'):
                if p.is_file() and not p.name.endswith(('.lock','-wal','-shm','.tmp')) and 'PILOTOS_NO_TESIS' not in p.parts:z.write(p,p.relative_to(ROOT))
        tmp.replace(dst);print('ZIP:',dst)
if __name__=='__main__':main()
