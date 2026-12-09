"""Lanzador para Windows: reintenta reemplazos atomicos de archivos de estado.
No modifica ejecutar_rbf.py, sus hashes, los checkpoints ni el protocolo.
"""
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SALIDA = ROOT / 'resultados_RBF_INDEPENDIENTE'


def instalar_reintentos(replace_original, dormir=time.sleep):
    def replace_seguro(src, dst, *args, **kwargs):
        try:
            origen = Path(os.fsdecode(src)).resolve()
            destino = Path(os.fsdecode(dst)).resolve()
            aplica = (destino.is_relative_to(SALIDA)
                      and origen == destino.with_suffix(destino.suffix + '.tmp')
                      and destino.suffix.lower() in ('.json', '.csv'))
        except (TypeError, ValueError, OSError):
            aplica = False
        if not aplica:
            return replace_original(src, dst, *args, **kwargs)
        for i in range(21):
            try:
                return replace_original(src, dst, *args, **kwargs)
            except PermissionError:
                if i == 20:
                    raise
                if i == 0:
                    print(f'Archivo temporalmente bloqueado: {destino.name}. Reintentando...', flush=True)
                dormir(min(0.2 * 2**i, 1.5))
    return replace_seguro


if __name__ == '__main__':
    script = ROOT / 'ejecutar_rbf.py'
    if not script.is_file():
        sys.exit('Copia este lanzador junto a ejecutar_rbf.py en la carpeta del proyecto.')
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.replace = instalar_reintentos(os.replace)
    runpy.run_path(str(script), run_name='__main__')
