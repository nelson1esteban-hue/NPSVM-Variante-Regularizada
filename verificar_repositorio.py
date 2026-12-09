"""Verifica los archivos registrados. No entrena modelos ni escribe resultados."""
import csv
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
import sys

root = Path(__file__).resolve().parent

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

with (root / 'documentacion/Inventario.csv').open(encoding='utf-8', newline='') as stream:
    items = list(csv.DictReader(stream))
errors = []
for row in items:
    path = root / row['Ruta']
    if not path.is_file():
        errors.append(f"Falta {row['Ruta']}")
    elif sha256(path) != row['SHA256']:
        errors.append(f"SHA-256 distinto: {row['Ruta']}")
with (root / 'resultados/consolidados/Capitulo_5_Resultados.csv').open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
counts = Counter((row['Kernel'], row['Seleccion'], row['Modelo']) for row in rows)
assert len(rows) == 128 and len(counts) == 8 and set(counts.values()) == {16}, counts
print('Archivos verificados:', len(items))
print('Selecciones de hiperparametros:', len(rows))
values = defaultdict(list)
for row in rows:
    if row['Seleccion'] == 'BACCU':
        values[row['Kernel'], row['Modelo']].append(float(row['BACCU_media']))
for (kernel, model), vals in sorted(values.items()):
    print(f'{kernel} {model}: BACCU media = {100 * sum(vals)/len(vals):.2f}%')
if errors:
    print('\n'.join(errors)); sys.exit(1)
print('Integridad del inventario: OK. No se han repetido los experimentos.')
