from pathlib import Path
from datetime import datetime
import zipfile
root=Path(__file__).resolve().parent
out=root/'resultados_cap6_rbf_formal'
if not (out/'config.json').exists(): raise SystemExit('No se encuentran resultados formales.')
p=root/f'Resultados_Cap6_RBF_{datetime.now():%Y%m%d_%H%M%S}.zip'
with zipfile.ZipFile(p,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.iterdir()):
        if f.is_file() and f.suffix not in ('.tmp','.lock'): z.write(f,arcname=f.relative_to(root))
    for f in ['cap6_rbf.py','requirements.txt','LEEME.txt','referencia_lineal.json']: z.write(root/f,arcname=f)
print(p)
