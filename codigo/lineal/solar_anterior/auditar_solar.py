from pathlib import Path
import csv,sys
ROOT=Path(__file__).resolve().parent
folder=ROOT/('auditoria_anterior' if '--anterior' in sys.argv else 'resultados_nuevos/LINEAL_FORMAL/Solar')
with (folder/'historial_CV10_configuraciones.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
if len(rows)!=2700 or len({(r['Modelo'],r['config_id']) for r in rows})!=2700:raise ValueError('Rejilla incompleta o duplicada')
out=[]
for model in ('NPSVM','NPSVM_mod'):
    good=[r for r in rows if r['Modelo']==model and r['Estado']=='OK' and int(r['folds_validos'])==10]
    if not good:raise ValueError('Sin configuraciones validas: '+model)
    for met,other in [('BACCU_media','ACCU_media'),('ACCU_media','BACCU_media')]:
        winner=min(good,key=lambda r:(-float(r[met]),float(r['C3']),float(r['C1']),float(r['epsilon'])))
        # Para ACCU, misma regla de desempate parametrica; no cambiar resultado principal.
        out.append({'criterio':met,**winner})
        print(f"{model:12s} {met:12s} config={winner['config_id']:4s} BACCU={100*float(winner['BACCU_media']):.4f}% ACCU={100*float(winner['ACCU_media']):.4f}%")
    print('Configuraciones validas:',len(good),'de 1350')
with (folder/'auditoria_seleccion_BACCU_vs_ACCU.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('Referencia clasificador siempre mayoritario (global):',1321/1389*100,'% ACCU; BACCU=50%.')
print('ACCU maximo es diagnostico separado; NO sustituye seleccion por BACCU.')
