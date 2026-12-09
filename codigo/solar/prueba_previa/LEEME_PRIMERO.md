# Solar: corrección de particiones y prueba dirigida

1. Descomprime todo el ZIP en una carpeta NUEVA. No copies checkpoints anteriores.
2. Instala con `INSTALAR.bat` (Python 3.12). No reinstales dependencias mientras una ejecución está activa.
3. Si tienes el archivo original de Julio `x18data.mat` (X,Y), colócalo en `datos_originales/`. Los MAT de resultados no contienen X,Y. Sin el archivo se descargará el benchmark imbalanced-learn, verificando que su X e Y tengan exactamente los hashes de la corrida anterior. Se utiliza la permutación histórica en ambos casos, sin semilla nueva.
4. Ejecuta `PRUEBA_DIRIGIDA.bat`. Se evalúan las 6 selecciones históricas lineales (3 por modelo, 10 folds por selección; 60 ajustes modelo-fold). Envía `diagnostico_solar/comparacion_prueba_dirigida.csv` y `datos_y_folds.json` antes de repetir toda la rejilla. Se comparan métricas anteriores (misma configuración, particiones anteriores), nuevas y del profesor. No exige que los resultados sean iguales ni los modifica para lograr coincidencia.
5. Después de revisar diagnóstico, si el MAT original está presente, `EJECUTAR_SOLAR_LINEAL.bat`, luego `EJECUTAR_SOLAR_RBF.bat`. Cada uno ejecuta 27.000 modelo-folds, con los mismos motores anteriores y salidas nuevas. Sin MAT, las opciones `EJECUTAR_LINEAL_PROVISIONAL.bat` y `EJECUTAR_RBF_PROVISIONAL.bat` requieren decisión explícita de aceptar que no está certificada la equivalencia de X con Julio. No ejecutar ambas a la vez.
6. `COMPRIMIR_RESULTADOS.bat` cuando no haya corridas activas. El ZIP contiene diagnóstico y resultados nuevos, no reemplaza los anteriores.

## Precisiones
- No hay validación externa independiente. Selección separada por BACCU, ACCU, AUC (10 folds completos), desempate MATLAB por C3,C1,epsilon en lineal; C,p,epsilon en RBF. El profesor reporta F1 indefinido como NaN en algunos casos; nuestro F1 conserva zero_division=0. Los tiempos RBF de refit son los de selección BACCU; los otros criterios tienen tiempos de búsqueda, no tiempos equivalentes de refit frío.
- `referencias_profesor/`: cinco MAT de resultados, CSV históricos y funciones MATLAB lineales. Sus permutaciones coinciden. Los resultados RBF históricos incluyen fallos del solver y no sirven como objetivo numérico confiable.
- Los motores `npsvm_solver.py` y `dual_rbf.py` se conservan sin cambios. Python lineal usa CLARABEL con respaldo numérico, no quadprog. El caso de normas casi nulas puede ser sensible al solver, incluso cuando la función objetivo coincide.
- El código se revisó y comprobó sintácticamente. En el entorno de preparación no hay CVXPY/OSQP instalados ni acceso a la matriz original; no se ejecutó el diagnóstico numérico real ni la rejilla. Las nuevas cifras se obtendrán en el PC del usuario.
