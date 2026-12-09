# Titanic RBF rápido — agrupación exacta

Extraer en una carpeta NUEVA. No mezclar checkpoints del proyecto anterior: la versión y hashes cambian. No borrar ni reemplazar resultados anteriores.

1. Abrir la carpeta que contiene INSTALAR.bat en VS Code.
2. Ejecutar `.\INSTALAR.bat` (Python 3.12).
3. Ejecutar `.\PRUEBA_RAPIDA.bat` (prueba de agrupación, autoprueba original y piloto Titanic; no son resultados de tesis).
4. Ejecutar `.\EJECUTAR_TITANIC.bat` (27.000 evaluaciones de CV10 y 20 refits finales). Repetir el comando para reanudar en el mismo proyecto/equipo/entorno. Si Ctrl+C no detiene OSQP, cerrar terminal; conservar checkpoints.
5. `.\VER_ESTADO.bat` consulta el estado; `.\REINTENTAR_FALLIDAS.bat` reintenta fallos con ejecución detenida.
6. `.\COMPRIMIR_RESULTADOS.bat` con la ejecución detenida; enviar Resultados_RBF_Independientes.zip.

Se mantienen X,Y, perm de titanic.mat, folds, grilla de 1350 configuraciones/modelo, criterio geométrico, tolerancias, selección por BACCU y OSQP. Titanic contiene 2201 filas y 3 características; cada fold agrupa exclusivamente las observaciones de entrenamiento que tienen X e Y idénticos (23–24 grupos). No se elimina ninguna observación: se multiplica la cota dual C por el número de filas del grupo, y se ponderan las pérdidas primales en la certificación. El coeficiente agregado es la suma de los coeficientes del grupo; la matriz Gram, regularización y norma conservan su formulación exacta. La evaluación usa todas las filas de prueba originales. Si la solución agrupada no satisface el certificado, se reintenta con el motor completo original. La búsqueda puede producir pequeñas diferencias numéricas o seleccionar un sesgo óptimo distinto si no es único; no se promete identidad de predicciones. Se conservan los ajustes en frío con el motor completo para CPU time y se exportan diferencias entre BACCU/ACCU de búsqueda y refit; revisar dichas diferencias antes de adoptar los resultados. No comparar los tiempos de búsqueda agrupada con los tiempos de búsqueda del motor original.

Validación local: carga de 10 folds y 24 comparaciones independientes SLSQP (objetivo dual, factibilidad, norma, expansión de coeficientes) sobre datos sintéticos con duplicados, aprobadas. OSQP no estaba instalado en el entorno de preparación: el piloto OSQP y la ejecución formal aún deben ejecutarse en el PC. No se garantiza duración ni convergencia de todas las configuraciones. La búsqueda debería ser considerablemente más rápida por la reducción de dimensiones; el fallback y los refits completos pueden consumir tiempo.
