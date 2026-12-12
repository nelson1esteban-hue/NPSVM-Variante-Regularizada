# Solar CV10 con la permutación de Julio — ejecución de corrección

## Inicio en Windows / VS Code
1. Extraer el ZIP COMPLETO en una carpeta nueva. Abrir esa carpeta en VS Code.
2. En el terminal PowerShell ejecutar `dir INSTALAR.bat` para confirmar ubicación.
3. Ejecutar ` .\INSTALAR.bat ` una sola vez. Requiere Python 3.12 e internet para dependencias.
4. Ejecutar ` .\VERIFICAR_DATOS.bat `. La primera vez descarga el benchmark de imbalanced-learn; rechaza cualquier cambio de hash de X/Y. No descarga ni reconstruye x18data.mat.
5. Ejecutar ` .\PRUEBA_RAPIDA.bat ` (10 pliegues por cada configuración de piloto). El piloto no sirve para reportar máximos definitivos.
6. Ejecutar ` .\EJECUTAR_AMBOS.bat `. Primero lineal, después RBF, de forma secuencial. Al terminar ambos, crea Resultados_Solar_CORRECCION_JULIO.zip. No ejecutar otros experimentos en paralelo si el PC tiene 8 GB de RAM.
7. Si se interrumpe, ejecutar el mismo BAT de nuevo desde la misma carpeta, sin reinstalar dependencias ni cambiar el código. Los checkpoints se conservan. La fase lineal guarda por configuración/modelo; RBF por pliegue/modelo. Para revisar estado desde otro terminal: ` .\VER_ESTADO.bat `. Para ejecutar por separado: ` .\EJECUTAR_SOLAR_LINEAL.bat ` y ` .\EJECUTAR_SOLAR_RBF.bat `.
8. Si hay incidencias RBF, ` .\REINTENTAR_RBF.bat ` repite únicamente registros fallidos; puede seguir habiendo fallos. Si hay incidencias lineales, conservarlas y enviar el archivo para revisión, no borrar registros manualmente.
9. Cuando no se esté ejecutando ningún proceso, ` .\COMPRIMIR_RESULTADOS.bat ` y enviar el ZIP. Si se completó automáticamente, no repetir la compresión.

## Alcance científico
- Única base: Solar. No toca las otras 15 bases ni lee checkpoints de sus ejecuciones.
- Misma matriz benchmark solar_flare_m0 (1389×32), mismo orden y etiquetas comprobados por SHA-256 contra el protocolo anterior; descarga local y cache verificada. La igualdad con el MAT histórico x18data.mat no está demostrada. No se requiere ese MAT.
- Permutación extraída de cinco archivos MATLAB de resultados, convertida de base 1 a base 0. No se genera semilla ni se cambian etiquetas para mejorar ACCU. CV10 con test = perm[j::10] y entrenamiento = complemento. 8 folds con 7 positivos y 2 con 6; cada fila se evalúa una vez.
- Se conservan los motores numéricos y la regla de decisión de las corridas del capítulo 5. Lineal: primal, C1=C2 y C3=C4, denominador norma + epsilon de máquina como en MATLAB. RBF: dual exacto, C1=C2=C3=C4, K=exp(-dist²/(2p)), p=sigma², norma RKHS (normas casi nulas se registran como fallos según protocolo previo). La variante añade 0.5*b² en cada primal.
- Cada kernel: 6 epsilon × 15 × 15 = 1350 configuraciones por modelo, 2700 modelo-configuraciones, 27000 evaluaciones de pliegue planificadas. Ambos kernels: 54000 evaluaciones planificadas, más piloto y 20 refits RBF. Los fallos se conservan y pueden reducir el número de evaluaciones válidas.
- Selección independiente por BACCU, ACCU y AUC. Nunca sustituir ACCU al máximo BACCU por máximo ACCU sin cambiar explícitamente el criterio. Selección sobre la propia CV10, no evaluación externa independiente.
- Nuevos diagnósticos de TP, TN, FP, FN, sensibilidad y especificidad. En lineal también sesgos y normas (indicador de norma <=1e-8 solo diagnóstico, no cambia predicciones). En RBF los certificados guardan norma y sesgo. Historial, mejores configuraciones, métricas por pliegue, incidencias, CPU y checkpoints se guardan en carpetas separadas.
- CPU lineal mide entrenamiento; RBF mide refit en frío según el protocolo previo. No comparar tiempos como si incluyeran operaciones idénticas. Usar un solo PC, sin otros procesos intensivos.
- No forzar que ACCU sea 90% ni modificar la función objetivo para coincidir con Julio. Los resultados son de una nueva partición sobre el benchmark y deben validarse antes de reemplazar Solar en las tablas. Los históricos RBF de Julio incluyen fallos (los dos archivos del NPSVM original no tienen ninguna configuración con cero fallos; el del regularizado tiene 10); no se usan como objetivos de calibración.

## Validación de este paquete
Se comprobó el contenido y la identidad de los cinco MAT, el hash de etiquetas, reparto y cobertura CV10, ambas rejillas, sintaxis Python, métrica de confusión en un ejemplo y reanudación del protocolo lineal serializado. Se requiere ejecutar VERIFICAR_DATOS y PRUEBA_RAPIDA en el PC: no se ha descargado aquí la matriz benchmark ni ejecutado los nuevos entrenamientos; este ZIP no contiene resultados finales nuevos.

## Traducción Python del primal MATLAB — Solar lineal

`EJECUTAR_SOLAR_LINEAL_MATLAB.bat` ejecuta la formulación QP explícita de `NPSVM_prim_quadprog.m` y `Mod_NPSVM_prim_qp.m`, con Clarabel directo en lugar de quadprog. Usa las mismas matrices y permutación verificadas mediante SHA-256 que la corrida MATLAB del 12-12-2026, el orden ndgrid (epsilon varía primero), C1=C2, C3=C4 y decisión geométrica. No genera semillas, no balancea ni calibra contra resultados de referencia. No se garantiza identidad numérica con MATLAB, especialmente cuando la norma de un hiperplano es casi nula. Se exige CV10 completa; se conserva F1 original indefinido además de la convención cero. Los resultados se guardan en `resultados_nuevos/LINEAL_MATLAB_PORT`, sin sustituir resultados anteriores. Ejecutar `INSTALAR.bat`, luego `EJECUTAR_SOLAR_LINEAL_MATLAB.bat --prueba` y, si el piloto termina correctamente, `EJECUTAR_SOLAR_LINEAL_MATLAB.bat`. El mismo comando reanuda; `--estado` consulta progreso y `--comprimir` empaqueta registros. No ejecutar dos instancias a la vez. Se verificaron la construcción de matrices QP, la rejilla y las métricas con predicciones simuladas; el entrenamiento con Clarabel queda pendiente de verificar en el entorno local. Esta traducción no es el programa que generó los resultados MATLAB y no sustituye el programa Python de las ejecuciones históricas.
