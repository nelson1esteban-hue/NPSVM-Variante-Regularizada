# NPSVM lineal — Solar y Yeast4

Implementación Python de los dos primales QP con CLARABEL 0.11.1. Conserva matrices, permutaciones, CV10, rejilla, restricciones, regularización y decisión geométrica; no genera nuevas particiones.

## Ejecución en VS Code

Abrir esta carpeta y ejecutar INSTALAR.bat. Copiar los archivos Solar.npz y Yeast4.npz del paquete NPSVM_LINEAL_CLARABEL.zip a datos/; alternativamente ejecutar PREPARAR_DATOS.bat con la ruta de ese ZIP o del respaldo Resultados_Solar_Yeast4_Rescate.zip. El preparador verifica los hashes de matrices, etiquetas y permutaciones. Ejecutar VERIFICAR_DATOS.bat y PRUEBA_RAPIDA.bat. La rejilla formal se inicia con EJECUTAR_SOLAR.bat o EJECUTAR_YEAST4.bat; EJECUTAR_AMBAS.bat ejecuta ambas secuencialmente. VER_ESTADO.bat consulta el avance; COMPRIMIR_RESULTADOS.bat empaqueta la salida. Repetir el mismo comando para reanudar. Los resultados nuevos se guardan en resultados_nuevos, separados de los registros de la tesis.

## Resultados

Los resultados principales del estudio para Solar y Yeast4 lineales corresponden a la ejecución propia con quadprog (CV10 completa para las configuraciones seleccionadas); véase resultados/lineal/solar_yeast4/mejores_CV10.csv desde la raíz del repositorio. La traducción con CLARABEL es una implementación alternativa, no la fuente de esos valores. En la prueba de 40 folds con los hiperparámetros fijos de referencia se obtuvo 50 %, 50 %, 50 % y 83,75234 % respectivamente. La prueba no equivale a una búsqueda completa de hiperparámetros. Los valores de datos/referencia_CV10.csv sirven exclusivamente para seleccionar las configuraciones de prueba y comparar las salidas, no intervienen en el ajuste.
