# Solar lineal — auditoría y repetición

Extraer el ZIP en una carpeta nueva. No reemplazar los resultados anteriores.

1. INSTALAR.bat
2. AUDITAR_ANTERIOR.bat (sin entrenar, compara resultados históricos por ambos criterios).
3. PRUEBA_RAPIDA.bat (dos folds por modelo, no reportar como tesis).
4. EJECUTAR_SOLAR.bat (opcional: repetición formal completa, 2700 configuraciones modelo, 27000 entrenamientos; el motor original y la rejilla son idénticos).
5. COMPRIMIR_RESULTADOS.bat solo tras finalizar.

La corrida anterior seleccionó por BACCU. Solar tiene 68 positivos y 1321 negativos. El máximo ACCU puede corresponder a un clasificador mayoritario; no sustituir por ese valor el ACCU de la configuración elegida por BACCU. El paquete incluye los CSV históricos y la partición archivada, conserva los mismos índices sin regenerar una semilla y valida los hashes de datos, etiquetas y permutación. La partición archivada se generó históricamente con semilla 1; no es una permutación MATLAB del profesor. Si existe una permutación oficial, verificar comparabilidad con el RBF y repetir ambos si corresponde. La descarga original de Solar mediante imbalanced-learn requiere conexión a Internet. No hay garantía de mejorar resultados repitiendo el mismo protocolo.
