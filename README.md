# Variante regularizada del modelo NPSVM

**Nelson Esteban González Uribe — Ingeniería Civil Industrial, Universidad Diego Portales (2026).**

Material complementario de la tesis *Variante Regularizada del Modelo Nonparallel Support Vector Machine (NPSVM)*. Material para revisión académica. El acceso depende de los permisos del repositorio; su disponibilidad no concede derechos de redistribución sobre materiales de terceros.

## Objetivo

Comparar el NPSVM original con la variante que añade `b²/2` a cada problema primal, conservando las restricciones, las pérdidas ε-insensibles y las penalizaciones originales. La evaluación principal comprende 16 bases de clasificación binaria con CV10 y configuraciones lineal y RBF. La aplicación complementaria utiliza las particiones oficiales de PneumoniaMNIST.

## Resultados principales

| Configuración | NPSVM | NPSVM regularizado |
|---|---:|---:|
| 16 bases, media BACCU lineal | 76,90 % | 80,03 % |
| 16 bases, media BACCU RBF | 80,67 % | 82,97 % |
| PneumoniaMNIST, BACCU lineal en prueba | 82,01 % | 82,01 % |
| PneumoniaMNIST, BACCU RBF en prueba | 77,78 % | 77,78 % |

Los máximos de CV10 se seleccionan por BACCU (y se conserva una selección independiente por ACCU). No son estimaciones externas independientes. Los contrastes exploratorios no demuestran superioridad predictiva general. La aplicación médica no constituye validación clínica.

## Navegación

| Carpeta | Contenido |
|---|---|
| [codigo/lineal](codigo/lineal) | Motor lineal y versiones recuperadas; los cuadernos lineales están en `codigo/colab`. |
| [codigo/rbf](codigo/rbf) | Motor general y paquetes especializados por base. La versión rápida de Titanic se conserva como alternativa, no se atribuye automáticamente a la ejecución final. |
| [codigo/solar/final](codigo/solar/final) | Programa de la reevaluación final lineal y RBF de Solar; las pruebas anteriores se conservan por separado. |
| [codigo/pneumoniamnist](codigo/pneumoniamnist) | Paquete RBF y copia exacta del programa almacenado con los resultados RBF definitivos. |
| [codigo/colab](codigo/colab) | Cuadernos de experimentación lineal, Sonar y representaciones geométricas, más el ejemplo de modelos no paralelos. |
| [datos](datos) | Paquete de bases de trabajo e índices de partición extraídos de archivos originales. Los motores conservan también sus propias copias de datos. |
| [resultados](resultados) | ZIP originales de las ejecuciones, nombrados según el Anexo D; resultados anteriores y consolidados separados. |
| [figuras/anexos](figuras/anexos) | Programa, datos y cinco PNG complementarios. |
| [referencias_historicas](referencias_historicas) | Material de comparación histórica, separado de resultados propios. |
| [documentacion](documentacion) | Fuente compacta actual, PDF de comprobación, figuras recuperadas del PDF de Overleaf, versiones anteriores, inventario y guías. |

## Consultar resultados sin volver a entrenar

1. Abrir [Capitulo_5_Resultados.csv](resultados/consolidados/Capitulo_5_Resultados.csv): 128 filas, 16 bases × 2 kernels × 2 modelos × 2 criterios de selección.
2. Consultar [Indice_selecciones.csv](resultados/consolidados/Indice_selecciones.csv) para localizar el ZIP de procedencia de cada selección. Los nombres abreviados coinciden con el Anexo D.
3. Para ver historiales completos, pliegues, parámetros, incidencias o checkpoints, descargar y extraer los ZIP de `resultados/lineal`, `resultados/rbf` y `resultados/solar`. Algunos ZIP RBF incluyen varias bases y versiones parciales: seguir el índice, no mezclar checkpoints.
4. Para la aplicación médica, abrir [tablas](resultados/pneumoniamnist/tablas) o los ZIP de `resultados/pneumoniamnist`. Para las cifras definitivas de lineal, usar SVM de `Resultados_Capitulo6.zip`, NPSVM de `Resultados_Cap6_Geometrica.zip` y TWSVM/TBSVM de `Resultados_TWSVM_TBSVM.zip`. RBF: `Resultados_Cap6_RBF.zip`.
5. Verificar integridad con `python verificar_repositorio.py`. Este script no modifica datos ni ejecuta modelos.

## Reproducción computacional

Recomendación: Python 3.12, entorno virtual separado por paquete, seguir su propio `LEEME` y `requirements.txt`. Los scripts originales conservan sus nombres internos y rutas relativas. Ejecutar en una copia de trabajo, no en las carpetas de resultados originales. No combinar checkpoints de protocolos o versiones diferentes. Las versiones de dependencias se expresan como rangos en los paquetes originales; no se certifica reproducibilidad bit a bit.

En Windows/PowerShell, desde la raíz del repositorio:

### Lineal

```powershell
cd codigo/lineal/motor_general
.\INSTALAR.bat
.\PRUEBA_RAPIDA.bat
```

Consultar `LEEME_PRIMERO.md`; seleccionar la base en `configuracion.py`, ejecutar `.\EJECUTAR.bat`. Los cuadernos en `codigo/colab` documentan otro flujo lineal recuperado. No se certifica que un único motor represente todas las ejecuciones históricas.

### RBF

```powershell
cd codigo/rbf/general
.\INSTALAR.bat
.\PRUEBA_RAPIDA.bat
.\EJECUTAR_BASE.bat Sonar
```

Usar `EJECUTAR_16.bat` solo para una nueva búsqueda completa. Heart, Segment0, Yeast4 y Waveform tienen paquetes específicos; para Titanic consultar el motor general y la variante alternativa, y conservar el registro original como fuente final. Los pilotos no son resultados definitivos.

### Solar (versión final)

```powershell
cd codigo/solar/final
.\INSTALAR.bat
.\VERIFICAR_DATOS.bat
.\PRUEBA_RAPIDA.bat
.\EJECUTAR_AMBOS.bat
```

Se requiere el benchmark `solar_flare_m0` y se verifican las huellas de los datos. No se certifica equivalencia exacta de filas con el MAT histórico. La reevaluación final sustituye las cifras previas en el consolidado, no elimina sus archivos.

### PneumoniaMNIST RBF

```powershell
cd codigo/pneumoniamnist/rbf
.\INSTALAR.bat
.\AUTOPRUEBA.bat
.\PRUEBA_RAPIDA.bat
```

La carpeta `rbf_ejecucion` contiene el programa exacto incluido en el ZIP de resultados; para reproducir la ejecución final, crear un entorno separado allí e instalar su `requirements.txt`. Ejecutar `python cap6_rbf.py --modo formal --hilos 2` desde esa carpeta. La ejecución formal usa las particiones oficiales, no CV10. Puede requerir RAM considerable. Los programas completos exactos de la aplicación médica lineal no se recuperaron; sí se conservaron métricas, predicciones, hiperparámetros y diagnósticos. No se presentan reconstrucciones como si fueran los programas originales.

### Figuras de los anexos

```powershell
cd figuras/anexos
python -m pip install -r requirements_figuras.txt
python generar_figuras_anexos.py
```

También se puede ejecutar en Colab tras cargar esa carpeta. Las figuras se escriben en `figuras/anexos/` relativa a la carpeta del script, sin nuevos entrenamientos. Los PNG ya generados están en `generadas/`.

## Particiones y limitaciones

Las bases convencionales conservan las permutaciones disponibles y los índices CV10. Las excepciones de respaldo para Yeast3, Yeast4 y Segment0, y el uso de la permutación recuperada de Solar, se describen en la tesis. Los registros RBF históricos no se usan como prueba de equivalencia de protocolos. No se ha vuelto a ejecutar la experimentación durante la preparación del repositorio.

## Trazabilidad y acceso

Los 27 ZIP citados en el Anexo D y los dos ZIP adicionales de Solar se conservan con los bytes originales. [Equivalencias_resultados.csv](documentacion/Equivalencias_resultados.csv) relaciona nombres originales con nombres abreviados y sus SHA-256. [Inventario.csv](documentacion/Inventario.csv) registra la procedencia de cada copia o extracción. [Verificacion_preparacion.json](documentacion/Verificacion_preparacion.json) registra controles de preparación. El inventario conserva los identificadores originales para permitir la trazabilidad.

`documentacion/main.tex` contiene la versión compacta; `documentacion/Tesis.pdf` es su comprobación local de 173 páginas con Arimo como sustituto de Arial. El PDF real de Overleaf de 184 páginas y su fuente se conservan en `documentacion/versiones_anteriores/`. Las 20 figuras necesarias para compilar la fuente compacta están en `documentacion/figuras/`, recuperadas de las imágenes incrustadas en el PDF de Overleaf (no necesariamente los originales de alta resolución). Compilar con XeLaTeX desde `documentacion/`, con Arial disponible. Las 33 particiones omitidas en la primera publicación se restauraron desde el respaldo original y se preservaron sus huellas SHA-256. Se conserva el inventario original como registro de procedencia. No se incorporan nuevas credenciales de publicación; no se ha certificado la ausencia de información sensible en todo el historial. No publicar el material de terceros, datos, permutaciones históricas o resultados de referencia sin comprobar derechos y permisos. Mantener el repositorio privado y compartir acceso únicamente con revisores autorizados; no se asigna una licencia abierta a material ajeno.

Ver [guía de actualización](documentacion/PUBLICAR_GITHUB.md) y [alcance de la verificación](documentacion/Verificacion_preparacion.json). El enlace ya está incorporado en el Anexo D de la fuente compacta.
