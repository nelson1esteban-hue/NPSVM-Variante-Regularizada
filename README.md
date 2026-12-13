# Variante regularizada del modelo NPSVM

Nelson Esteban González Uribe — Ingeniería Civil Industrial, Universidad Diego Portales (2026).

Repositorio de entrega académica: resultados definitivos de la tesis y programas recuperados asociados a su reproducción. La disponibilidad no concede derechos de redistribución sobre materiales de terceros.

## Resultados principales

| Configuración | NPSVM | NPSVM regularizado |
|---|---:|---:|
| 16 bases, media BACCU lineal | 79,58 % | 80,57 % |
| 16 bases, media BACCU RBF | 80,67 % | 82,97 % |
| PneumoniaMNIST, BACCU lineal en prueba | 82,01 % | 82,01 % |
| PneumoniaMNIST, BACCU RBF en prueba | 77,78 % | 77,78 % |

La variante añade b²/2 a cada primal. La evaluación convencional usa CV10, con selección y reporte sobre los mismos pliegues; no es una evaluación externa independiente. Los contrastes exploratorios no establecen superioridad general. La aplicación médica no constituye validación clínica.

## Solar y Yeast4 lineales

Las selecciones CV10 actualizadas corresponden a la ejecución propia con quadprog. [Resultados](resultados/lineal/solar_yeast4/mejores_CV10.csv) y [código Python alternativo](codigo/lineal/solar_yeast4). La prueba con CLARABEL no sustituye los resultados de esa ejecución. El respaldo íntegro `Resultados_Solar_Yeast4_Rescate.zip` se conserva externamente (SHA-256 `414b1b374cecfc9ab676292b86edf4d123b334d8b8d29a637280a4ea1d04c629`); el programa de preparación permite recuperar las matrices y particiones exactas. El PDF y las fuentes LaTeX anteriores requieren sincronización con el consolidado actualizado.

## Consultar resultados definitivos

- [Consolidado del capítulo 5](resultados/consolidados/Capitulo_5_Resultados.csv): 128 selecciones (16 bases, dos kernels, dos modelos y dos criterios).
- [Índice de procedencia](resultados/consolidados/Indice_selecciones.csv): identifica el ZIP y configuración de cada selección.
- [Lineal](resultados/lineal), [RBF](resultados/rbf), [Solar](resultados/solar): registros de las corridas utilizadas en las tablas. Se mantienen historiales de rejilla, pliegues, tiempos, incidencias y checkpoints de estas corridas, incluso configuraciones no óptimas, para justificar la selección.
- [PneumoniaMNIST](resultados/pneumoniamnist/tablas): SVM lineal en Resultados_Capitulo6, ambos NPSVM lineales en Resultados_Cap6_Geometrica, TWSVM/TBSVM lineales en Resultados_TWSVM_TBSVM, cinco modelos RBF en Resultados_Cap6_RBF.
- [Datos y particiones](datos); [figuras y scripts](figuras); [fuente LaTeX y PDF de comprobación](documentacion).

Se eliminaron de la rama main las ejecuciones sustituidas, los pilotos archivados, las versiones antiguas y el motor alternativo de Titanic no acreditado como fuente final. Los ZIP mixtos fueron filtrados conservando solo los bloques de las bases seleccionadas y, para la primera ejecución médica, las filas SVM. Los nombres de los ZIP conservan la correspondencia con el Anexo D. Los archivos originales y sus huellas siguen disponibles en el commit anterior `c1bbebbfb500e7b0775730d109d575162da671c6`; no se reescribió el historial. [Equivalencias](documentacion/Equivalencias_resultados.csv) y [registro de depuración](documentacion/Depuracion_resultados.csv) distinguen las copias íntegras de los extractos. La depuración anterior no recalculó métricas ni modificó selecciones; la actualización de Solar y Yeast4 lineales se registra por separado. Los parámetros históricos de Solar necesarios para verificar datos y permutaciones se conservan únicamente como dependencias, no como resultados finales. Las referencias históricas de terceros se mantienen separadas por su uso contextual en la tesis, sujetas a autorización.

## Programas y reproducción

Python 3.12; crear un entorno separado por paquete. Los motores recuperados no certifican identidad exacta de todos los programas históricos. No se recuperaron todos los programas originales de PneumoniaMNIST lineal; se conservan sus registros definitivos. Las pruebas rápidas sirven para verificar una instalación, no son resultados de la tesis.

- [Lineal](codigo/lineal/motor_general): desde esa carpeta, ejecutar `./INSTALAR.bat`, `./PRUEBA_RAPIDA.bat`, seleccionar base en `configuracion.py` y ejecutar `./EJECUTAR.bat`. [Cuadernos recuperados](codigo/colab) documentan el flujo lineal y figuras.
- [RBF](codigo/rbf/general): ejecutar `./INSTALAR.bat`, `./PRUEBA_RAPIDA.bat`, `./EJECUTAR_BASE.bat Sonar`. Usar los paquetes específicos Heart, Segment0, Yeast4 y Waveform para las ejecuciones correspondientes. Para Titanic se conserva el motor general; no se certifica el código exacto de esa corrida.
- [Solar final](codigo/solar/final): ejecutar `./INSTALAR.bat`, `./VERIFICAR_DATOS.bat`, `./PRUEBA_RAPIDA.bat`, `./EJECUTAR_AMBOS.bat`.
- [PneumoniaMNIST RBF](codigo/pneumoniamnist/rbf_ejecucion): programa exacto recuperado del ZIP final. Instalar `requirements.txt` y ejecutar `python cap6_rbf.py --modo formal --hilos 2`. El paquete hermano `rbf` conserva los lanzadores Windows.
- [Figuras complementarias](figuras/anexos): instalar `requirements_figuras.txt` y ejecutar `python generar_figuras_anexos.py`.

Para verificar los archivos sin entrenar, desde la raíz ejecutar `python verificar_repositorio.py`. Las dependencias usan rangos de versiones; no se certifica reproducibilidad bit a bit ni se han ejecutado nuevamente las rejillas desde este repositorio.

El PDF `documentacion/Tesis.pdf` corresponde a la compilación compacta local con Arimo como sustituto de Arial. Debe reemplazarse por el PDF definitivo de Overleaf cuando esté disponible. Las figuras se recuperaron del PDF previo. Confirmar permisos de publicación y acceso para revisores antes de entregar.
