# Variante regularizada del modelo Nonparallel Support Vector Machine (NPSVM)

**Nelson Esteban González Uribe**  
Ingeniería Civil Industrial — Universidad Diego Portales, 2026.

Repositorio académico que reúne los programas de clasificación, las bases de datos y particiones experimentales, los resultados y los recursos gráficos utilizados en la investigación.

## Descripción

La variante propuesta incorpora una penalización cuadrática del sesgo (b²/2) en cada problema primal del NPSVM, manteniendo las restricciones y pérdidas originales. Se estudia su efecto sobre las propiedades matemáticas y el rendimiento predictivo y computacional.

La evaluación comprende 16 conjuntos de datos binarios, con configuraciones lineal y no lineal (kernel RBF), validación cruzada de diez particiones (CV10) y selección de hiperparámetros por exactitud balanceada (BACCU). También se considera una aplicación a imágenes médicas con PneumoniaMNIST.

## Resultados principales

| Configuración | NPSVM original | NPSVM regularizado |
|---|---:|---:|
| BACCU medio de 16 bases — lineal | 79,58 % | 80,57 % |
| BACCU medio de 16 bases — RBF | 80,67 % | 82,97 % |
| PneumoniaMNIST — lineal (prueba) | 82,01 % | 82,01 % |
| PneumoniaMNIST — RBF (prueba) | 77,78 % | 77,78 % |

Los contrastes exploratorios de Wilcoxon con ajuste de Holm no establecen diferencias estadísticamente significativas entre las dos formulaciones. La selección y el reporte de las bases convencionales utilizan los mismos pliegues; no constituyen una evaluación externa independiente. La aplicación médica no constituye validación clínica.

## Organización del repositorio

| Directorio | Contenido |
|---|---|
| [`codigo/lineal`](codigo/lineal) | Implementaciones lineales y procedimientos de experimentación. |
| [`codigo/rbf`](codigo/rbf) | Implementaciones con kernel RBF y paquetes específicos por base. |
| [`codigo/solar`](codigo/solar) | Programas y utilidades para Solar. |
| [`codigo/pneumoniamnist`](codigo/pneumoniamnist) | Programas de la aplicación médica. |
| [`codigo/colab`](codigo/colab) | Cuadernos de experimentación y recursos gráficos. |
| [`datos`](datos) | Datos y particiones disponibles para la evaluación. |
| [`resultados`](resultados) | Registros experimentales, métricas, hiperparámetros y tiempos de cómputo. |
| [`figuras`](figuras) | Figuras, imágenes y scripts de generación disponibles. |

## Resultados y trazabilidad

- [Consolidado de resultados](resultados/consolidados/Capitulo_5_Resultados.csv): 128 selecciones, correspondientes a 16 bases, dos kernels, dos formulaciones y dos criterios de selección.
- [Índice de procedencia](resultados/consolidados/Indice_selecciones.csv): identifica los registros de origen y configuraciones seleccionadas.
- [Resultados lineales](resultados/lineal), [RBF](resultados/rbf) y [Solar](resultados/solar).
- [Resultados de PneumoniaMNIST](resultados/pneumoniamnist/tablas).
- [Equivalencias de registros](documentacion/Equivalencias_resultados.csv) y [registro de depuración](documentacion/Depuracion_resultados.csv).

Las selecciones lineales de Solar y Yeast4 corresponden a la ejecución con quadprog: [selecciones CV10](resultados/lineal/solar_yeast4/mejores_CV10.csv). En Solar, el NPSVM original dispone de 1343 configuraciones válidas de 1350; las configuraciones seleccionadas tienen diez pliegues válidos. La implementación alternativa en [Python](codigo/lineal/solar_yeast4) no sustituye esos resultados. El respaldo íntegro de esta ejecución se conserva externamente (SHA-256 `414b1b374cecfc9ab676292b86edf4d123b334d8b8d29a637280a4ea1d04c629`).

Se conservan las rejillas, registros por pliegue, tiempos y diagnósticos disponibles para respaldar la selección de hiperparámetros, incluidas configuraciones no óptimas. Los registros históricos de terceros se mantienen separados como referencias contextuales.

## Ejecución de los programas

Se recomienda Python 3.12 y un entorno virtual independiente para cada paquete. En Windows, abrir PowerShell en la carpeta correspondiente y seguir los lanzadores disponibles.

- **[Lineal](codigo/lineal/motor_general):** ejecutar `./INSTALAR.bat` y `./PRUEBA_RAPIDA.bat`; seleccionar la base en `configuracion.py` y ejecutar `./EJECUTAR.bat`.
- **[RBF](codigo/rbf/general):** ejecutar `./INSTALAR.bat`, `./PRUEBA_RAPIDA.bat` y, por ejemplo, `./EJECUTAR_BASE.bat Sonar`. Usar los paquetes específicos para Heart, Segment0, Yeast4 y Waveform.
- **[Solar](codigo/solar/final):** ejecutar `./INSTALAR.bat`, `./VERIFICAR_DATOS.bat`, `./PRUEBA_RAPIDA.bat` y `./EJECUTAR_AMBOS.bat` según el protocolo de ese paquete.
- **[PneumoniaMNIST RBF](codigo/pneumoniamnist/rbf_ejecucion):** instalar las dependencias de `requirements.txt` y ejecutar `python cap6_rbf.py --modo formal --hilos 2`.
- **[Figuras complementarias](figuras/anexos):** instalar las dependencias de `requirements_figuras.txt` y ejecutar `python generar_figuras_anexos.py`.

Para verificar los archivos disponibles sin entrenar modelos, ejecutar desde la raíz `python verificar_repositorio.py`. Las pruebas rápidas comprueban la instalación y no corresponden a resultados definitivos.

## Alcance de la reproducción

Los programas recuperados no certifican la identidad exacta de todas las ejecuciones históricas. En particular, no se dispone de todos los programas originales de PneumoniaMNIST lineal ni se acredita el código exacto de la corrida de Titanic; se conservan los registros disponibles. Las dependencias emplean rangos de versiones y no se garantiza la reproducción bit a bit. Los materiales de terceros están sujetos a sus condiciones de uso y permisos de redistribución.
