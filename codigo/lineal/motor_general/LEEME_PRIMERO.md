# NPSVM VS Code NUEVO — experimento LINEAL de tesis

Este paquete nuevo **NO es una reparación** del programa anterior. El cálculo del NPSVM
lineal y la gestión de checkpoints fueron reescritos. Conserva los mismos datos,
las mismas particiones y la rejilla del protocolo de Julio que ya estabas usando.
Los módulos `motor/Permutacion_*` y `motor/NPSVM_Cap5_auditado.py` se conservan
únicamente para cargar y verificar las 16 bases y los índices exactamente como
antes: **el modelo entrenado por este proyecto es `motor/npsvm_solver.py`.**

## Empezar en Windows (Python 3.12.1 compatible)

1. En Descargas, clic derecho al ZIP del proyecto > **Extract All**.
2. Abre en VS Code la carpeta **NPSVM_VSCode_NUEVO_2026** (no el ZIP).
3. Abre **Terminal > New Terminal**. La terminal debe estar dentro de la carpeta
   donde está `INSTALAR.bat`. Si no, abre esa carpeta mediante File > Open Folder.
4. Escribe `./INSTALAR.bat` (o ` .\INSTALAR.bat ` en PowerShell) y espera.
   El instalador usa **Python 3.12 primero**; si no está disponible, 3.11.
5. Ejecuta ` .\PRUEBA_RAPIDA.bat `; requiere que la prueba contra SciPy sea aprobada.
6. En `configuracion.py`, deja `BASE_ELEGIDA = "Image"` y guarda con Ctrl+S.
7. Ejecuta ` .\EJECUTAR.bat `.

No necesitas descomprimir `Bases_Tesis_16_Colab.zip`.

## Si hay problemas numéricos

El programa intenta CLARABEL y luego OSQP, con otro intento de CLARABEL y SCS
como última opción. Las soluciones sólo se aceptan si pasan las pruebas de
factibilidad primal y los residuos KKT; ni `optimal_inaccurate` ni `optimal`
son garantía suficiente por sí solos. Si un caso falla todos los intentos,
se guarda como **FALLIDA**, con sus parámetros, el pliegue problemático y la
explicación, y se intenta la siguiente configuración. **Jamás se asigna 0 ni
se inventa una BACCU para una ejecución fallida.**

## Archivos y recuperación

- Resultados nuevos: `resultados_nuevos/LINEAL_FORMAL/Image/`.
- Checkpoints transaccionales: `checkpoint.sqlite3` (y posibles archivos
  `-wal`, `-shm`). No eliminarlos ni copiarlos mientras el programa esté abierto.
- Estado: `estado.json`; incidencias: `incidencias.csv` al finalizar;
  mejores resultados: `mejores_BACCU_CV10_SELECCION.csv`.
- Puedes cerrar VS Code una vez que termine de escribir o interrumpir con
  Ctrl+C. En la siguiente ejecución retoma las configuraciones **registradas
  en este proyecto nuevo**, sin borrar las anteriores.
- Los 269 checkpoints de **Image del programa VIEJO no se importan**, porque
  no está justificado mezclar resultados de dos implementaciones distintas.
  Conserva esa carpeta anterior como respaldo.
- Para cambiar de base, edita `BASE_ELEGIDA` en `configuracion.py`. También se
  puede ejecutar desde la terminal `.venv\Scripts\python.exe ejecutar.py --base Titanic`.
- Para ver el estado ejecuta ` .\VER_ESTADO.bat `; al terminar bases nuevas,
  ` .\RESUMEN_16.bat ` para consolidarlas.

## Protocolo y alcance

- Comparación central: NPSVM original vs NPSVM con `+0.5*b²` en cada primal.
- **Kernel lineal**, datos sin escalar (salvo codificación explícita de Solar).
- 16 bases, 10-folds `test=perm[k::10]`, mismos folds para ambos modelos.
- 6 epsilon: `[.05,.1,.2,.3,.4,.5]`.
- 15 C por grupo: `2**(-7)` a `2**7`; `C1=C2`, `C3=C4`.
- 1350 configuraciones por modelo; 2700 modelo-config por base.
- Si todas llegan a los 10 folds: hasta 27.000 entrenamientos, 54.000 QP por base.
  Con fallas, el número real de entrenamientos completos puede ser menor.
- BACCU para seleccionar; ACCU, AUC, F1 y tiempos complementarios.
- Selección y reporte usan **los mismos folds**; los BACCU no equivalen a
  rendimiento externo independiente ni a CV anidada.
- La etapa **no lineal RBF**, solicitada por el profesor, **NO está incluida en
  este proyecto**. Se debe implementar y comprobar por separado: cambiar la
  palabra `lineal` por `rbf` no basta.
- Cuando una o más configuraciones fallan, el estado final se declara
  `FINAL_CON_INCIDENCIAS_CV10`, no un éxito total sin observaciones.

## Nota de compatibilidad

Los módulos de carga y los datos de entrada provienen del proyecto anterior
para mantener la integridad de los 16 datasets. Los cálculos se ejecutan con
una implementación nueva; **antes de usar los resultados para defender la
 tesis, compáralos con un caso finalizado del proyecto antiguo bajo los mismos
parámetros y revisa los casos con incidencias**. Los tiempos dependen de CPU
local y solver. Este código no ha sido ejecutado completamente en Windows.
