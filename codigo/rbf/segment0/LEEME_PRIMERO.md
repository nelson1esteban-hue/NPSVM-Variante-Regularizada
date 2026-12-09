# Segment0 RBF — ejecución exclusiva

Se conserva íntegro el motor del proyecto NPSVM_RBF_CV10_INDEPENDIENTE, incluida configuracion.py (el argumento explícito --base Segment0 prevalece sobre el valor por defecto). Se añade el lanzador de Windows previamente entregado para reintentar reemplazos atómicos de CSV/JSON. Se mantienen los datos y la rejilla original; no se modifican modelos, particiones, parámetros, tolerancias ni solver.

1. Extraer el ZIP en una carpeta nueva y abrir NPSVM_RBF_SEGMENT0 en VS Code.
2. En PowerShell ejecutar .\INSTALAR.bat (Python 3.12 requerido).
3. Ejecutar .\PRUEBA_RAPIDA.bat (autoprueba y piloto Segment0: dos configuraciones por modelo; no es resultado formal). El piloto no reemplaza la experimentación formal.
4. Ejecutar .\EJECUTAR_SEGMENT0.bat para la rejilla formal completa. Repetir el mismo comando tras Ctrl+C para reanudar en el mismo equipo y carpeta sin cambiar el protocolo.
5. .\VER_ESTADO.bat para consultar el estado. .\REINTENTAR_FALLIDAS.bat si procede, con la corrida detenida.
6. Con la corrida detenida, .\COMPRIMIR_RESULTADOS.bat genera Resultados_RBF_Independientes.zip. Solo contiene resultados de Segment0 si no se ejecutan otras bases manualmente. Puede ser parcial; revisar estado antes de usar las métricas.

Resultados formales: resultados_RBF_INDEPENDIENTE/CV10_FORMAL/Segment0/. Se requieren 1.350 configuraciones por modelo, dos modelos, 10 folds por configuración: 27.000 ajustes modelo-fold, dos QP por ajuste, más refits. No se considera válida una configuración con folds fallidos. La ejecución formal no se ha realizado aquí. No cambiar el límite RAM sin verificar recursos; el kernel es exacto y no se submuestrea. No ejecutar en la misma carpeta que otra corrida. Los tiempos no están garantizados.

Ver LEEME_PROTOCOLO_ORIGINAL.md para el protocolo completo. Sus comandos de 16 bases son históricos y no corresponden a los lanzadores de esta edición.

Para recuperar una corrida previa: utilizar el proyecto original en el mismo PC, con la misma version de Python y dependencias, y ejecutar el comando --base Segment0 --reintentar-fallidas. No copiar checkpoints entre equipos: el protocolo verifica equipo, codigo y versiones. El ZIP nuevo empieza desde cero si no existe un checkpoint compatible. No borrar la corrida antigua.

ATENCION: el paquete original no contiene MAT de Segment0 con perm. Se usa el CSV curado y la permutacion NumPy default_rng(1), exactamente como en el protocolo original. No se afirma que sea la permutacion de Julio. Si se obtiene el MAT original, confirmar con el profesor antes de iniciar; no cambiar los datos de una corrida ya empezada.
