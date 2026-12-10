# Actualizar el repositorio existente (Windows)

La copia corregida conserva los resultados originales, restaura los índices CV10 omitidos y mantiene las huellas originales de los archivos experimentales. No se deben volver a ejecutar los entrenamientos para publicar esta actualización.

1. Descomprimir el ZIP de actualización en una carpeta nueva. La carpeta `NPSVM-Variante-Regularizada` contiene el README y el verificador.
2. Clonar el repositorio existente en otra carpeta vacía. No usar `git init`, ni `git push --force`.
3. Copiar todos los archivos y carpetas de la copia corregida a la copia clonada, incluidos `.gitignore` y `.gitattributes`, sin borrar `.git`.
4. Desde la copia clonada, ejecutar `python verificar_repositorio.py`. Si falla, detenerse y revisar.
5. Ejecutar `git add -A`, `git status`, `git commit -m "Restaurar integridad y actualizar documentacion de tesis"` y `git push origin main`.
6. Revisar que la rama `main` contenga las particiones recuperadas y la documentación actualizada. Para comprobar una descarga independiente, clonar en otra carpeta y repetir el verificador.

No hacer público material de terceros sin autorización. El PDF `Tesis.pdf` es una compilación de comprobación de la versión compacta con Arimo; la versión de Overleaf anterior está archivada. Una vez que se compile la versión compacta en Overleaf con Arial, sustituir el PDF de comprobación por ese PDF y actualizar explícitamente el inventario correspondiente. Los códigos originales de la aplicación médica lineal siguen sin estar completamente recuperados; no se afirma reproducibilidad integral.
