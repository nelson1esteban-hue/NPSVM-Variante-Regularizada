# Publicar en GitHub (Windows)

El paquete no está publicado. Se recomienda crear un repositorio **privado** denominado `NPSVM-Variante-Regularizada`, después de revisar permisos de datos y material histórico. No se ha modificado el repositorio existente `SV`.

1. Entra a https://github.com/new con tu cuenta. Nombre: `NPSVM-Variante-Regularizada`. Visibilidad: **Private**. No inicialices README, licencia ni .gitignore: ya existe README local.
2. Descomprime el ZIP y abre la carpeta `NPSVM-Variante-Regularizada` en VS Code. El archivo README.md debe estar directamente en la raíz.
3. Instala Git para Windows si `git --version` no funciona: https://git-scm.com/download/win. Ejecuta `python verificar_repositorio.py`.
4. En PowerShell, desde la raíz:

```powershell
git init -b main
git add .
git commit -m "Repositorio de tesis NPSVM"
git remote add origin https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada.git
git push -u origin main
```

La URL anterior corresponde al nombre recomendado bajo la cuenta observada; no es un enlace confirmado hasta crear y subir el repositorio. Si Git solicita identidad de commit, configura tu nombre y el correo que quieras asociar a GitHub (puede ser el correo noreply de GitHub). La autenticación de Git para Windows normalmente solicita iniciar sesión mediante el navegador. No compartas tokens ni contraseñas. Si prefieres utilizar el repositorio `SV`, verifica que realmente quieras usarlo, y cambia la URL a la que GitHub muestra para ese repositorio.

No uses el cargador web para todos los archivos: hay ZIP de hasta 55,5 MB (supera el límite de carga individual de la interfaz web). Los archivos de este paquete son inferiores a 100 MiB. Git es el método adecuado; también se puede usar GitHub Desktop para añadir/publicar el repositorio local privado.

5. En GitHub revisa que el README se vea y abre `resultados/consolidados/Capitulo_5_Resultados.csv`. Comprueba que están los ZIP de `resultados/` y las carpetas de código.
6. Si corresponde y tienes autorización, invita al profesor mediante **Settings > Collaborators > Add people**; debe aceptar la invitación para acceder al repositorio privado. No hagas público el repositorio solo para facilitar el acceso.
7. Una vez comprobado el acceso, incorpora el enlace real en `Anexo_D_Enlace.tex`. Conserva las tablas de procedencia del Anexo D, y no modifiques el resto de la tesis.
