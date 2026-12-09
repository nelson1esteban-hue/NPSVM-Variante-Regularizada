BASE_ELEGIDA='Titanic'
# Elegir 'imblearn' para conservar el protocolo lineal (descarga benchmark si falta cache).
# 'uci' usa los archivos locales, no implica equivalencia exacta con el MAT de Julio.
SOLAR_FUENTE='imblearn'
RAM_MAX_GB=8.0  # límite estimado, no garantía de consumo; no se submuestrea
HILOS=1
EPS=(.05,.10,.20,.30,.40,.50)
C=tuple(2.**i for i in range(-7,8))
P=C  # p=kerfPara.pars MATLAB; sigma real=sqrt(p)
TOL_FACT=1e-4
TOL_GAP=2e-3
