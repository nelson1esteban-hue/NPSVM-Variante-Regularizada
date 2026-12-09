"""Cuatro figuras del capitulo 3: TWSVM, TBSVM y NPSVM.

Copiar TODO este archivo en UNA celda de Google Colab y ejecutar.
Tambien se puede usar: python Colab_Twin_TBSVM_NPSVM.py
Requiere NumPy, SciPy y Matplotlib. No requiere scikit-learn ni CVXOPT.

Los datos son sinteticos y comunes a los tres modelos. Los hiperplanos se
obtienen de los primales de la tesis; no se eligen pendientes manualmente.
TWSVM: (3.101), (3.105). TBSVM: (3.165), (3.168).
NPSVM original: (3.210), (3.212), SIN regularizacion de b.
La figura 3.9 usa la regla geometrica adoptada en (3.242).

Genera cuatro PNG a 600 dpi, cuatro PDF vectoriales y un ZIP.
"""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from scipy.optimize import Bounds, LinearConstraint, minimize


# PARAMETROS DEL EJEMPLO. Pueden modificarse para explorar cada modelo.
EPSILON = 0.05
TW_C1 = TW_C2 = 20.0
TB_C1 = TB_C2 = 20.0
TB_C3 = TB_C4 = 1.0
NP_C1 = NP_C2 = NP_C3 = NP_C4 = 20.0
DPI = 600
CARPETA = Path("figuras_twin_tbs_npsvm")
LIMITES = (-3.7, 3.5)

# A = clase +1, B = clase -1. Mismos datos que las figuras NPSVM revisadas.
x = np.array([-0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4])
A = np.column_stack([x, [1.31, 1.31, 1.63, 1.72, 2.10, 2.18, 2.49, 2.54]])
B = np.column_stack([x, [-1.19, -1.32, -1.78, -1.92, -2.30, -2.43, -2.82, -3.04]])

AZUL = "#1768ad"
NARANJA = "#c8651b"
GRIS = "#49525b"
REJILLA = "#d9dee3"
FONDO_A = "#dcebf7"
FONDO_B = "#f9e8d9"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14,
    "mathtext.fontset": "dejavusans", "axes.labelsize": 17,
    "xtick.labelsize": 14, "ytick.labelsize": 14,
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False,
})


def f(puntos, w, b):
    """Funcion afin: f_k(x) = w_k^T x + b_k."""
    return np.asarray(puntos) @ w + b


def resolver_qp(Q, c, G, h, inicial, libres):
    """Minimiza 1/2 z^T Q z + c^T z, sujeto a Gz <= h.

    Las primeras 'libres' variables son libres; las restantes no negativas.
    Q se suministra completa: no se agrega una regularizacion oculta.
    """
    inferior = np.r_[np.full(libres, -np.inf), np.zeros(len(c) - libres)]
    resultado = minimize(
        lambda z: 0.5 * z @ Q @ z + c @ z, inicial,
        jac=lambda z: Q @ z + c, method="SLSQP",
        bounds=Bounds(inferior, np.full(len(c), np.inf)),
        constraints=[LinearConstraint(G, np.full(len(h), -np.inf), h)],
        options={"ftol": 1e-9, "maxiter": 5000},
    )
    violacion = max(0.0, float(np.max(G @ resultado.x - h)))
    if not resultado.success or violacion > 1e-6:
        raise RuntimeError(f"El QP no convergio: {resultado.message}; "
                           f"violacion={violacion:.3g}")
    return resultado


def resolver_twin(propia, contraria, signo, c_margen, rho=0.0):
    """TWSVM si rho=0; TBSVM si rho>0.

    Objetivo: 1/2 ||T w + e b||^2 + rho/2 (||w||^2+b^2) + c sum(xi).
    signo=+1: f1(B)<=-1+xi2. signo=-1: f2(A)>=1-xi1.
    """
    if c_margen <= 0 or rho < 0:
        raise ValueError("c_margen debe ser positivo y rho no negativo.")
    H = np.column_stack([propia, np.ones(len(propia))])
    O = np.column_stack([contraria, np.ones(len(contraria))])
    p, n = H.shape[1], len(contraria)
    Q = np.zeros((p + n, p + n))
    Q[:p, :p] = H.T @ H + rho * np.eye(p)
    c = np.r_[np.zeros(p), np.full(n, c_margen)]
    G = np.column_stack([signo * O, -np.eye(n)])
    resultado = resolver_qp(Q, c, G, -np.ones(n),
                           np.r_[np.zeros(p), np.ones(n)], p)
    return {"w": resultado.x[:p-1], "b": float(resultado.x[p-1]),
            "xi": resultado.x[p:], "objetivo": float(resultado.fun)}


def resolver_npsvm(propia, contraria, signo, c_tubo, c_margen):
    """Primal NPSVM original: b NO forma parte del termino cuadratico."""
    if EPSILON < 0 or min(c_tubo, c_margen) <= 0:
        raise ValueError("epsilon debe ser no negativo y los C positivos.")
    T = np.column_stack([propia, np.ones(len(propia))])
    O = np.column_stack([contraria, np.ones(len(contraria))])
    m, n, p = len(propia), len(contraria), T.shape[1]
    cantidad = p + 2*m + n
    Q = np.zeros((cantidad, cantidad))
    Q[:p-1, :p-1] = np.eye(p-1)  # Solo w; NO incluye b^2.
    c = np.r_[np.zeros(p), np.full(2*m, c_tubo), np.full(n, c_margen)]
    G = np.zeros((2*m + n, cantidad))
    G[:m, :p] = T
    G[m:2*m, :p] = -T
    G[2*m:, :p] = signo * O
    G[:, p:] = -np.eye(2*m + n)
    h = np.r_[np.full(2*m, EPSILON), -np.ones(n)]
    inicial = np.r_[np.zeros(p + 2*m), np.ones(n)]
    resultado = resolver_qp(Q, c, G, h, inicial, p)
    return {"w": resultado.x[:p-1], "b": float(resultado.x[p-1]),
            "eta": resultado.x[p:p+m],
            "eta_estrella": resultado.x[p+m:p+2*m],
            "xi": resultado.x[p+2*m:], "objetivo": float(resultado.fun)}


def entrenar_modelos():
    """Resuelve los seis QP y devuelve los dos planos de cada modelo."""
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != 2 or B.shape[1] != 2:
        raise ValueError("Estas figuras necesitan A y B con dos columnas.")
    modelos = {
        "TWSVM": (resolver_twin(A, B, +1, TW_C1),
                  resolver_twin(B, A, -1, TW_C2)),
        "TBSVM": (resolver_twin(A, B, +1, TB_C1, TB_C3),
                  resolver_twin(B, A, -1, TB_C2, TB_C4)),
        "NPSVM": (resolver_npsvm(A, B, +1, NP_C1, NP_C2),
                  resolver_npsvm(B, A, -1, NP_C3, NP_C4)),
    }
    for nombre, planos in modelos.items():
        for k, plano in enumerate(planos, 1):
            if np.linalg.norm(plano["w"]) < 1e-10:
                raise ValueError(f"{nombre} H{k}: normal nula; cambie datos/parametros.")
            print(f"{nombre} H{k}: w={np.round(plano['w'], 8)}, "
                  f"b={plano['b']:.8f}")
    return modelos


def distancias(puntos, planos):
    """Distancia geometrica; se divide por ||w||, no por ||(w,b)||."""
    return np.column_stack([
        np.abs(f(puntos, plano["w"], plano["b"])) / np.linalg.norm(plano["w"])
        for plano in planos
    ])


def clasificar(puntos, planos):
    # Empate: H1 (+1). La frontera equidistante se representa aparte.
    return np.where(np.argmin(distancias(puntos, planos), axis=1) == 0, +1, -1)


def nueva_figura(titulo, subtitulo):
    fig = plt.figure(figsize=(10.0, 9.0), facecolor="white")
    ax = fig.add_axes([0.10, 0.21, 0.82, 0.65])
    ax.set(xlim=LIMITES, ylim=LIMITES, xlabel=r"$x_1$", ylabel=r"$x_2$")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(-3, 4))
    ax.set_yticks(np.arange(-3, 4))
    ax.grid(color=REJILLA, linewidth=0.65)
    ax.set_axisbelow(True)
    for borde in ax.spines.values():
        borde.set_color("#77818b")
        borde.set_linewidth(0.85)
    fig.text(0.5, 0.975, titulo, ha="center", va="top", fontsize=20)
    fig.text(0.5, 0.935, subtitulo, ha="center", va="top", fontsize=17)
    return fig, ax


def dibujar_puntos(ax):
    ax.scatter(A[:, 0], A[:, 1], s=85, c=AZUL, marker="o",
               edgecolors="white", linewidths=0.8, zorder=5)
    ax.scatter(B[:, 0], B[:, 1], s=95, c=NARANJA, marker="^",
               edgecolors="white", linewidths=0.8, zorder=5)


def segmento(w, b):
    """Interseccion de w^T x+b=0 con el cuadro; permite rectas verticales."""
    lo, hi = LIMITES
    candidatos = []
    if abs(w[1]) > 1e-12:
        for xx in (lo, hi):
            yy = -(w[0]*xx + b) / w[1]
            if lo-1e-9 <= yy <= hi+1e-9:
                candidatos.append(np.array([xx, yy]))
    if abs(w[0]) > 1e-12:
        for yy in (lo, hi):
            xx = -(w[1]*yy + b) / w[0]
            if lo-1e-9 <= xx <= hi+1e-9:
                candidatos.append(np.array([xx, yy]))
    unicos = []
    for punto in candidatos:
        if not any(np.linalg.norm(punto-q) < 1e-8 for q in unicos):
            unicos.append(punto)
    return np.array(unicos[:2]) if len(unicos) >= 2 else None


def dibujar_recta(ax, w, b, **estilo):
    extremos = segmento(w, b)
    if extremos is not None:
        ax.plot(extremos[:, 0], extremos[:, 1], **estilo)
    return extremos


def recortar_poligono(vertices, normal, constante):
    """Recorta un poligono al semiplano normal^T x+constante >= 0."""
    if not len(vertices):
        return np.empty((0, 2))
    salida = []
    anterior = vertices[-1]
    valor_anterior = anterior @ normal + constante
    for actual in vertices:
        valor = actual @ normal + constante
        dentro, dentro_anterior = valor >= 0, valor_anterior >= 0
        if dentro != dentro_anterior:
            t = valor_anterior / (valor_anterior - valor)
            salida.append(anterior + t*(actual-anterior))
        if dentro:
            salida.append(actual)
        anterior, valor_anterior = actual, valor
    return np.array(salida).reshape(-1, 2)


def leyenda(fig, tipo):
    elementos = [
        Line2D([], [], linestyle="", marker="o", color=AZUL, markersize=9,
               label="Clase +1 (A)"),
        Line2D([], [], linestyle="", marker="^", color=NARANJA, markersize=9,
               label="Clase -1 (B)"),
        Line2D([], [], color=AZUL, linewidth=2.4, label=r"$H_1:\ f_1=0$"),
        Line2D([], [], color=NARANJA, linewidth=2.4, label=r"$H_2:\ f_2=0$"),
    ]
    if tipo == "margen":
        elementos += [
            Line2D([], [], color=AZUL, linewidth=1.5, linestyle=(0, (5, 4)),
                   label=r"Margen $f_1=-1$"),
            Line2D([], [], color=NARANJA, linewidth=1.5, linestyle=(0, (5, 4)),
                   label=r"Margen $f_2=+1$"),
        ]
    else:
        texto = (r"Límites $f_k=\pm\epsilon$" if tipo == "tubo"
                 else r"Frontera $d_1=d_2$")
        elementos.append(Line2D([], [], color=GRIS, linewidth=1.5,
                                linestyle=(0, (5, 4)), label=texto))
    fig.legend(handles=elementos, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=3, fontsize=15, frameon=False, columnspacing=1.25,
               handlelength=2.1, handletextpad=0.6, labelspacing=0.85)


def guardar(fig, nombre):
    CARPETA.mkdir(parents=True, exist_ok=True)
    # La misma geometria en PNG/PDF; el PDF conserva texto y rectas vectoriales.
    fig.savefig(CARPETA / f"{nombre}.png", dpi=DPI, facecolor="white")
    fig.savefig(CARPETA / f"{nombre}.pdf", facecolor="white")
    print("Guardado:", CARPETA / nombre)
    return fig


def figura_twin(modelos, acotado=False):
    nombre = "TBSVM" if acotado else "TWSVM"
    planos = modelos[nombre]
    if acotado:
        titulo = "Twin Bounded SVM: hiperplanos y márgenes"
        subtitulo = (rf"$c_1={TB_C1:g},\ c_2={TB_C2:g},\ "
                     rf"c_3={TB_C3:g},\ c_4={TB_C4:g}$")
        pie = (r"Regularización: $\frac{c_3}{2}(\|\mathbf{w}_1\|^2+b_1^2)"
               r"+\frac{c_4}{2}(\|\mathbf{w}_2\|^2+b_2^2)$")
        archivo = "Figura_3_7_TBSVM"
    else:
        titulo = "Twin SVM: hiperplanos y márgenes"
        subtitulo = rf"$c_1={TW_C1:g},\quad c_2={TW_C2:g}$"
        pie = "Clase propia: proximidad cuadrática. Clase contraria: margen suave."
        archivo = "Figura_3_6_TWSVM"
    fig, ax = nueva_figura(titulo, subtitulo)
    for plano, color, nivel in zip(planos, (AZUL, NARANJA), (-1.0, +1.0)):
        dibujar_recta(ax, plano["w"], plano["b"], color=color, lw=2.4, zorder=4)
        # f_k=nivel equivale a w_k^T x+b_k-nivel=0.
        dibujar_recta(ax, plano["w"], plano["b"]-nivel, color=color,
                      lw=1.5, linestyle=(0, (5, 4)), alpha=0.85, zorder=3)
    dibujar_puntos(ax)
    fig.text(0.5, 0.13, pie, ha="center", va="center", fontsize=14.5)
    leyenda(fig, "margen")
    return guardar(fig, archivo)


def figura_tubos(modelos):
    planos = modelos["NPSVM"]
    fig, ax = nueva_figura(
        r"NPSVM: tubos $\epsilon$-insensibles",
        rf"$f_k(\mathbf{{x}})=\mathbf{{w}}_k^T\mathbf{{x}}+b_k,\quad "
        rf"\epsilon={EPSILON:g}$",
    )
    lo, hi = LIMITES
    cuadro = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    for plano, color in zip(planos, (AZUL, NARANJA)):
        w, b = plano["w"], plano["b"]
        tubo = recortar_poligono(cuadro, w, b+EPSILON)
        tubo = recortar_poligono(tubo, -w, EPSILON-b)
        if len(tubo) >= 3:
            ax.add_patch(Polygon(tubo, facecolor=color, edgecolor="none",
                                 alpha=0.16, zorder=1))
        for nivel in (-EPSILON, EPSILON):
            dibujar_recta(ax, w, b-nivel, color=color, lw=1.3,
                          linestyle=(0, (5, 4)), zorder=3)
        dibujar_recta(ax, w, b, color=color, lw=2.4, zorder=4)
    dibujar_puntos(ax)
    ax.text(-3.42, 3.13,
            r"$L_\epsilon(f_k)=\max\{0,|f_k|-\epsilon\}$" + "\n" +
            r"$|f_k|\leq\epsilon\ \Rightarrow\ L_\epsilon=0$",
            fontsize=14, va="top", linespacing=1.7,
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=REJILLA, lw=0.8))
    w, b = planos[0]["w"], planos[0]["b"]
    norma = np.linalg.norm(w)
    # Punto de H1 cercano a (0.9, 1.8); no divide por w[1].
    ancla = np.array([0.9, 1.8])
    p = ancla - (ancla @ w + b)*w / norma**2
    extremos = np.array([p-EPSILON*w/norma**2, p+EPSILON*w/norma**2])
    if EPSILON > 0:
        ax.annotate("", xy=extremos[0], xytext=extremos[1],
                    arrowprops=dict(arrowstyle="<->", color="#303841", lw=1.2), zorder=7)
        ax.annotate(r"Ancho $2\epsilon/\|\mathbf{w}_1\|$", xy=p,
                    xytext=(0.10, 3.08), ha="left", va="center", fontsize=14.5,
                    bbox=dict(fc="white", ec="none", pad=2),
                    arrowprops=dict(arrowstyle="-", color="#58616a", lw=0.9), zorder=7)
    assert np.isclose(np.linalg.norm(extremos[1]-extremos[0]), 2*EPSILON/norma)
    leyenda(fig, "tubo")
    return guardar(fig, "Figura_3_8_NPSVM_tubos")


def figura_decision(modelos):
    planos = modelos["NPSVM"]
    fig, ax = nueva_figura(
        "NPSVM: clasificación por distancia geométrica",
        r"$\widehat{k}(\mathbf{x})=\arg\min_{k\in\{1,2\}}"
        r"\dfrac{|f_k(\mathbf{x})|}{\|\mathbf{w}_k\|}$",
    )
    w1, w2 = [p["w"]/np.linalg.norm(p["w"]) for p in planos]
    b1, b2 = [p["b"]/np.linalg.norm(p["w"]) for p in planos]
    # d1=d2 da dos bisectrices: f1/||w1|| = +/- f2/||w2||.
    bisectrices = [(w1-w2, b1-b2), (w1+w2, b1+b2)]
    lo, hi = LIMITES
    cuadro = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    # Regiones vectoriales exactas: d1<d2 equivale a g_menos*g_mas<0.
    for signo1 in (+1, -1):
        for signo2 in (+1, -1):
            n1, c1 = bisectrices[0]
            n2, c2 = bisectrices[1]
            poligono = recortar_poligono(cuadro, signo1*n1, signo1*c1)
            poligono = recortar_poligono(poligono, signo2*n2, signo2*c2)
            if len(poligono) >= 3:
                color = FONDO_A if signo1*signo2 < 0 else FONDO_B
                ax.add_patch(Polygon(poligono, facecolor=color, edgecolor="none", zorder=0))
    for normal, constante in bisectrices:
        extremos = dibujar_recta(ax, normal, constante, color=GRIS, lw=1.6,
                                 linestyle=(0, (5, 4)), zorder=3)
        if extremos is not None:
            muestra = extremos[0] + np.linspace(0, 1, 25)[:, None]*(extremos[1]-extremos[0])
            d = distancias(muestra, planos)
            assert np.max(np.abs(d[:, 0]-d[:, 1])) < 1e-8
    for plano, color in zip(planos, (AZUL, NARANJA)):
        dibujar_recta(ax, plano["w"], plano["b"], color=color, lw=2.4, zorder=4)
    dibujar_puntos(ax)
    for posicion, texto, formula, color, fondo in [
        ((1.05, 0.86), "Clase +1 (A)", r"$d_1(\mathbf{x})<d_2(\mathbf{x})$", AZUL, FONDO_A),
        ((1.05, -0.78), "Clase -1 (B)", r"$d_2(\mathbf{x})<d_1(\mathbf{x})$", NARANJA, FONDO_B),
    ]:
        ax.text(*posicion, texto+"\n"+formula, color=color, ha="center", va="center",
                fontsize=16, linespacing=1.6,
                bbox=dict(boxstyle="round,pad=0.3", fc=fondo, ec="none", alpha=0.95))
    leyenda(fig, "decision")
    return guardar(fig, "Figura_3_9_NPSVM_decision")


def crear_zip():
    ruta = CARPETA.parent / "Figuras_Twin_TBSVM_NPSVM.zip"
    nombres = ["Figura_3_6_TWSVM", "Figura_3_7_TBSVM",
               "Figura_3_8_NPSVM_tubos", "Figura_3_9_NPSVM_decision"]
    with ZipFile(ruta, "w", compression=ZIP_DEFLATED) as archivo:
        for nombre in nombres:
            for extension in ("png", "pdf"):
                p = CARPETA / f"{nombre}.{extension}"
                archivo.write(p, arcname=p.name)
    print("ZIP preparado:", ruta.resolve())
    return ruta


def main():
    modelos = entrenar_modelos()
    figura_twin(modelos)
    figura_twin(modelos, acotado=True)
    figura_tubos(modelos)
    figura_decision(modelos)
    crear_zip()
    plt.show()


if __name__ == "__main__":
    main()

# DESCARGA EN COLAB: ejecutar estas dos lineas en OTRA celda.
# from google.colab import files
# files.download(str(CARPETA.parent / "Figuras_Twin_TBSVM_NPSVM.zip"))
