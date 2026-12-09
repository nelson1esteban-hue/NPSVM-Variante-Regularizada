"""Capítulo 5 — evaluación trazable de NPSVM y NPSVM_mod.

Reproduce SOLO los dos métodos del contraste central, no los cuatro baselines
TWSVM, TBSVM, ITWSVM y SVM. No atribuir a éstos resultados inexistentes.

Primal de cada hiperplano (clases +1 y -1):
  min 0.5*||w||^2 + (0.5*b^2 si mod) + Cprox sum(eta+eta*)
      + Csep sum(xi),
  s.a. f(propia) <= eps+eta, -f(propia)<=eps+eta*,
       signo*f(otra) + xi >=1, eta,eta*,xi>=0.
Signo = -1 para hiperplano de +1, +1 para hiperplano de -1.
En RBF exacto w=sum_j a_j phi(x_j) y ||w||²=a^T K a.

No se imputan manualmente resultados fallidos ni se completan tablas con
valores de entrenamiento. La validación interna selecciona hiperparámetros;
la externa produce BACCU. Los resultados piloto NO son para la tesis final.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import itertools
import json
import math
import sys
import time
import warnings
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel, pairwise_distances
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

NOMBRES = (
    "Sonar", "Heart", "Liver", "Iono", "WBC", "AUS", "DIA", "GC",
    "Splice", "Solar", "Yeast3", "Yeast4", "Titanic", "Segment0",
    "Image", "Waveform",
)
RAIZ = "Bases_Tesis_16_Colab"
MODELOS = ("NPSVM", "NPSVM_mod")
KERNELS = ("lineal", "rbf")


class ValidacionError(RuntimeError):
    """Dato, partición o diagnóstico inconsistente."""


@dataclass(frozen=True)
class Configuracion:
    modo: str = "piloto"               # piloto o formal
    semilla: int = 1  # Respaldo general; Sonar utiliza perm del MAT
    externos: int = 5
    internos: int = 3
    epsilon: float = 0.05
    exponentes_C: tuple[int, ...] = (-4, 0)
    factores_sigma: tuple[float, ...] = (1.0,)
    regla: str = "funcional"           # distancia |f| o geométrica |f|/||w||
    kernels: tuple[str, ...] = ("lineal",)
    solver: str = "CLARABEL"
    tol_solver: float = 1e-7
    tol_fact: float = 1e-4
    tol_kkt: float = 2e-3
    max_iter: int = 50000
    max_rbf_filas: int = 700         # Protección de recursos, nunca submuestrea
    max_gram_mb: float = 256.0
    muestreo_sigma: int = 200        # Sólo para estimar sigma, NO entrena con submuestra
    mostrar_progreso: bool = True

    def __post_init__(self):
        if self.modo not in ("piloto", "formal"):
            raise ValueError("modo debe ser piloto o formal")
        if min(self.externos, self.internos) < 2:
            raise ValueError("Cada validación debe tener al menos 2 pliegues")
        if self.epsilon < 0 or not np.isfinite(self.epsilon):
            raise ValueError("epsilon debe ser no negativo y finito")
        if not self.exponentes_C or len(set(self.exponentes_C)) != len(self.exponentes_C):
            raise ValueError("exponentes_C vacíos o repetidos")
        if not self.factores_sigma or any(s <= 0 or not np.isfinite(s) for s in self.factores_sigma):
            raise ValueError("factores_sigma debe ser positivo")
        if self.regla not in ("funcional", "geometrica"):
            raise ValueError("Regla no válida")
        if not self.kernels or set(self.kernels) - set(KERNELS):
            raise ValueError("kernel no válido")
        if self.solver != "CLARABEL":
            raise ValueError("Se fija CLARABEL para evitar sustituciones de solver ocultas")
        if self.max_rbf_filas < 2 or self.max_gram_mb <= 0:
            raise ValueError("Límites de memoria no válidos")


def cargar_bases(archivo: str | Path) -> dict[str, dict[str, Any]]:
    """Verifica archivo y recuentos de las 16 versiones experimentales."""
    archivo = Path(archivo)
    if not archivo.is_file():
        raise FileNotFoundError(f"No se encontró el ZIP: {archivo}")
    salida = {}
    with ZipFile(archivo) as z:
        miembros = z.namelist()
        if sum(i.file_size for i in z.infolist()) > 300_000_000:
            raise ValidacionError("ZIP descomprimido demasiado grande")
        if len(miembros) != len(set(miembros)):
            raise ValidacionError("El ZIP tiene nombres duplicados")
        if z.testzip() is not None:
            raise ValidacionError("ZIP dañado")
        manifiesto = json.loads(z.read(f"{RAIZ}/bases_configuracion.json"))
        if tuple(f["name"] for f in manifiesto) != NOMBRES:
            raise ValidacionError("Las bases no coinciden con el catálogo de la tesis")
        for ficha in manifiesto:
            nombre = ficha["name"]
            ruta = f"{RAIZ}/datos/{ficha['file']}"
            contenido = z.read(ruta)
            sha_real = hashlib.sha256(contenido).hexdigest()
            if sha_real != ficha["sha256"]:
                raise ValidacionError(f"Hash SHA256 inválido en {nombre}")
            categoricas = list(ficha["categorical_columns"])
            grupo_col = ficha["group_column"]
            dtypes = {c: str for c in categoricas}
            if grupo_col:
                dtypes[grupo_col] = str
            tabla = pd.read_csv(BytesIO(contenido), dtype=dtypes, float_precision="round_trip")
            y = tabla.pop(ficha["target"]).to_numpy()
            if pd.isna(y).any() or set(np.unique(y)) != {-1, 1}:
                raise ValidacionError(f"{nombre}: etiquetas distintas de -1 y +1")
            y = y.astype(np.int64)
            grupos = tabla.pop(grupo_col).to_numpy() if grupo_col else None
            X = tabla.drop(columns=ficha["drop_columns"])
            cnt = (len(y), X.shape[1], int(sum(y == -1)), int(sum(y == 1)))
            exp = tuple(ficha[k] for k in (
                "n_expected", "p_expected", "n_negative_expected", "n_positive_expected"
            ))
            if cnt != exp or list(X) != ficha["original_feature_columns"]:
                raise ValidacionError(f"{nombre}: difiere tamaño, clase o columnas: {cnt} != {exp}")
            if X.isna().any().any() or (grupos is not None and pd.isna(grupos).any()):
                raise ValidacionError(f"{nombre}: NaN en datos o grupos")
            nums = X.drop(columns=categoricas).to_numpy(dtype=np.float64)
            if not np.isfinite(nums).all():
                raise ValidacionError(f"{nombre}: valores numéricos infinitos")
            salida[nombre] = dict(X=X, y=y, grupos=grupos, ficha=ficha, hash=sha_real)
    return salida


def grupos_sin_fuga(X: pd.DataFrame, y: np.ndarray, originales, politica: str):
    """Agrupa componentes conexas por ID de sujeto y/o características idénticas."""
    if politica not in ("agrupar", "conservar", "error"):
        raise ValidacionError(f"Política de duplicados desconocida: {politica}")
    n = len(X)
    h = pd.util.hash_pandas_object(X, index=False).to_numpy(dtype="uint64")
    dupl = int(pd.Series(h).duplicated(keep=False).sum())
    conflictos = int(pd.DataFrame({"h": h, "y": y}).groupby("h")["y"].nunique().gt(1).sum())
    if dupl and politica == "error":
        raise ValidacionError(f"{dupl} características duplicadas")
    if originales is None and (not dupl or politica == "conservar"):
        return None, {"duplicados_filas": dupl, "grupos_conflictivos": conflictos,
                      "componentes": n, "politica": politica}
    padre = list(range(n))
    tam = [1] * n

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    def unir(i, j):
        ri, rj = raiz(i), raiz(j)
        if ri != rj:
            if tam[ri] < tam[rj]:
                ri, rj = rj, ri
            padre[rj] = ri
            tam[ri] += tam[rj]

    for claves in ([originales] if originales is not None else []) + ([h] if politica == "agrupar" else []):
        primero = {}
        for i, clave in enumerate(claves):
            if clave in primero:
                unir(i, primero[clave])
            else:
                primero[clave] = i
    ids = np.array([raiz(i) for i in range(n)], dtype=np.int64)
    return ids, {"duplicados_filas": dupl, "grupos_conflictivos": conflictos,
                 "componentes": int(len(np.unique(ids))), "politica": politica}


def crear_preprocesador(X: pd.DataFrame):
    numericas = list(X.select_dtypes(include="number").columns)
    categoricas = [col for col in X.columns if col not in numericas]
    pasos = []
    if numericas:
        pasos.append(("num", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), numericas))
    if categoricas:
        pasos.append(("cat", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categoricas))
    if not pasos:
        raise ValidacionError("No hay atributos")
    return ColumnTransformer(pasos, remainder="drop", sparse_threshold=0)


def particiones(y: np.ndarray, grupos: np.ndarray | None, solicitados: int, semilla: int):
    """Reducir K sólo si hace falta; nunca aceptar un fold sin ambas clases."""
    clase_min = int(np.bincount((y == 1).astype(int)).min())
    limite = min(solicitados, clase_min)
    if grupos is not None:
        limite = min(limite, len(np.unique(grupos)))
    for k in range(limite, 1, -1):
        try:
            div = (StratifiedKFold(n_splits=k, shuffle=True, random_state=semilla)
                   if grupos is None else
                   StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=semilla))
            folds = list(div.split(np.zeros((len(y), 1)), y, grupos))
            if all(
                np.unique(y[tr]).size == 2 and np.unique(y[te]).size == 2
                and len(set(tr).intersection(te)) == 0
                and (grupos is None or set(grupos[tr]).isdisjoint(set(grupos[te])))
                for tr, te in folds
            ):
                prueba = np.concatenate([te for _, te in folds])
                if sorted(prueba.tolist()) == list(range(len(y))):
                    return folds
        except ValueError:
            pass
    raise ValidacionError("No se pudo generar validación estratificada y sin fuga")


def plan_anidado(y, grupos, cfg: Configuracion):
    """Busca K externo válido también para todas sus validaciones internas."""
    for k in range(cfg.externos, 1, -1):
        try:
            externos = particiones(y, grupos, k, cfg.semilla)
            plan = []
            for j, (tr, te) in enumerate(externos):
                internos = particiones(y[tr], None if grupos is None else grupos[tr],
                                       cfg.internos, cfg.semilla + 100 + j)
                plan.append({"entrenamiento": tr, "prueba": te, "internos": internos})
            return plan
        except ValidacionError:
            continue
    raise ValidacionError("No existe una validación cruzada anidada válida")


def sigma_base(X: np.ndarray, semilla: int, limite: int) -> float:
    """Mediana de distancias sin incorporar observaciones de prueba."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(semilla)
    idx = (np.sort(rng.choice(len(X), size=limite, replace=False))
           if len(X) > limite else np.arange(len(X)))
    d2 = pairwise_distances(X[idx], metric="sqeuclidean")
    val = d2[np.triu_indices(len(idx), 1)]
    pos = val[(val > 1e-12) & np.isfinite(val)]
    if not len(pos):
        raise ValidacionError("No hay distancia positiva para definir sigma RBF")
    return float(np.sqrt(np.median(pos)))


class NPSVM:
    """QP primal equivalente a las formulaciones de la tesis.

    Las funciones propias poseen pérdida epsilon-insensible; las de la clase
    opuesta tienen margen orientado. Regularizado sólo agrega 0.5*b^2.
    """
    def __init__(self, *, C_prox=1., C_sep=1., epsilon=.05,
                 regularizado=False, kernel="lineal", sigma=1.,
                 regla="funcional", solver="CLARABEL", tol_solver=1e-7,
                 tol_fact=1e-4, tol_kkt=2e-3, max_iter=50000,
                 max_rbf_filas=700, max_gram_mb=256.):
        self.C_prox = float(C_prox)
        self.C_sep = float(C_sep)
        self.epsilon = float(epsilon)
        self.regularizado = bool(regularizado)
        self.kernel = kernel
        self.sigma = float(sigma)
        self.regla = regla
        self.solver = solver
        self.tol_solver = tol_solver
        self.tol_fact = tol_fact
        self.tol_kkt = tol_kkt
        self.max_iter = max_iter
        self.max_rbf_filas = max_rbf_filas
        self.max_gram_mb = max_gram_mb
        if min(self.C_prox, self.C_sep, self.sigma) <= 0:
            raise ValueError("C y sigma deben ser estrictamente positivos")
        if kernel not in KERNELS or regla not in ("funcional", "geometrica"):
            raise ValueError("Kernel o regla inválidos")

    def fit(self, X, y):
        try:
            import cvxpy as cp
        except ImportError as e:
            raise RuntimeError("Instala CVXPY y CLARABEL en Colab antes de ajustar") from e
        t0 = time.perf_counter()
        X, y = np.asarray(X, dtype=float), np.asarray(y).ravel()
        if X.ndim != 2 or len(X) != len(y) or set(np.unique(y)) != {-1, 1}:
            raise ValueError("X 2D, y binaria en {-1,+1} con ambas clases")
        if not np.isfinite(X).all():
            raise ValueError("La matriz incluye valores no finitos")
        self.n_features_in_ = X.shape[1]
        self.X_train_ = X.copy() if self.kernel == "rbf" else None
        if self.kernel == "rbf":
            mb = 8 * len(X)**2 / (1024**2)
            if len(X) > self.max_rbf_filas or mb > self.max_gram_mb:
                raise ValidacionError(
                    f"RBF exacto requiere {len(X)} filas y {mb:.1f} MiB sólo para K; "
                    f"límite: {self.max_rbf_filas} filas y {self.max_gram_mb} MiB. "
                    "No se submuestrea silenciosamente. Ejecuta en equipo más potente "
                    "y ajusta límites si corresponde.")
            K = rbf_kernel(X, gamma=1. / (2. * self.sigma**2))
            K = 0.5 * (K + K.T)
            F = K
        else:
            K, F = None, X
        self.planos_, self.diagnosticos_ = [], []
        for clase, signo in ((1, -1), (-1, 1)):
            propia = np.flatnonzero(y == clase)
            ajena = np.flatnonzero(y != clase)
            coef = cp.Variable(F.shape[1]); b = cp.Variable()
            eta = cp.Variable(len(propia)); eta_star = cp.Variable(len(propia))
            xi = cp.Variable(len(ajena))
            fp = F[propia] @ coef + b
            fo = F[ajena] @ coef + b
            restricciones = [
                fp <= self.epsilon + eta,
                -fp <= self.epsilon + eta_star,
                signo * fo + xi >= 1.,
                eta >= 0., eta_star >= 0., xi >= 0.,
            ]
            norma2 = (cp.sum_squares(coef) if K is None else
                      cp.quad_form(coef, cp.psd_wrap(K)))
            f = 0.5 * norma2 + self.C_prox * cp.sum(eta + eta_star) + self.C_sep * cp.sum(xi)
            if self.regularizado:
                f += 0.5 * cp.square(b)
            problema = cp.Problem(cp.Minimize(f), restricciones)
            with warnings.catch_warnings(record=True) as mensajes:
                warnings.simplefilter("always")
                problema.solve(solver=self.solver, warm_start=False, verbose=False,
                               tol_gap_abs=self.tol_solver, tol_gap_rel=self.tol_solver,
                               tol_feas=self.tol_solver, max_iter=self.max_iter)
            if problema.status != cp.OPTIMAL:
                raise ValidacionError(f"H{clase} solver={self.solver} estado={problema.status}")
            vv = (coef.value, b.value, eta.value, eta_star.value, xi.value)
            if any(x is None or not np.isfinite(x).all() for x in vv):
                raise ValidacionError("Solución CVXPY no finita")
            c = np.asarray(coef.value).reshape(-1)
            bias = float(b.value)
            vmax = max(float(np.max(np.atleast_1d(r.violation()))) for r in restricciones)
            if vmax > self.tol_fact:
                raise ValidacionError(f"Violación primal={vmax:g}")
            norma2_cal = float(c @ c if K is None else c @ K @ c)
            if norma2_cal < -self.tol_fact:
                raise ValidacionError(f"Norma2 negativa: {norma2_cal}")
            norma = math.sqrt(max(0., norma2_cal))
            if self.regla == "geometrica" and norma <= 1e-10:
                raise ValidacionError("||w||~0: distancia geométrica indefinida")

            # Certificado dual por los multiplicadores del primal.
            a, be, ga = [np.asarray(r.dual_value).reshape(-1)
                         for r in restricciones[:3]]
            q = np.zeros(len(y))
            q[propia] = -a + be
            q[ajena] = signo * ga
            wdual2 = (float((X.T @ q) @ (X.T @ q)) if K is None else float(q @ K @ q))
            dual = float(ga.sum() - self.epsilon*(a.sum()+be.sum()) - 0.5*wdual2)
            if self.regularizado:
                dual -= 0.5 * float(q.sum()**2)
            gap = float(problema.value) - dual
            rel = abs(gap) / (1 + abs(float(problema.value)) + abs(dual))
            resid_b = abs((bias if self.regularizado else 0.) - float(q.sum()))
            if rel > self.tol_kkt or resid_b > self.tol_kkt:
                raise ValidacionError(f"KKT: gap_rel={rel:.3g}, residuo_b={resid_b:.3g}")
            self.planos_.append({"clase": clase, "coef": c, "b": bias, "norma": norma})
            self.diagnosticos_.append({
                "clase": clase, "estado": problema.status,
                "objetivo_primal": float(problema.value), "objetivo_dual": dual,
                "gap_relativo": float(rel), "residuo_b": float(resid_b),
                "violacion_primal": vmax, "norma_w": norma,
                "iteraciones": problema.solver_stats.num_iters,
                "segundos_solver": problema.solver_stats.solve_time,
                "advertencias": [str(w.message) for w in mensajes],
            })
        self.segundos_entrenamiento_ = float(time.perf_counter() - t0)
        return self

    def decision_function(self, X):
        if not getattr(self, "planos_", None) or len(self.planos_) != 2:
            raise RuntimeError("El modelo no ha sido ajustado")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Datos de predicción inválidos")
        pred = []
        for i in range(0, len(X), 128):
            lote = X[i:i+128]
            F = (lote if self.kernel == "lineal" else
                 rbf_kernel(lote, self.X_train_, gamma=1. / (2.*self.sigma**2)))
            dist = [np.abs(F @ p["coef"] + p["b"]) /
                    (p["norma"] + np.finfo(float).eps if self.regla == "geometrica" else 1.)
                    for p in self.planos_]
            pred.append(dist[1] - dist[0])  # Signo positivo => más cerca del H asociado a +1.
        return np.concatenate(pred) if pred else np.empty(0)

    def predict(self, X):
        # Empate exacto a favor de +1, igual en ambos modelos.
        return np.where(self.decision_function(X) >= 0, 1, -1)


def candidatos(cfg: Configuracion, kernel: str):
    cs = [2.0**e for e in cfg.exponentes_C]
    ss = cfg.factores_sigma if kernel == "rbf" else (1.,)
    return list(itertools.product(cs, cs, ss))


def ajustar(xt, yt, cfg: Configuracion, *, mod: bool, kernel: str,
            C_prox: float, C_sep: float, factor_sigma: float, semilla: int):
    sigma = (sigma_base(xt, semilla, cfg.muestreo_sigma)*factor_sigma
             if kernel == "rbf" else 1.)
    m = NPSVM(C_prox=C_prox, C_sep=C_sep, regularizado=mod, kernel=kernel,
              sigma=sigma, epsilon=cfg.epsilon, regla=cfg.regla,
              solver=cfg.solver, tol_solver=cfg.tol_solver,
              tol_fact=cfg.tol_fact, tol_kkt=cfg.tol_kkt,
              max_iter=cfg.max_iter, max_rbf_filas=cfg.max_rbf_filas,
              max_gram_mb=cfg.max_gram_mb)
    return m.fit(xt, yt)


def evaluar_base(nombre: str, datos: dict, cfg: Configuracion):
    """Devuelve pliegues, predicciones, selección y auditoría del esquema."""
    X, y = datos["X"], datos["y"]
    grupos, info_grupos = grupos_sin_fuga(X, y, datos["grupos"], datos["ficha"]["duplicates"])
    plan = plan_anidado(y, grupos, cfg)
    filas, preds, seleccion = [], [], []
    ids_fold = []
    for k, etapa in enumerate(plan, start=1):
        tr, te = etapa["entrenamiento"], etapa["prueba"]
        ids_fold.append({"fold": k, "train": tr.tolist(), "test": te.tolist(),
                         "inner": [{"train": tr[a].tolist(), "val": tr[b].tolist()}
                                   for a,b in etapa["internos"]]})
        # Ajustar el preprocesador sólo dentro de cada fold (externo e interno).
        interiores = []
        for a,b in etapa["internos"]:
            ia, ib = tr[a], tr[b]
            p = crear_preprocesador(X.iloc[ia])
            xi = np.asarray(p.fit_transform(X.iloc[ia]), dtype=float)
            xv = np.asarray(p.transform(X.iloc[ib]), dtype=float)
            interiores.append((xi, y[ia], xv, y[ib]))
        p_ext = crear_preprocesador(X.iloc[tr])
        xe = np.asarray(p_ext.fit_transform(X.iloc[tr]), dtype=float)
        xp = np.asarray(p_ext.transform(X.iloc[te]), dtype=float)
        for kernel in cfg.kernels:
            for modelo in MODELOS:
                mod = modelo == "NPSVM_mod"
                fila = {
                    "Base": nombre, "Kernel": kernel, "Modelo": modelo,
                    "Pliegue": k, "K_externo": len(plan),
                    "K_interno": len(interiores),
                    "N_entrenamiento": len(tr), "N_prueba": len(te),
                    "BACCU": np.nan, "ACCU": np.nan, "AUC": np.nan,
                    "BACCU_interno": np.nan, "C_prox": np.nan, "C_sep": np.nan,
                    "factor_sigma": np.nan, "sigma_fitted": np.nan,
                    "b1": np.nan, "b2": np.nan, "segundos_ajuste": np.nan,
                    "gap_max": np.nan, "violacion_max": np.nan,
                    "Estado": "fallo", "Error": "", "Candidatos_fallidos": 0,
                }
                # No intentar miles de ajustes RBF inviables; registrar fallo explícito.
                if kernel == "rbf":
                    mb_externo = 8 * len(tr)**2 / (1024**2)
                    if len(tr) > cfg.max_rbf_filas or mb_externo > cfg.max_gram_mb:
                        fila["Error"] = (f"RBF exacto omitido por límite de recursos: "
                                         f"{len(tr)} filas de entrenamiento, "
                                         f"Gram={mb_externo:.1f} MiB; "
                                         f"límite={cfg.max_rbf_filas} filas / {cfg.max_gram_mb} MiB. "
                                         "No se generó BACCU")
                        filas.append(fila)
                        if cfg.mostrar_progreso:
                            print(f"  {nombre} rbf {modelo} fold {k}: NO EVALUADO - límite de recursos")
                        continue
                buenos = []
                for C1, C2, sf in candidatos(cfg, kernel):
                    scores = []
                    errores = []
                    for j,(xi, yi, xv, yv) in enumerate(interiores):
                        try:
                            m = ajustar(xi, yi, cfg, mod=mod, kernel=kernel,
                                        C_prox=C1, C_sep=C2, factor_sigma=sf,
                                        semilla=cfg.semilla+10000+j+k)
                            scores.append(float(balanced_accuracy_score(yv, m.predict(xv))))
                        except Exception as exc:
                            # Guardar el candidato completo como fallido; no usar los fold exitosos.
                            errores.append(f"inner={j+1} {type(exc).__name__}: {str(exc)[:250]}")
                            break
                    ok = not errores and len(scores) == len(interiores)
                    seleccion.append({
                        "Base": nombre, "Kernel": kernel, "Modelo": modelo,
                        "Pliegue": k, "C_prox": C1, "C_sep": C2,
                        "factor_sigma": sf, "BACCU_interno": float(np.mean(scores)) if ok else np.nan,
                        "Estado": "ok" if ok else "fallo", "Error": " | ".join(errores),
                    })
                    if ok:
                        buenos.append((float(np.mean(scores)), C1, C2, sf))
                    else:
                        fila["Candidatos_fallidos"] += 1
                if buenos:
                    # Desempate determinista, sin redondear la métrica.
                    mejor = sorted(buenos, key=lambda x: (-x[0], x[1], x[2], x[3]))[0]
                    _, C1, C2, sf = mejor
                    fila.update(BACCU_interno=mejor[0], C_prox=C1, C_sep=C2, factor_sigma=sf)
                    try:
                        m = ajustar(xe, y[tr], cfg, mod=mod, kernel=kernel,
                                    C_prox=C1, C_sep=C2, factor_sigma=sf,
                                    semilla=cfg.semilla+10000+k)
                        scores = m.decision_function(xp)
                        ypred = np.where(scores >= 0, 1, -1)
                        fila.update({
                            "BACCU": float(balanced_accuracy_score(y[te], ypred)),
                            "ACCU": float(accuracy_score(y[te], ypred)),
                            "AUC": float(roc_auc_score(y[te], scores)),
                            "sigma_fitted": m.sigma,
                            "b1": m.planos_[0]["b"], "b2": m.planos_[1]["b"],
                            "segundos_ajuste": m.segundos_entrenamiento_,
                            "gap_max": max(a["gap_relativo"] for a in m.diagnosticos_),
                            "violacion_max": max(a["violacion_primal"] for a in m.diagnosticos_),
                            "Estado": "ok",
                        })
                        for ix, yt, yp, sc in zip(te, y[te], ypred, scores):
                            preds.append({"Base": nombre, "Kernel": kernel, "Modelo": modelo,
                                          "Pliegue": k, "Indice_original": int(ix),
                                          "y_verdadera": int(yt), "y_predicha": int(yp),
                                          "score_clase_positiva": float(sc)})
                    except Exception as exc:
                        fila["Error"] = f"Externo {type(exc).__name__}: {str(exc)[:1000]}"
                else:
                    fila["Error"] = "Todos los candidatos internos fallaron; consultar seleccion.csv"
                filas.append(fila)
                if cfg.mostrar_progreso:
                    print(f"  {nombre} {kernel} {modelo} fold {k}/{len(plan)} "
                          f"{fila['Estado']} BACCU={fila['BACCU']}", flush=True)
    return filas, preds, seleccion, ids_fold, info_grupos


def resumir_por_base(detalle: pd.DataFrame) -> pd.DataFrame:
    registros = []
    for (base, ker, modelo), grupo in detalle.groupby(["Base", "Kernel", "Modelo"], sort=False):
        esperado = int(grupo["K_externo"].iloc[0])
        exitosos = grupo[(grupo["Estado"] == "ok") & grupo["BACCU"].notna()]
        completo = len(grupo) == esperado and len(exitosos) == esperado
        z = {"Base": base, "Kernel": ker, "Modelo": modelo,
             "Pliegues_validos": len(exitosos), "Pliegues_esperados": esperado,
             "Completo": bool(completo)}
        for m in ("BACCU", "ACCU", "AUC", "segundos_ajuste"):
            z[m+"_media"] = float(exitosos[m].mean()) if completo else np.nan
            z[m+"_de"] = float(exitosos[m].std(ddof=1)) if completo else np.nan
        registros.append(z)
    return pd.DataFrame(registros)


def resumir_deltas(resumen: pd.DataFrame) -> pd.DataFrame:
    tabla = resumen.pivot(index=["Base", "Kernel"], columns="Modelo", values="BACCU_media")
    # No calcular si faltó alguno de los dos modelos o un solo fold.
    tabla = tabla.reindex(columns=list(MODELOS))
    tabla["Delta_BACCU_pp"] = 100 * (tabla["NPSVM_mod"] - tabla["NPSVM"])
    return tabla.reset_index()


def escribir_tabla_tex(resumen: pd.DataFrame, ruta: Path, kernel: str, modo: str):
    """Tabla parcial para los DOS modelos, nunca reemplaza tabla de seis."""
    d = resumen[resumen["Kernel"] == kernel].set_index(["Base", "Modelo"])
    lineas = [
        "% GENERADO AUTOMATICAMENTE. Solo NPSVM y NPSVM_mod.",
        "% " + ("PRELIMINAR: NO PRESENTAR COMO RESULTADO FINAL." if modo != "formal" else
                 "FORMAL: REVISAR KKT, DATOS Y PROTOCOLO ANTES DE PUBLICAR."),
        r"\begin{table}[H]", r"\centering\small",
        r"\caption{BACCU de NPSVM y NPSVM regularizado, "+("lineal" if kernel=="lineal" else "RBF exacto")+r" (\%).}",
        r"\label{tab:c5_parcial_baccu_"+kernel+r"}",
        r"\begin{tabular}{lcc}", r"\hline",
        "Base & NPSVM & NPSVM regularizado " + r"\\", r"\hline",
    ]
    for base in NOMBRES:
        valores = []
        for modelo in MODELOS:
            try:
                r = d.loc[(base, modelo)]
                if not r["Completo"]: raise KeyError("incompleto")
                valores.append(f"${100*r['BACCU_media']:.2f} \\pm {100*r['BACCU_de']:.2f}$")
            except KeyError:
                valores.append(r"\textemdash{}")
        lineas.append(base+" & "+" & ".join(valores)+r" \\")
    lineas += [r"\hline", r"\end{tabular}", r"\end{table}"]
    ruta.write_text("\n".join(lineas)+"\n", encoding="utf-8")


def versiones():
    x = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "cvxpy", "clarabel", "threadpoolctl"):
        try:
            x[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            x[pkg] = "NO INSTALADO"
    return x


def ejecutar(zip_path: Path, nombres: tuple[str,...], cfg: Configuracion, salida: Path):
    datos = cargar_bases(zip_path)
    for n in nombres:
        if n not in datos:
            raise ValueError(f"Base desconocida {n}")
    if versiones()["cvxpy"] == "NO INSTALADO" or versiones()["clarabel"] == "NO INSTALADO":
        raise RuntimeError("Falta CVXPY o CLARABEL. En Google Colab instala con "
                           "pip install cvxpy clarabel antes de ejecutar modelos.")
    salida.mkdir(parents=True, exist_ok=True)
    (salida/"protocolo.json").write_text(json.dumps({
        "configuracion": asdict(cfg), "seleccion_bases": nombres,
        "versiones": versiones(), "zip_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
        "hashes_csv": {n: datos[n]["hash"] for n in nombres},
        "advertencia": ("PILOTO: no usar en tablas definitivas" if cfg.modo == "piloto" else
                        "FORMAL: revisar integridad del modelo, protocolo y resultados")
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    detalles, predicciones, selecciones, registros_grupos, splits = [], [], [], [], {}
    with threadpool_limits(limits=1):
        for nombre in nombres:
            if cfg.mostrar_progreso: print(f"\n=== Evaluando {nombre} ===", flush=True)
            filas, pred, sel, plan, info = evaluar_base(nombre, datos[nombre], cfg)
            detalles.extend(filas); predicciones.extend(pred); selecciones.extend(sel)
            registros_grupos.append(dict(Base=nombre, **info))
            splits[nombre] = plan
            # Guardar avances después de cada base, incluso cuando haya fallos.
            pd.DataFrame(detalles).to_csv(salida/"resultados_por_pliegue.csv", index=False)
            pd.DataFrame(predicciones).to_csv(salida/"predicciones_externas.csv", index=False)
            pd.DataFrame(selecciones).to_csv(salida/"seleccion_interna.csv", index=False)
            pd.DataFrame(registros_grupos).to_csv(salida/"auditoria_grupos.csv", index=False)
            (salida/"indices_pliegues.json").write_text(
                json.dumps(splits, ensure_ascii=False, indent=1), encoding="utf-8")
    df = pd.DataFrame(detalles)
    resumen = resumir_por_base(df)
    delta = resumir_deltas(resumen)
    resumen.to_csv(salida/"resumen_BACCU_por_base.csv", index=False)
    delta.to_csv(salida/"deltas_BACCU_pp.csv", index=False)
    for ker in cfg.kernels:
        escribir_tabla_tex(resumen, salida/f"tabla_NPSVM_{ker}.tex", ker, cfg.modo)
    return resumen, delta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", default="Bases_Tesis_16_Colab.zip")
    parser.add_argument("--base", default="Sonar", choices=["Todas", *NOMBRES])
    parser.add_argument("--modo", default="piloto", choices=["piloto", "formal"])
    parser.add_argument("--kernel", default="lineal", choices=["lineal", "rbf", "ambos"])
    parser.add_argument("--salida", default="resultados_cap5")
    parser.add_argument("--exponentes", default=None,
                        help="Ej.: '-4,0' o '-4,0,4'; se eligen Cprox y Csep por separado")
    parser.add_argument("--factores-sigma", default="0.5,1,2")
    parser.add_argument("--max-rbf-filas", type=int, default=700)
    parser.add_argument("--sin-progreso", action="store_true")
    args = parser.parse_args(argv)
    if args.exponentes is None:
        expo = (-2, 0) if args.modo == "piloto" else (-4, 0, 4)
    else:
        expo = tuple(int(x) for x in args.exponentes.split(","))
    factores = tuple(float(x) for x in args.factores_sigma.split(","))
    kernels = KERNELS if args.kernel == "ambos" else (args.kernel,)
    cfg = Configuracion(
        modo=args.modo, externos=3 if args.modo == "piloto" else 5,
        internos=2 if args.modo == "piloto" else 3,
        exponentes_C=expo, factores_sigma=factores, kernels=kernels,
        max_rbf_filas=args.max_rbf_filas, mostrar_progreso=not args.sin_progreso)
    nombres = NOMBRES if args.base == "Todas" else (args.base,)
    resumen, delta = ejecutar(Path(args.zip), nombres, cfg, Path(args.salida))
    print("\n=== BACCU medio ± DE por pliegue externo ===")
    print(resumen[["Base","Kernel","Modelo","BACCU_media","BACCU_de","Completo"]].to_string(index=False))
    print("\n=== Delta puntos porcentuales ===")
    print(delta.to_string(index=False))
    print("\nResultado en", Path(args.salida).resolve())
    print("ADVERTENCIA:", "EXPLORATORIO" if args.modo == "piloto" else
          "FORMAL sujeto a auditoría y concordancia con la metodología de la tesis")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
