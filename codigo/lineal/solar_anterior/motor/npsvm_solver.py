"""NPSVM lineal original y modificado, NUEVA implementación del problema primal.

Cada plano (+1 o -1) resuelve:
 min 1/2||w||² + (mod)*1/2 b² + Cown sum(eta+eta*) + Csep sum(xi)
 s.a.  Xown w + b <= epsilon+eta
        -(Xown w + b) <= epsilon+eta*
        signo (Xother w+b) + xi >= 1
        eta,eta*,xi >= 0.
Signo=-1 para plano de +1; signo=+1 para plano de -1.

C1=C2=Cown y C3=C4=Csep, siguiendo los MATLAB de la investigación.
El estado OPTIMAL_INACCURATE jamás se acepta SOLO por el estado: exige
factibilidad y certificado dual/KKT igual que las demás soluciones.
"""
from __future__ import annotations
import math
import time
import warnings
from dataclasses import dataclass
import numpy as np

TOL_FACT = 1e-4
TOL_KKT = 2e-3

class FalloNumerico(RuntimeError):
    pass

@dataclass
class Plano:
    clase: int
    w: np.ndarray
    b: float
    norma: float
    diagnostico: dict


def _certificar(prob, restricciones, coef, bias, eta, eta2, xi,
                X, y, clase, signo, eps, Cown, Csep, mod, solver):
    """Certificado primal-dual sin cambiar la función objetivo."""
    if prob.status not in ('optimal','optimal_inaccurate'):
        raise FalloNumerico(f'{solver} status={prob.status}')
    vals=(coef.value,bias.value,eta.value,eta2.value,xi.value)
    if any(v is None or not np.isfinite(v).all() for v in vals):
        raise FalloNumerico(f'{solver}: variables no finitas')
    w=np.asarray(coef.value,dtype=float).ravel()
    b=float(bias.value)
    n_w=float(np.linalg.norm(w))
    viol=float(max(np.max(np.atleast_1d(r.violation())) for r in restricciones))
    if not np.isfinite(viol) or viol>TOL_FACT:
        raise FalloNumerico(f'{solver}: factibilidad={viol:.3g}')
    own=np.flatnonzero(y==clase);other=np.flatnonzero(y!=clase)
    duales=[r.dual_value for r in restricciones[:3]]
    if any(v is None for v in duales):
        raise FalloNumerico(f'{solver}: sin certificado dual')
    a,bb,g=(np.asarray(v,dtype=float).ravel() for v in duales)
    if any(not np.isfinite(v).all() for v in (a,bb,g)):
        raise FalloNumerico(f'{solver}: multiplicadores no finitos')
    if min(float(np.min(v)) for v in (a,bb,g)) < -TOL_FACT:
        raise FalloNumerico(f'{solver}: duales negativos')
    if np.max(a)>Cown+TOL_FACT or np.max(bb)>Cown+TOL_FACT or np.max(g)>Csep+TOL_FACT:
        raise FalloNumerico(f'{solver}: multiplicadores fuera de cota')
    q=np.zeros(len(y),dtype=float)
    q[own]=-a+bb
    q[other]=signo*g
    wdual=X.T@q
    resid_w=float(np.linalg.norm(w-wdual)/(1+np.linalg.norm(w)))
    resid_b=float(abs((b if mod else 0.)-q.sum()))
    dual=float(g.sum()-eps*(a.sum()+bb.sum())-.5*np.dot(wdual,wdual))
    if mod: dual-=.5*float(q.sum()**2)
    primal=float(prob.value)
    gap=float(abs(primal-dual)/(1+abs(primal)+abs(dual)))
    if not np.isfinite([primal,dual,gap,resid_w,resid_b]).all():
        raise FalloNumerico(f'{solver}: certificado no finito')
    if gap>TOL_KKT or resid_b>TOL_KKT or resid_w>TOL_KKT:
        raise FalloNumerico(f'{solver}: KKT gap={gap:.3g}, resid_w={resid_w:.3g}, resid_b={resid_b:.3g}')
    # La norma puede acercarse a cero; se conserva la regla de Julio: ||w|| + eps_maquina.
    return Plano(clase,w,b,n_w,{
        'clase':clase,'solver':solver,'status':str(prob.status),
        'gap_relativo':gap,'residuo_w_rel':resid_w,'residuo_b':resid_b,
        'violacion_primal':viol,'objetivo_primal':primal,'objetivo_dual':dual,
        'norma_w':n_w,'iteraciones':getattr(prob.solver_stats,'num_iters',None)})


def _ajustar_plano(X,y,clase,eps,Cown,Csep,mod):
    import cvxpy as cp
    own=np.flatnonzero(y==clase);other=np.flatnonzero(y!=clase)
    signo=-1 if clase==1 else 1
    d=X.shape[1]
    w=cp.Variable(d)
    b=cp.Variable()
    eta=cp.Variable(len(own)); eta2=cp.Variable(len(own)); xi=cp.Variable(len(other))
    fown=X[own]@w+b
    fother=X[other]@w+b
    restr=[fown<=eps+eta,-fown<=eps+eta2,
           signo*fother+xi>=1,eta>=0,eta2>=0,xi>=0]
    objetivo=.5*cp.sum_squares(w)+Cown*cp.sum(eta+eta2)+Csep*cp.sum(xi)
    if mod:objetivo+=.5*cp.square(b)
    prob=cp.Problem(cp.Minimize(objetivo),restr)
    if not prob.is_dcp():raise FalloNumerico('Problema de optimización no convexo según DCP')
    disponibles=set(cp.installed_solvers())
    intentos=[
        ('CLARABEL',dict(tol_gap_abs=1e-7,tol_gap_rel=1e-7,tol_feas=1e-7,max_iter=50000)),
        ('OSQP',dict(eps_abs=1e-7,eps_rel=1e-7,max_iter=100000,polishing=True)),
        ('CLARABEL',dict(tol_gap_abs=1e-8,tol_gap_rel=1e-8,tol_feas=1e-8,max_iter=100000)),
        ('SCS',dict(eps=2e-6,max_iters=80000)),
    ]
    causas=[]
    for solver,kwargs in intentos:
        if solver not in disponibles:
            causas.append(f'{solver}: no instalado');continue
        try:
            with warnings.catch_warnings(record=True) as warn:
                warnings.simplefilter('always')
                prob.solve(solver=solver,warm_start=False,verbose=False,**kwargs)
            plano=_certificar(prob,restr,w,b,eta,eta2,xi,X,y,clase,signo,eps,Cown,Csep,mod,solver)
            plano.diagnostico['advertencias']=[str(v.message) for v in warn]
            plano.diagnostico['intentos_previos']=causas
            return plano
        except Exception as exc:
            causas.append(f'{solver}: {type(exc).__name__}: {exc}')
    raise FalloNumerico('Plano '+str(clase)+' sin solucion verificable. '+' | '.join(causas))


class NPSVMLineal:
    def __init__(self, eps, C1, C3, regularizado=False):
        self.eps,self.C1,self.C3,self.regularizado=float(eps),float(C1),float(C3),bool(regularizado)
        if self.eps<0 or min(self.C1,self.C3)<=0:raise ValueError('Parámetros incorrectos')
        self.planos=[]

    def fit(self,X,y):
        X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=int).ravel()
        if X.ndim!=2 or len(X)!=len(y) or not np.isfinite(X).all() or set(np.unique(y))!={-1,1}:
            raise ValueError('X,Y invalidos o clase ausente')
        t0=time.perf_counter();cpu0=time.process_time()
        self.n_features_=X.shape[1]
        self.planos=[_ajustar_plano(X,y,clase,self.eps,self.C1,self.C3,self.regularizado)
                     for clase in (1,-1)]
        self.segundos_entrenamiento_=time.perf_counter()-t0
        self.segundos_cpu_=time.process_time()-cpu0
        return self

    def decision_function(self,X):
        if len(self.planos)!=2:raise ValueError('Modelo no entrenado')
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_ or not np.isfinite(X).all():
            raise ValueError('Matriz de predicción incorrecta')
        ds=[np.abs(X@pl.w+pl.b)/(pl.norma+np.finfo(float).eps) for pl in self.planos]
        return ds[1]-ds[0]  # >=0 indica más cercano al hiperplano +1

    def predict(self,X):
        return np.where(self.decision_function(X)>=0,1,-1)
