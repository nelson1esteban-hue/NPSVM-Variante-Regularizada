"""NPSVM lineal: los dos problemas primales explícitos, sin cambio de modelo."""
import time
import numpy as np
from scipy import sparse as sp

TOL_SOLVER = 1e-7
TOL_FACT = 1e-4
TOL_KKT = 2e-3


def matrices_qp(own, other, epsilon, cown, csep, regularizado, clase):
    # z = [w,b,eta1,eta2,xi]; Gz <= h, incluyendo holguras >= 0.
    a, d = own.shape
    b = len(other)
    U = sp.csc_matrix(np.column_stack((own, np.ones(a))))
    V = sp.csc_matrix(clase * np.column_stack((other, np.ones(b))))
    I, J = sp.eye(a, format='csc'), sp.eye(b, format='csc')
    Zaa, Zab, Zba = sp.csc_matrix((a,a)), sp.csc_matrix((a,b)), sp.csc_matrix((b,a))
    G = sp.bmat([[U,-I,Zaa,Zab],[-U,Zaa,-I,Zab],[V,Zba,Zba,-J]], format='csc')
    m = 2*a+b
    G = sp.vstack([G,sp.hstack([sp.csc_matrix((m,d+1)),-sp.eye(m,format='csc')])],format='csc')
    h = np.r_[np.full(2*a,epsilon),-np.ones(b),np.zeros(m)]
    P = sp.diags(np.r_[np.ones(d),float(regularizado),np.zeros(m)],format='csc')
    q = np.r_[np.zeros(d+1),np.full(2*a,cown),np.full(b,csep)]
    return P,q,G,h


def resolver(P,q,G,h):
    import clarabel
    cfg = clarabel.DefaultSettings()
    cfg.verbose = False
    cfg.max_iter = 500
    cfg.max_threads = 1
    cfg.tol_gap_abs = cfg.tol_gap_rel = cfg.tol_feas = TOL_SOLVER
    sol = clarabel.DefaultSolver(P,q,G,h,[clarabel.NonnegativeConeT(len(h))],cfg).solve()
    estado = str(sol.status)
    if estado not in ('Solved','AlmostSolved'):
        raise RuntimeError(f'CLARABEL: {estado}')
    x, dual = np.asarray(sol.x,dtype=float), np.asarray(sol.z,dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(dual).all():
        raise RuntimeError('Solución no finita')
    px = P @ x
    primal = float(.5*x@px+q@x)
    dual_obj = float(-.5*x@px-h@dual)
    slack = h-G@x
    viol = float(max(0,-np.min(slack),-np.min(dual)))
    resid = float(np.linalg.norm(px+q+G.T@dual,np.inf)/(1+np.linalg.norm(q,np.inf)))
    gap = abs(primal-dual_obj)/(1+abs(primal)+abs(dual_obj))
    compl = float(np.sum(np.abs(slack*dual))/(1+abs(primal)+abs(dual_obj)))
    if not np.isfinite([primal,dual_obj,viol,resid,gap,compl]).all() or viol>TOL_FACT or max(resid,gap,compl)>TOL_KKT:
        raise RuntimeError(f'Certificado QP inválido: viol={viol:g}, resid={resid:g}, gap={gap:g}, compl={compl:g}')
    return x,dict(estado=estado,objetivo=primal,objetivo_dual=dual_obj,violacion=viol,residuo=resid,gap=gap,complementariedad=compl)


def ajustar_predecir(X,y,Xtest,epsilon,cown,csep,regularizado):
    t0,c0=time.perf_counter(),time.process_time()
    planos=[]
    for clase in (1,-1):
        P,q,G,h=matrices_qp(X[y==clase],X[y!=clase],epsilon,cown,csep,regularizado,clase)
        z,diag=resolver(P,q,G,h)
        w,b=z[:X.shape[1]],float(z[X.shape[1]])
        planos.append((w,b,float(np.linalg.norm(w)),diag))
    cpu,wall=time.process_time()-c0,time.perf_counter()-t0
    dist=[np.abs(Xtest@w+b)/(norma+np.finfo(float).eps) for w,b,norma,_ in planos]
    score=dist[1]-dist[0]
    if not np.isfinite(score).all(): raise RuntimeError('Score no finito')
    return np.where(score>=0,1,-1),score,planos,cpu,wall
