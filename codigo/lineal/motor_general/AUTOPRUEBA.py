"""Autoprueba numérica independiente pequeña; NO reporta resultados de tesis."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
sys.path.insert(0,str(Path(__file__).resolve().parent/'motor'))
from npsvm_solver import NPSVMLineal
from Permutacion_16_profesor import cargar

X=np.array([[-2.1,-.8],[-1.4,.4],[-.6,-1.2],[-1.5,-.3],
            [.7,1.],[1.2,.1],[2.,.8],[1.4,1.6]],dtype=float)
y=np.array([1,1,1,1,-1,-1,-1,-1])


def referencia_scipy(X,y,clase,eps,Cown,Csep,mod):
    d=X.shape[1];own=X[y==clase];other=X[y!=clase]
    n=len(own);m=len(other);q=d+1+2*n+m
    eta=np.arange(d+1,d+1+n)
    eta2=np.arange(d+1+n,d+1+2*n)
    xi=np.arange(d+1+2*n,q)
    A=np.zeros((2*n+m,q));lower=np.empty(2*n+m)
    signo=-1 if clase==1 else 1
    for j,vec in enumerate(own):
        A[j,:d]=-vec;A[j,d]=-1;A[j,eta[j]]=1;lower[j]=-eps
        A[n+j,:d]=vec;A[n+j,d]=1;A[n+j,eta2[j]]=1;lower[n+j]=-eps
    for j,vec in enumerate(other):
        A[2*n+j,:d]=signo*vec;A[2*n+j,d]=signo;A[2*n+j,xi[j]]=1;lower[2*n+j]=1
    z0=np.zeros(q);z0[xi]=1
    lo=np.full(q,-np.inf);lo[d+1:]=0
    def obj(z):
        return .5*(z[:d]@z[:d]+(z[d]**2 if mod else 0))+Cown*(z[eta].sum()+z[eta2].sum())+Csep*z[xi].sum()
    def grad(z):
        a=np.zeros(q);a[:d]=z[:d];a[d]=z[d] if mod else 0
        a[eta]=Cown;a[eta2]=Cown;a[xi]=Csep
        return a
    r=minimize(obj,z0,jac=grad,method='SLSQP',
        bounds=Bounds(lo,np.full(q,np.inf)),
        constraints=[LinearConstraint(A,lower,np.full(len(lower),np.inf))],
        options=dict(ftol=1e-10,maxiter=3000))
    if not r.success:raise RuntimeError('No convergió verificación SciPy: '+str(r.message))
    return float(r.fun)


def objetivo(x,y,plano,eps,Cown,Csep,mod):
    own=y==plano.clase
    f=x@plano.w+plano.b
    proximidad=np.maximum(f[own]-eps,0).sum()+np.maximum(-f[own]-eps,0).sum()
    signo=-1 if plano.clase==1 else 1
    sep=np.maximum(1-signo*f[~own],0).sum()
    return float(.5*(plano.w@plano.w + (plano.b**2 if mod else 0))
                 +Cown*proximidad+Csep*sep)


def main():
    print('Comprobando el optimizador nuevo con SciPy independiente...')
    for eps,c1,c3 in [(.05,.75,1.5),(.2,2.,.5)]:
        for mod in [False,True]:
            model=NPSVMLineal(eps,c1,c3,regularizado=mod).fit(X,y)
            scores=model.decision_function(X)
            assert np.isfinite(scores).all()
            for pl in model.planos:
                ref=referencia_scipy(X,y,pl.clase,eps,c1,c3,mod)
                got=objetivo(X,y,pl,eps,c1,c3,mod)
                diff=abs(got-ref)/(1+abs(ref))
                if diff>2e-3:raise RuntimeError(f'Objetivo discrepa de SciPy: {diff}')
                assert pl.diagnostico['gap_relativo']<=2e-3
                assert pl.diagnostico['violacion_primal']<=1e-4
                print('  OK:', 'regularizado' if mod else 'original', 'plano',pl.clase,
                      'error vs SciPy',f'{diff:.3g}')
    print('Comprobando carga de datos y folds de Image...')
    p=Path(__file__).resolve().parent
    datos=cargar(p/'Bases_Tesis_16_Colab.zip','Image')
    assert datos['X'].shape==(2310,19)
    assert len(datos['folds'])==10
    tests=np.concatenate([v for _,v in datos['folds']])
    assert np.array_equal(np.sort(tests),np.arange(2310))
    print('AUTOPRUEBA APROBADA: matemáticas sintéticas y datos Image')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('AUTOPRUEBA FALLIDA:',type(exc).__name__,exc)
        raise
