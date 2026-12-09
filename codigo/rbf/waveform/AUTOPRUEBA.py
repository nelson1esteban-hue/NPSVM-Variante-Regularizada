"""Pruebas algebraicas y numéricas; nunca genera resultados formales."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import rbf_kernel
from ejecutar_rbf import Problema,GRID,ROOT,NOMBRES,cargar

def primal_independiente(K,y,clase,mod,eps,c):
    # Factor exacto de Gram para problema pequeño de comprobación únicamente.
    eig,U=np.linalg.eigh(K); F=U*np.sqrt(np.maximum(eig,0)); n=len(y)
    own=np.flatnonzero(y==clase);other=np.flatnonzero(y!=clase);s=-clase
    # Variables w, b, eta+ y eta- (propia), xi (otra).
    m=len(own);h=len(other);dim=n+1+2*m+h
    M=np.zeros((2*m+h,dim));rhs=np.r_[np.full(2*m,-eps),np.ones(h)]
    M[:m,:n]=-F[own];M[:m,n]=-1;M[:m,n+1:n+1+m]=np.eye(m)
    M[m:2*m,:n]=F[own];M[m:2*m,n]=1;M[m:2*m,n+1+m:n+1+2*m]=np.eye(m)
    M[2*m:,:n]=s*F[other];M[2*m:,n]=s;M[2*m:,n+1+2*m:]=np.eye(h)
    def fun(z):return .5*(z[:n]@z[:n])+.5*mod*z[n]**2+c*z[n+1:].sum()
    def jac(z):return np.r_[z[:n],mod*z[n],np.full(2*m+h,c)]
    z=np.r_[np.zeros(n+1),np.zeros(2*m),np.ones(h)]
    r=minimize(fun,z,jac=jac,method='SLSQP',bounds=[(None,None)]*(n+1)+[(0,None)]*(2*m+h),constraints=[{'type':'ineq','fun':lambda z:M@z-rhs,'jac':lambda z:M}],options={'ftol':1e-11,'maxiter':1000})
    assert r.success,r.message
    return r.fun

def main():
    assert len(GRID)==1350 and len(NOMBRES)==16
    for b in NOMBRES:
        d=cargar(ROOT/'Bases_Tesis_16_Colab.zip',b,solar_fuente='uci')
        assert len(d['folds'])==10
        print('OK datos locales',b,d['X'].shape)
    rng=np.random.default_rng(87)
    X=np.r_[rng.normal(-1,.7,(8,2)),rng.normal(1,.7,(7,2))]; y=np.r_[np.ones(8),-np.ones(7)]
    for p in (.125,1.,8.):
        K=rbf_kernel(X,gamma=1/(2*p));assert np.allclose(K,np.exp(-cdist(X,X,'sqeuclidean')/(2*p)))
        for mod in (False,True):
            for clase in (1,-1):
                problem=Problema(K,y,clase,mod)
                for eps,c in ((.1,.5),(.4,2.)):
                    sol=problem.resolver(eps,c);v=primal_independiente(K,y,clase,mod,eps,c)
                    assert abs(sol.diag['primal']-v)/(1+abs(v))<2e-3,(sol.diag,v)
    print('AUTOPRUEBA OK: 16 datos locales, 24 comparaciones dual/primal, kernels y rejilla.')
if __name__=='__main__':main()
