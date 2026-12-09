"""Verifica equivalencia de la reducción sin depender de OSQP."""
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from sklearn.metrics.pairwise import rbf_kernel
from ejecutar_rbf import cargar_base, GRID, ROOT, sha
from dual_rbf import Problema
from titanic_agrupado import agrupar, ProblemaAgrupado


def solve_scipy(p,eps,c):
    q,l,u=p.vectores(eps,c); H=p.H.toarray();H=H+H.T-np.diag(H.diagonal())
    A=p.A.toarray();eq=(l==u); constraints=[]
    if eq.any():constraints.append(LinearConstraint(A[eq],l[eq],u[eq]))
    if (~eq).any():constraints.append(LinearConstraint(A[~eq],l[~eq],u[~eq]))
    r=minimize(lambda x:.5*x@H@x+q@x,np.zeros(p.dim),jac=lambda x:H@x+q,method='SLSQP',constraints=constraints,options={'ftol':1e-11,'maxiter':2000})
    if not r.success:raise RuntimeError(r.message)
    return r.x,r.fun


def main():
    X,y,perm,folds,info=cargar_base('Titanic');assert len(GRID)==1350 and len(folds)==10
    assert info['origen'].startswith('extraida_de_titanic.mat')
    print('Titanic:',X.shape, 'perm:',sha(np.ascontiguousarray(perm,dtype='<i8').tobytes()))
    for i,(tr,te) in enumerate(folds,1):
        U,Y,N,inv=agrupar(X[tr],y[tr]);assert N.sum()==len(tr)
        assert np.array_equal(U[inv],X[tr]);assert np.array_equal(Y[inv],y[tr])
        print('fold',i,'train',len(tr),'grupos',len(U),'test',len(te))
    # Independently optimize both full and grouped duals on a replicated sample.
    X0=np.array([[0.,0.],[0.,0.],[0.,0.],[1.,.2],[1.,.2],[-1.,1.],[-1.,1.],[2.,1.],[2.,1.],[0.,0.]])
    y0=np.array([1,1,1,-1,-1,1,1,-1,-1,-1]);U,Y,N,inv=agrupar(X0,y0)
    count=0
    for p in (.125,1.,8.):
        K=rbf_kernel(X0,gamma=1/(2*p)); G=rbf_kernel(U,gamma=1/(2*p))
        for mod in (False,True):
            for clase in (1,-1):
                a=Problema(K,y0,clase,mod);b=ProblemaAgrupado(G,Y,clase,mod,N)
                for eps,c in ((.1,.5),(.4,2.)):
                    xx,v=solve_scipy(a,eps,c);zz,w=solve_scipy(b,eps,c)
                    assert abs(v-w)<1e-7*(1+abs(v)),(v,w)
                    q=zz[:len(U)][inv]/N[inv]
                    tt=np.abs(q[a.own]);xp=np.r_[q,tt]
                    lin,l,h=a.vectores(eps,c);ax=a.A@xp
                    assert np.max(l-ax)<1e-7 and np.max(ax-h)<1e-7
                    assert abs(q@K@q-zz[:len(U)]@G@zz[:len(U)])<1e-7
                    assert abs(.5*q@K@q+.5*mod*q.sum()**2+lin@xp-w)<1e-7*(1+abs(w))
                    count+=1
    print('OK:',count,'comparaciones independientes de objetivos, factibilidad y norma RKHS')

if __name__=='__main__':main()
