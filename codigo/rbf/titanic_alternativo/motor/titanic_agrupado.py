"""Reduccion exacta por filas (X,y) identicas, exclusivamente en train.
Cada coeficiente agregado Q_g=sum_i q_i tiene cota C*n_g.
Para epsilon>0, min sum_i |q_i|=|Q_g|, alcanzable con q_i=Q_g/n_g.
El kernel, la suma de coeficientes, norma y perdidas ponderadas se conservan.
"""
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from dual_rbf import Problema, Plano, FalloNumerico


def agrupar(X,y):
    u,inv,n=np.unique(np.column_stack((X,y)),axis=0,return_inverse=True,return_counts=True)
    if not np.array_equal(u[inv,:-1],X) or not np.array_equal(u[inv,-1],y):
        raise ValueError('Agrupacion no reconstruye datos originales')
    return u[:,:-1],u[:,-1].astype(int),n,inv


def kernel_agrupado(X,y,tr,te,p):
    U,Y,N,_=agrupar(X[tr],y[tr]); K=rbf_kernel(U,U,gamma=1/(2*p)); K=(K+K.T)*.5
    T=rbf_kernel(X[te],U,gamma=1/(2*p))
    return K,T,Y,N


class ProblemaAgrupado(Problema):
    def __init__(self,K,y,clase,mod,counts):
        super().__init__(K,y,clase,mod)
        self.counts=np.asarray(counts,dtype=float)
        if self.counts.shape!=(self.n,) or np.any(self.counts<1):raise ValueError('Multiplicidades invalidas')

    def vectores(self,eps,c):
        n,m=self.n,self.m
        lin=self.lin.copy();lin[n:]=eps
        caps=c*self.counts
        l=np.r_[-caps,np.zeros(m),np.full(2*m,-np.inf)]
        u=np.r_[caps,caps[self.own],np.zeros(2*m)]
        if self.s==1:l[self.other]=0
        else:u[self.other]=0
        if not self.mod:l=np.r_[l,0.];u=np.r_[u,0.]
        return lin,l,u

    def certificar(self,x,b,eps,c,tol_fact,tol_gap,extra):
        q=np.asarray(x[:self.n],float)
        _,l,u=self.vectores(eps,c);ax=self.A@x
        fact=max(0.,float(np.max(l-ax)),float(np.max(ax-u)))
        if not np.isfinite(x).all() or not np.isfinite(b) or fact>tol_fact:
            raise FalloNumerico(f'Factibilidad agrupada: {fact:g}')
        val=self.K@q;norm2=float(q@val)
        if norm2 < -1e-8*max(1.,float(q@q)):raise FalloNumerico('Norma RKHS negativa')
        norm2=max(norm2,0.);norm=float(np.sqrt(norm2))
        if norm<=1e-12:raise FalloNumerico('Norma RKHS casi nula')
        f=val+b
        prox=self.counts[self.own]@np.maximum(np.abs(f[self.own])-eps,0)
        sep=self.counts[self.other]@np.maximum(1-self.s*f[self.other],0)
        primal=.5*norm2+(.5*b*b if self.mod else 0)+c*(prox+sep)
        dual=self.s*q[self.other].sum()-eps*np.abs(q[self.own]).sum()-.5*norm2-(.5*q.sum()**2 if self.mod else 0)
        gap=float(abs(primal-dual)/(1+abs(primal)+abs(dual)))
        if not np.isfinite([primal,dual,gap]).all() or gap>tol_gap:raise FalloNumerico(f'Brecha relativa: {gap:g}')
        return Plano(q,float(b),norm,dict(factibilidad=fact,brecha=gap,primal=float(primal),dual=float(dual),norma=norm,b=float(b),motor_busqueda='OSQP_agrupado_exacto',grupos=self.n,n_original=int(self.counts.sum()),**extra))
