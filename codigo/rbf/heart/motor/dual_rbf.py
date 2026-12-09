"""Dual exacto NPSVM: reducción algebraica de alpha, beta a q, t>=|q|.
q contiene coeficientes RKHS: q_own=-alpha+beta, q_other=s*gamma.
Con epsilon>0, t=|q_own| al óptimo; no se aproxima la matriz Gram.
min 1/2 q'Kq + mod/2(sum q)^2 + eps sum(t) - s sum(q_other)
original: sum(q)=0. mod: b=sum(q). original: b=multiplicador de sum(q)=0.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
import time

class FalloNumerico(RuntimeError): pass

@dataclass
class Plano:
    q: np.ndarray
    b: float
    norma: float
    diag: dict

class Problema:
    def __init__(self,K,y,clase,mod):
        self.K=K; self.y=y; self.mod=mod; self.n=n=len(y)
        self.own=own=np.flatnonzero(y==clase); self.other=other=np.flatnonzero(y!=clase)
        self.s=-clase; self.m=m=len(own); self.dim=n+m
        # q,t. Filas: identidad (cotas q,t); q_own-t<=0; -q_own-t<=0; sum(q)=0 si original.
        S=sparse.coo_matrix((np.ones(m),(np.arange(m),own)),shape=(m,n)).tocsc()
        I=sparse.eye(m,format='csc')
        A=[sparse.eye(n+m,format='csc'),sparse.hstack([S,-I]),sparse.hstack([-S,-I])]
        if not mod: A.append(sparse.csr_matrix(np.r_[np.ones(n),np.zeros(m)][None,:]))
        self.A=sparse.vstack(A,format='csc')
        self.lin=np.zeros(n+m); self.lin[other]=-self.s
        # Construcción del Hessiano triangular sin almacenar alpha/beta duplicados.
        H=K+1.0 if mod else K
        self.H=sparse.block_diag((sparse.triu(sparse.csc_matrix(H),format='csc'),sparse.csc_matrix((m,m))),format='csc')
        self.solver=None

    def vectores(self,eps,c):
        n,m=self.n,self.m
        lin=self.lin.copy();lin[n:]=eps
        l=np.r_[np.full(n,-c),np.zeros(m),np.full(2*m,-np.inf)]
        u=np.r_[np.full(n,c),np.full(m,c),np.zeros(2*m)]
        if self.s==1:l[self.other]=0
        else:u[self.other]=0
        if not self.mod:l=np.r_[l,0.];u=np.r_[u,0.]
        return lin,l,u

    def certificar(self,x,b,eps,c,tol_fact,tol_gap,extra):
        q=np.array(x[:self.n],dtype=float); t=np.array(x[self.n:],dtype=float)
        _,l,u=self.vectores(eps,c); Ax=self.A@x
        fact=max(0.,float(np.max(l-Ax)),float(np.max(Ax-u)))
        if not np.isfinite(x).all() or not np.isfinite(b) or fact>tol_fact:raise FalloNumerico(f'Factibilidad dual: {fact:g}')
        val=self.K@q; norm2=float(q@val)
        if norm2< -1e-8*max(1.,float(q@q)):raise FalloNumerico('Norma RKHS al cuadrado negativa')
        norm2=max(norm2,0.); norm=float(np.sqrt(norm2))
        if norm<=1e-12:raise FalloNumerico('Norma RKHS casi nula; regla geométrica indefinida')
        f=val+b
        prox=np.maximum(np.abs(f[self.own])-eps,0).sum()
        sep=np.maximum(1-self.s*f[self.other],0).sum()
        primal=.5*norm2+(.5*b*b if self.mod else 0)+c*(prox+sep)
        dual=self.s*q[self.other].sum()-eps*np.abs(q[self.own]).sum()-.5*norm2-(.5*q.sum()**2 if self.mod else 0)
        gap=float(abs(primal-dual)/(1+abs(primal)+abs(dual)))
        if not np.isfinite([primal,dual,gap]).all() or gap>tol_gap:raise FalloNumerico(f'Brecha relativa: {gap:g}')
        return Plano(q,float(b),norm,dict(factibilidad=fact,brecha=gap,primal=float(primal),dual=float(dual),norma=norm,b=float(b),**extra))

    def resolver(self,eps,c,tol_fact=1e-4,tol_gap=2e-3):
        import osqp
        lin,l,u=self.vectores(eps,c)
        issues=[]
        for intento,tol in enumerate((1e-6,1e-8)):
            try:
                start=time.process_time()
                if self.solver is None:
                    self.solver=osqp.OSQP()
                    self.solver.setup(P=self.H,q=lin,A=self.A,l=l,u=u,verbose=False,
                        eps_abs=tol,eps_rel=tol,max_iter=100000,polishing=True,warm_starting=True)
                else:
                    self.solver.update(q=lin,l=l,u=u)
                    self.solver.update_settings(eps_abs=tol,eps_rel=tol,max_iter=100000,polishing=True)
                    if intento: self.solver.warm_start(x=np.zeros(self.dim),y=np.zeros(self.A.shape[0]))
                r=self.solver.solve(raise_error=False)
                cpu=time.process_time()-start
                if r.info.status_val not in (1,2) or r.x is None or r.y is None:raise FalloNumerico(str(r.info.status))
                b=float(r.x[:self.n].sum()) if self.mod else float(r.y[-1])
                return self.certificar(r.x,b,eps,c,tol_fact,tol_gap,dict(solver='OSQP',estado=r.info.status,iteraciones=int(r.info.iter),CPU_QP_s=cpu,intento=intento+1))
            except MemoryError:
                raise
            except Exception as e:
                issues.append(f'{type(e).__name__}: {e}')
        raise FalloNumerico(' | '.join(issues))


def predecir(Ktest,plus,minus):
    score=np.abs(Ktest@minus.q+minus.b)/minus.norma-np.abs(Ktest@plus.q+plus.b)/plus.norma
    if not np.isfinite(score).all():raise FalloNumerico('Score no finito')
    return np.where(score>=0,1,-1),score
