#!/usr/bin/env python3
"""PneumoniaMNIST RBF: selección TRAIN/VAL; ajuste TRAIN+VAL y TEST oficial.
Motor ADMM espectral de problemas convexos con holguras eliminadas exactamente.
TWSVM usa estabilización explícita delta I en parámetros aumentados.
"""
import argparse, csv, hashlib, itertools, json, os, platform, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from filelock import FileLock, Timeout
import importlib.metadata as md

ROOT=Path(__file__).resolve().parent
MODELS=('SVM','TWSVM','TBSVM','NPSVM','NPSVM_mod')
SEED=2026; EPS=.05; CS=(.25,1.); FACTORS=(.5,1.,2.); DELTA=1e-4
VERSION='cap6-rbf-1.0'; TOL=2e-3

def save(p,d):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def read(p,default=None):
    return json.loads(Path(p).read_text(encoding='utf8')) if Path(p).exists() else default

def csv_save(p,rs):
    if not rs: return
    cols=list(dict.fromkeys(k for r in rs for k in r)); p=Path(p); tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rs); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def load_data(root):
    from medmnist import PneumoniaMNIST
    root.mkdir(parents=True,exist_ok=True); splits={}; hashes={}
    for s in ('train','val','test'):
        d=PneumoniaMNIST(split=s,root=str(root),download=True,size=28)
        x=np.asarray(d.imgs,dtype=np.float64).reshape(len(d.imgs),784)/255.
        y=np.where(np.asarray(d.labels).ravel()==1,1,-1).astype(int)
        splits[s]=(x,y)
        hashes[s]={'n':len(y),'normal':int((y==-1).sum()),'pneumonia':int((y==1).sum()),'sha256_img':hashlib.sha256(x.tobytes()).hexdigest(),'sha256_labels':hashlib.sha256(y.tobytes()).hexdigest()}
    # Windows y Linux pueden usar distinto tamaño entero nativo; verificar etiquetas también como int32/int64.
    ref=read(ROOT/'referencia_lineal.json')['particiones']
    for s,h in hashes.items():
        for k in ('n','normal','pneumonia','sha256_img'):
            if h[k]!=ref[s][k]: raise ValueError(f'{s}: {k} no coincide con auditoría lineal')
        y=splits[s][1]; candidates={hashlib.sha256(y.astype(t).tobytes()).hexdigest() for t in ('<i4','<i8')}
        if ref[s]['sha256_labels'] not in candidates: raise ValueError(f'{s}: etiquetas no coinciden con lineal')
    return splits,hashes

def prep(x,z,dims=48):
    tr=make_pipeline(StandardScaler(),PCA(n_components=dims,whiten=True,svd_solver='randomized',random_state=SEED))
    return tr.fit_transform(x),tr.transform(z)

def subsample(x,y,n,seed):
    rng=np.random.default_rng(seed); ids=[]
    for c in (-1,1):
        idx=np.flatnonzero(y==c); k=max(1,round(n*len(idx)/len(y))); ids.extend(rng.choice(idx,k,replace=False))
    ids=np.sort(ids); return x[ids],y[ids]

def sigma_base(x):
    ids=np.sort(np.random.default_rng(SEED).choice(len(x),min(180,len(x)),replace=False))
    d=pdist(x[ids]); d=d[d>1e-6]; return float(np.median(d))

def metrics(y,p,s):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[-1,1]).ravel()
    return dict(Accuracy=float(accuracy_score(y,p)),BACCU=float(balanced_accuracy_score(y,p)),F1=float(f1_score(y,p,pos_label=1,zero_division=0)),AUC=float(roc_auc_score(y,s)),Sensibilidad=float(tp/(tp+fn)),Especificidad=float(tn/(tn+fp)),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

class Spectrum:
    def __init__(self,x,sigma):
        t=time.perf_counter(); cpu=time.process_time()
        K=rbf_kernel(x,gamma=1/(2*sigma*sigma)); K=(K+K.T)*.5
        d,U=eigh(K,overwrite_a=True,check_finite=False,driver='evd'); del K
        if d.min() < -1e-9*max(1.,d.max()): raise ValueError('Gram no PSD')
        # No Nyström, no submuestreo formal. Solo eliminación de ruido espectral relativo.
        self.cutoff=float(1e-12*max(1.,d.max())); self.d=np.where(d>self.cutoff,d,0.)
        self.U=np.ascontiguousarray(U); self.ones=self.U.sum(axis=0); self.n=len(x)
        self.sec=time.perf_counter()-t; self.cpu=time.process_time()-cpu
    def solve(self,y,clase,model,C,D,maxiter):
        d,U,h=self.d,self.U,self.ones; own=y==clase; opp=~own; sign=-clase
        twin=model in ('TWSVM','TBSVM'); reg=DELTA if model=='TWSVM' else D if twin else float(model=='NPSVM_mod')
        # En coordenadas espectrales a: regularizador NPSVM a^T K a/2;
        # Twin lambda*(||a||²+b²)/2, según sustitución H -> H_K del capítulo 3.
        weights=np.full_like(d,reg) if twin else d
        rho=1.; z=np.zeros(len(y)); u=z.copy(); last={}
        def factors(rho):
            den=weights+rho*d*d
            a_factor=np.divide(rho*d,den,out=np.zeros_like(d),where=den>0)
            shrink=np.clip(1-d*a_factor,0.,1.)
            return a_factor,shrink,reg+rho*np.dot(h*h,shrink)
        af,sh,bd=factors(rho)
        def audit(a,b,f,z,u,rho,it):
            # Holguras mínimas exactas del primal; t pertenece al subgradiente de la pérdida en z.
            v=rho*u; vh=U.T@v
            loss=(.5*np.dot(f[own],f[own]) if twin else C*np.maximum(np.abs(f[own])-EPS,0).sum())
            loss+= (C if twin else D)*np.maximum(1-sign*f[opp],0).sum()
            rr=.5*np.dot(weights*a,a)+.5*reg*b*b; primal=float(rr+loss)
            # Proyección a cajas duales, y a igualdad de sesgo para NPSVM original.
            lo=np.full(len(y),-C); hi=np.full(len(y),C)
            if twin: lo[own]=-np.inf; hi[own]=np.inf
            sep=C if twin else D
            lo[opp]=min(0.,-sign*sep); hi[opp]=max(0.,-sign*sep)
            vv=np.clip(v,lo,hi)
            if not twin and reg==0:
                l=float(np.min(v-hi))-1.; r=float(np.max(v-lo))+1.
                for _ in range(55):
                    m=(l+r)/2
                    if np.clip(v-m,lo,hi).sum()>0: l=m
                    else: r=m
                vv=np.clip(v-(l+r)/2,lo,hi)
            vt=U.T@vv
            conj=(.5*np.dot(vv[own],vv[own]) if twin else EPS*np.abs(vv[own]).sum())+sign*vv[opp].sum()
            dual=float(-conj-.5*(np.dot(d*vt,d*vt)/reg if twin else np.dot(d*vt,vt))-(.5*vv.sum()**2/reg if reg else 0.))
            gap=abs(primal-dual)/(1+abs(primal)+abs(dual))
            resid=float(np.max(np.abs(f-z)))
            g=weights*a+d*vh
            stat=float(np.max(np.abs(g))/(1+max(np.max(np.abs(weights*a)),np.max(np.abs(d*vh)))))
            sb=float(abs(reg*b+v.sum())/(1+abs(reg*b)+abs(v.sum())))
            norm=float(np.linalg.norm(a) if twin else np.sqrt(max(0.,np.dot(d*a,a))))
            return dict(clase=int(clase),estado='optimal_auditado' if max(gap,resid,stat,sb)<=TOL and norm>1e-10 else 'no_convergido',iteraciones=it,objetivo_primal=primal,objetivo_dual=dual,gap_relativo=float(gap),residuo_consenso=resid,estacionariedad_coef_rel=stat,estacionariedad_b_rel=sb,igualdad_dual=float(abs(vv.sum())) if reg==0 else None,norma_w=norm,b=float(b),rango_kernel=int((d>0).sum()),corte_espectral=self.cutoff)
        for it in range(1,maxiter+1):
            q=U.T@(z-u)
            b=float(rho*np.dot(h*sh,q)/bd)
            a=af*(q-b*h)
            f=U@(d*a+b*h)
            old=z; v=f+u; z=v.copy()
            if twin: z[own]=v[own]*rho/(rho+1.)
            else:
                p=v[own]; z[own]=np.sign(p)*np.maximum(np.abs(p)-np.minimum(np.maximum(np.abs(p)-EPS,0.),C/rho),0.)
            # proximal de hinge orientado
            p=sign*v[opp]; z[opp]=sign*(p+np.clip(1-p,0.,(C if twin else D)/rho))
            u=u+f-z
            if it%25==0 or it==maxiter:
                last=audit(a,b,f,z,u,rho,it)
                if last['estado']=='optimal_auditado': return U@a,b,last
                if it%100==0:
                    rp=np.linalg.norm(f-z); rd=rho*np.linalg.norm(z-old)
                    new=min(rho*2,1e5) if rp>10*rd else max(rho/2,1e-6) if rd>10*rp else rho
                    if new!=rho: u*=rho/new;rho=new;af,sh,bd=factors(rho)
                if it%1000==0: print(f'  H{clase:+} iter={it} gap={last["gap_relativo"]:.2g} consenso={last["residuo_consenso"]:.2g}',flush=True)
        raise RuntimeError(f'H{clase}: auditoría ADMM no satisfecha: {last}')

def fit(model,C,D,sigma,x,y,z,sp,maxiter):
    t=time.perf_counter(); cpu=time.process_time(); diag=[]
    if model=='SVM':
        m=SVC(C=C,kernel='rbf',gamma=1/(2*sigma*sigma),cache_size=256,tol=1e-5).fit(x,y)
        sec=time.perf_counter()-t; cp=time.process_time()-cpu; score=m.decision_function(z); pred=m.predict(z); diag=[{'estado':'optimal' if m.fit_status_==0 else 'fallo','n_support':m.n_support_.tolist()}]
        if m.fit_status_!=0: raise RuntimeError('SVC no convergió')
    else:
        ps=[sp.solve(y,k,model,C,D,maxiter) for k in (1,-1)]; sec=time.perf_counter()-t; cp=time.process_time()-cpu
        kz=rbf_kernel(z,x,gamma=1/(2*sigma*sigma)); dist=[np.abs(kz@a+b)/r['norma_w'] for a,b,r in ps]; score=dist[1]-dist[0]; pred=np.where(score>=0,1,-1); diag=[r for _,_,r in ps]
    if not np.isfinite(score).all(): raise ValueError('Score no finito')
    return pred,score,diag,sec,cp

def grid(models,factors):
    return [dict(Modelo=m,C=float(c),D=float(d),factor=float(f)) for f in factors for m in models for c in CS for d in (CS if m in ('TBSVM','NPSVM','NPSVM_mod') else (0.,))]

def key(r):return f'{r["Modelo"]}_{r["C"]:g}_{r["D"]:g}_{r["factor"]:g}'

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--modo',choices=['piloto','formal','autoprueba'],default='piloto'); ap.add_argument('--datos',type=Path,default=ROOT/'datos_medmnist'); ap.add_argument('--salida',type=Path); ap.add_argument('--modelos',default=','.join(MODELS)); ap.add_argument('--hilos',type=int,default=2);ap.add_argument('--max-iter',type=int,default=20000);args=ap.parse_args()
    models=tuple(m.strip() for m in args.modelos.split(','))
    if not models or len(set(models))!=len(models) or not set(models)<=set(MODELS): ap.error('--modelos: utiliza los nombres exactos '+','.join(MODELS))
    if args.hilos<1 or args.max_iter<25: ap.error('--hilos debe ser positivo y --max-iter al menos 25')
    with threadpool_limits(limits=args.hilos):
        if args.modo=='autoprueba':
            rng=np.random.default_rng(55);x=rng.normal(size=(80,4)); y=np.where(x[:,0]+.3*x[:,1]>0,1,-1);z=rng.normal(size=(30,4)); yz=np.where(z[:,0]+.3*z[:,1]>0,1,-1)
            s=sigma_base(x); sp=Spectrum(x,s)
            for m in MODELS:
                p,v,d,t,c=fit(m,.25,.25,s,x,y,z,sp,args.max_iter); print(m,metrics(yz,p,v)['BACCU'],d,flush=True)
            print('AUTOPRUEBA SINTÉTICA OK; no equivale a resultados médicos.');return 0
        out=args.salida or ROOT/f'resultados_cap6_rbf_{args.modo}'
        out.mkdir(parents=True,exist_ok=True)
        try:
            with FileLock(str(out/"ejecucion.lock"),timeout=0):
                return run(args,models)
        except Timeout:
            print("Ya hay una ejecución en esta carpeta. No inicie otra en paralelo sobre el mismo resultado."); return 2

def run(args,models):
    out=args.salida or ROOT/f'resultados_cap6_rbf_{args.modo}';out.mkdir(parents=True,exist_ok=True)
    if not (out/'config.json').exists() and any(p.name!='ejecucion.lock' for p in out.iterdir()):
        raise ValueError('Carpeta no vacía sin configuración RBF. Utiliza otra --salida.')
    splits,hashes=load_data(args.datos)
    factors=FACTORS if args.modo=='formal' else (1.,)
    versions={m:md.version(m) for m in ('numpy','scipy','scikit-learn','medmnist','threadpoolctl','filelock')}
    config=dict(version=VERSION,modo=args.modo,PCA=48,semilla=SEED,eps=EPS,delta_twsvm=DELTA,C=list(CS),factores=list(factors),hashes=hashes,tolerancia=TOL,versiones=versions)
    old=read(out/'config.json');
    if old is not None and old!=config: raise ValueError('Configuración distinta; elige otra carpeta --salida')
    save(out/'config.json',config);save(out/'dataset_auditoria.json',hashes);save(out/'equipo.json',dict(platform=platform.platform(),cpu=platform.processor(),logical_cores=os.cpu_count(),hilos=args.hilos,python=sys.version))
    x,y=splits['train'];z,yz=splits['val']
    if args.modo=='piloto': x,y=subsample(x,y,240,SEED);z,yz=subsample(z,yz,100,SEED+1)
    x,z=prep(x,z);base=sigma_base(x);candidates=grid(models,factors);records=read(out/'checkpoint_seleccion.json',{})
    def export():csv_save(out/'seleccion.csv',[{k:v for k,v in r.items() if k!='diagnosticos'} for r in records.values()])
    for f in factors:
        pending=[r for r in candidates if r['factor']==f and records.get(key(r),{}).get('Estado')!='ok']; sp=None;s=base*f
        if not pending:continue
        for r in pending:
            k=key(r);print(f'VALIDACIÓN {k} | {sum(v.get("Estado")=="ok" for v in records.values())}/{len(candidates)}',flush=True)
            try:
                if r['Modelo']!='SVM' and sp is None: print('Calculando Gram RBF y espectro...',flush=True);sp=Spectrum(x,s)
                p,v,d,t,c=fit(r['Modelo'],r['C'],r['D'],s,x,y,z,sp,args.max_iter)
                records[k]=dict(r,sigma=s,Estado='ok',**metrics(yz,p,v),segundos_fit=t,CPU_fit=c,segundos_Gram=sp.sec if r['Modelo']!='SVM' else 0.,CPU_Gram=sp.cpu if r['Modelo']!='SVM' else 0.,diagnosticos=d)
                print(f'  BACCU={records[k]["BACCU"]:.6f} | fit={t:.2f}s',flush=True)
            except Exception as e:
                records[k]=dict(r,Estado='fallo',Error=str(e));print(f'  FALLO: {e}',flush=True)
            save(out/'checkpoint_seleccion.json',records);export()
        del sp
    best={}
    for m in models:
        rr=[records.get(key(r),{}) for r in candidates if r['Modelo']==m]
        if all(r.get('Estado')=='ok' for r in rr):best[m]=min(rr,key=lambda r:(-r['BACCU'],-r['F1'],r['C'],r['D'],r['factor']))
        else:print(f'{m}: rejilla incompleta; NO se evalúa test',flush=True)
    merged=read(out/'mejores_validacion.json',{}); merged.update(best);save(out/'mejores_validacion.json',merged)
    if args.modo=='piloto':print('PILOTO terminado; no se evaluó test. No publicar.');return 0 if len(best)==len(models) else 2
    x=np.concatenate([splits['train'][0],splits['val'][0]]);y=np.concatenate([splits['train'][1],splits['val'][1]]);z,yz=splits['test'];x,z=prep(x,z);base=sigma_base(x)
    finals=read(out/'checkpoint_final.json',{})
    for m,r in finals.items():
        if m in best and any(r['resumen'][k]!=best[m][k] for k in ('C','D','factor')): raise RuntimeError('Selección distinta del resultado final guardado; revisar antes de reutilizar.')
    def final_export():
        csv_save(out/'resultados.csv',[r['resumen'] for r in finals.values()]);csv_save(out/'predicciones_test.csv',[p for r in finals.values() for p in r['predicciones']])
    for f in sorted({r['factor'] for r in best.values()}):
        sp=None;s=base*f
        for m,r in best.items():
            if r['factor']!=f or m in finals:continue
            try:
                print(f'FINAL {m} factor={f:g} (train+val={len(y)})',flush=True)
                if m!='SVM' and sp is None:sp=Spectrum(x,s)
                p,v,d,t,c=fit(m,r['C'],r['D'],s,x,y,z,sp,args.max_iter)
                secg=sp.sec if m!='SVM' else 0.;cpug=sp.cpu if m!='SVM' else 0.
                summary=dict(Modelo=m,Kernel='RBF',Estado='ok',C=r['C'],D=r['D'],C_prox=r['C'] if m.startswith('NPSVM') else None,C_sep=r['D'] if m.startswith('NPSVM') else None,lambda_TBSVM=r['D'] if m=='TBSVM' else None,delta_TWSVM=DELTA if m=='TWSVM' else None,epsilon=EPS if m.startswith('NPSVM') else None,factor=f,sigma=s,BACCU_val=r['BACCU'],N_train_final=len(y),N_test=len(yz),**metrics(yz,p,v),segundos_fit=t,CPU_fit=c,segundos_Gram=secg,CPU_Gram=cpug,segundos_total_ajuste=t+secg,CPU_total_ajuste=c+cpug)
                finals[m]={'resumen':summary,'diagnosticos':d,'predicciones':[dict(Modelo=m,Indice_test=i,y_verdadera=int(a),y_predicha=int(b),score_positivo=float(c)) for i,(a,b,c) in enumerate(zip(yz,p,v))]};save(out/'checkpoint_final.json',finals);final_export()
                print(f'TEST {m} BACCU={summary["BACCU"]:.6f}',flush=True)
            except Exception as e:
                print(f'FALLO FINAL {m}: {e}',flush=True);save(out/f'incidencia_final_{m}.json',dict(error=str(e),traceback=traceback.format_exc()))
        del sp
    final_export(); complete=all(m in finals for m in MODELS);save(out/'estado.json',dict(completo=complete,modelos_finales=list(finals),modelos_solicitados=list(models)));print('FIN. '+str(out),flush=True);return 0 if all(m in finals for m in models) else 2

if __name__=='__main__':sys.exit(main())
