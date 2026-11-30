"""Planned runs for the Ch5 Gaussian free-energy experiment.
1) rate arms, 2) horizon sweep (largest stable step, fitted rate), 3) Euclidean GD baseline.
Writes results.json; figures are made by plot.py."""
import json, numpy as np, cvxpy as cp
import autograd.numpy as anp
from autograd import grad

dt=0.1
A=np.array([[1,dt],[0,1]]); B=np.array([[0.5*dt**2],[dt]]); n,p=2,1; G=np.hstack([A,B])
Sw=np.diag([1e-4,1e-3]); S0=np.diag([1.0,0.5]); R=np.array([[0.1]])
Pt=np.diag([0.05,0.05]); Pti=np.linalg.inv(Pt)
Kref=np.zeros((p,n)); Sref=np.eye(p)

def moments(K,Sg,T):
    C=[S0]
    for t in range(T):
        c=C[-1]; k=K[t]
        Xt=np.block([[c,-c@k.T],[-k@c,k@c@k.T+Sg[t]]]); C.append(G@Xt@G.T+Sw)
    return C

def gamma(K,Sg,lam,beta,T):
    C=[S0]; v=0.0; Si=np.linalg.inv(Sref)
    for t in range(T):
        c=C[-1]; k=K[t]; Saa=k@c@k.T+Sg[t]; v+=np.trace(R@Saa)
        if beta>0:
            dK=k-Kref
            v+=beta*0.5*(np.trace(Si@Sg[t])-p+np.linalg.slogdet(Sref)[1]-np.linalg.slogdet(Sg[t])[1]+np.trace(dK.T@Si@dK@c))
        Xt=np.block([[c,-c@k.T],[-k@c,Saa]]); C.append(G@Xt@G.T+Sw)
    for t in range(1,T+1):
        v+=lam*0.5*(np.trace(Pti@C[t])-n+np.linalg.slogdet(Pt)[1]-np.linalg.slogdet(C[t])[1])
    return v

def md_step(K,Sg,lam,beta,eta,T):
    C=moments(K,Sg,T); Ms=[lam*0.5*(Pti-np.linalg.inv(C[t])) for t in range(T+1)]
    S=Ms[T].copy(); Kn=[None]*T; Sn=[None]*T; w=1/eta+beta
    for t in reversed(range(T)):
        H=np.zeros((n+p,n+p))
        if t>0: H[:n,:n]=Ms[t]
        H[n:,n:]=R; H=H+G.T@S@G
        for (k,sg,wj) in [(K[t],Sg[t],1/eta),(Kref,Sref,beta)]:
            if wj>0:
                E=np.hstack([k,np.eye(p)]); H=H+wj*0.5*E.T@np.linalg.inv(sg)@E
        Haa=H[n:,n:]; Has=H[n:,:n]; Hss=H[:n,:n]
        if np.min(np.linalg.eigvalsh(Haa))<=0: return None
        Kn[t]=np.linalg.solve(Haa,Has); Sn[t]=w*np.linalg.inv(2*Haa)
        S=Hss-Has.T@np.linalg.solve(Haa,Has)
    return Kn,Sn

def run_md(lam,beta,eta,T,iters):
    K=[Kref.copy() for _ in range(T)]; Sg=[Sref.copy() for _ in range(T)]
    v=[gamma(K,Sg,lam,beta,T)]
    for k in range(iters):
        out=md_step(K,Sg,lam,beta,eta,T)
        if out is None: return np.array(v),k
        K,Sg=out; v.append(gamma(K,Sg,lam,beta,T))
    return np.array(v),None

def ground_truth(lam,beta,T):
    X=[cp.Variable((n+p,n+p),PSD=True) for _ in range(T)]
    cons=[X[0][:n,:n]==S0]; Cs=[S0]
    for t in range(T):
        Cn=G@X[t]@G.T+Sw; Cs.append(Cn)
        if t+1<T: cons.append(X[t+1][:n,:n]==Cn)
    obj=0
    for t in range(T): obj+=cp.trace(R@X[t][n:,n:])
    if lam>0:
        for t in range(1,T+1): obj+=lam*0.5*(cp.trace(Pti@Cs[t])-n+np.linalg.slogdet(Pt)[1]-cp.log_det(Cs[t]))
    if beta>0:
        Si=np.linalg.inv(Sref); E=np.hstack([Kref,np.eye(p)])
        for t in range(T):
            Y=cp.Variable((p,p),PSD=True)
            cons.append(cp.bmat([[X[t][n:,n:]-Y,X[t][n:,:n]],[X[t][:n,n:],X[t][:n,:n]]])>>0)
            obj+=beta*0.5*(cp.trace(Si@E@X[t]@E.T)-p+np.linalg.slogdet(Sref)[1]-cp.log_det(Y))
    pr=cp.Problem(cp.Minimize(obj),cons); pr.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    return float(pr.value)

def fit_rate(gap, lo=1e-8, hi=1e-1):
    k=np.arange(len(gap)); m=(gap>lo)&(gap<hi)&(k>5)
    if m.sum()<10: return None
    sl=np.polyfit(k[m],np.log(gap[m]),1)[0]; return float(np.exp(sl))

def largest_stable_eta(lam,beta,T,iters=300):
    lo,hi=1e-3,4.0
    for _ in range(25):
        mid=np.sqrt(lo*hi)
        _,fail=run_md(lam,beta,mid,T,iters)
        if fail is None: lo=mid
        else: hi=mid
    return float(lo)

# ---- Euclidean GD baseline on (K, log-Cholesky of Sigma) (p=1: Sigma=exp(2 l)) ----
def gamma_param(theta,lam,beta,T):
    C=S0; v=0.0; Si=1.0/Sref[0,0]
    for t in range(T):
        k=anp.reshape(theta[3*t:3*t+2],(1,2)); s2=anp.exp(2*theta[3*t+2])
        Saa=anp.dot(anp.dot(k,C),k.T)[0,0]+s2; v=v+R[0,0]*Saa
        if beta>0:
            v=v+beta*0.5*(Si*s2-1-anp.log(s2)+Si*anp.dot(anp.dot(k,C),k.T)[0,0])
        Csa=-anp.dot(C,k.T)
        Xt=anp.concatenate([anp.concatenate([C,Csa],1),anp.concatenate([Csa.T,anp.reshape(Saa,(1,1))],1)],0)
        C=anp.dot(anp.dot(G,Xt),G.T)+Sw
        if lam>0:
            v=v+lam*0.5*(anp.trace(anp.dot(Pti,C))-n+np.linalg.slogdet(Pt)[1]-anp.log(anp.linalg.det(C)))
    return v

def run_gd(lam,beta,T,lr,iters):
    th=np.zeros(3*T); g=grad(lambda x: gamma_param(x,lam,beta,T)); v=[float(gamma_param(th,lam,beta,T))]
    for k in range(iters):
        th=th-lr*g(th); val=float(gamma_param(th,lam,beta,T))
        if not np.isfinite(val): return None
        v.append(val)
    return np.array(v)

if __name__=="__main__":
    out={}
    T=30; iters=600
    # 1) rate arms
    arms=[(0.0,1.0),(1.0,1.0),(1.0,0.1),(1.0,0.0)]
    out["arms"]={}
    for lam,beta in arms:
        gt=ground_truth(lam,beta,T); etamax=largest_stable_eta(lam,beta,T)
        res={"gt":gt,"eta_max":etamax,"runs":{}}
        for eta in sorted({round(0.5*etamax,4), round(0.1*etamax,4)}):
            v,fail=run_md(lam,beta,eta,T,iters); gap=v-gt
            res["runs"][str(eta)]={"gap":gap.tolist(),"fail":fail,"rate":fit_rate(gap)}
        out["arms"][f"{lam},{beta}"]=res
        print("arm",lam,beta,"gt",gt,"eta_max",etamax,{e:(r["rate"],r["gap"][100] if len(r["gap"])>100 else None) for e,r in res["runs"].items()},flush=True)
    # 2) horizon sweep, EFE weighting lam=beta=1
    out["sweep"]={}
    for T2 in [10,30,100]:
        gt=ground_truth(1.0,1.0,T2); em=largest_stable_eta(1.0,1.0,T2)
        rows={}
        for eta in [1/(T2+1), 0.5*em]:
            v,fail=run_md(1.0,1.0,eta,T2,1500); rows[f"{eta:.4g}"]={"rate":fit_rate(v-gt),"fail":fail,"gap":(v-gt).tolist()}
        out["sweep"][str(T2)]={"gt":gt,"eta_max":em,"eta_theory":1/(T2+1),"runs":rows}
        print("T",T2,"eta_max",em,"1/(T+1)",1/(T2+1),{e:r["rate"] for e,r in rows.items()},flush=True)
    # 3) GD baseline on arm (1,0.1) and (1,1)
    out["gd"]={}
    for lam,beta in [(1.0,1.0),(1.0,0.1)]:
        gt=out["arms"][f"{lam},{beta}"]["gt"]; best=None
        for lr in [3e-2,1e-2,3e-3,1e-3,3e-4]:
            v=run_gd(lam,beta,T,lr,iters)
            if v is None: continue
            g=v-gt
            if best is None or g[-1]<best[1][-1]: best=(lr,g)
        out["gd"][f"{lam},{beta}"]={"lr":best[0],"gap":best[1].tolist()}
        print("gd",lam,beta,"lr",best[0],"gap@100,600",best[1][100],best[1][-1],flush=True)
    json.dump(out,open("results.json","w"))
