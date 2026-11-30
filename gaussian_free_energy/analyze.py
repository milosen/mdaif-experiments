"""Refit rates from results.json and draw the thesis figure (graphics/aif/lqr_gaussian.pdf)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open('runs.py').read().split('if __name__')[0])
r=json.load(open('results.json'))
def rate(g, floor):
    h=np.array(g)-floor; k=np.arange(len(h)); m=(h>1e-6)&(h<1e-1)&(k>3)
    if m.sum()<5: return None
    return float(np.exp(np.polyfit(k[m],np.log(h[m]),1)[0]))
summ={"arms":{},"sweep":{},"gd":{}}
for a,d in r["arms"].items():
    for e,x in d["runs"].items():
        g=np.array(x["gap"]); conv = a.split(",")[1]!="0.0" and g[-1]<1e-6
        floor=g.min() if conv else 0.0
        summ["arms"][f"{a}|{e}"]={"eta_max":d["eta_max"],"gt":d["gt"],"floor":float(floor),"rate":rate(g,floor) if a.split(",")[1]!="0.0" else None,
                                 "gap100":float(g[100]-floor),"gap599":float(g[-1]-floor)}
for T,d in r["sweep"].items():
    for e,x in d["runs"].items():
        g=np.array(x["gap"]); floor=g.min()
        summ["sweep"][f"{T}|{e}"]={"eta_max":d["eta_max"],"eta_theory":d["eta_theory"],"floor":float(floor),"rate":rate(g,floor)}
for a,d in r["gd"].items():
    summ["gd"][a]={"lr":d["lr"],"gap100":d["gap"][100],"gap600":d["gap"][-1]}
json.dump(summ,open("summary.json","w"),indent=1)
for s,v in summ.items():
    print(s); [print("  ",k,v2) for k,v2 in v.items()]

# ---- figure ----
plt.rcParams.update({"font.size":7,"font.family":"serif","axes.linewidth":0.6,"lines.linewidth":1.0})
fig,ax=plt.subplots(1,3,figsize=(6.6,2.15),gridspec_kw={"width_ratios":[1.2,1,0.9]})
teal="#0E5A63"; orange="#C0661A"
arm_style={"1.0,1.0":(teal,"β=1"),"1.0,0.1":("#5B9AA0","β=0.1"),"1.0,0.0":(orange,"β=0")}
for a,(c,lab) in arm_style.items():
    d=r["arms"][a]; e=max(d["runs"],key=float); g=np.array(d["runs"][e]["gap"])
    floor=summ["arms"][f"{a}|{e}"]["floor"]; h=np.maximum(g-floor,1e-12)
    ax[0].semilogy(h,color=c,label=f"MD, {lab}")
for a,(c,lab) in [("1.0,1.0",arm_style["1.0,1.0"]),("1.0,0.1",arm_style["1.0,0.1"])]:
    g=np.array(r["gd"][a]["gap"]); ax[0].semilogy(np.maximum(g,1e-12),"--",color=c,lw=0.8,label=f"GD, {lab}")
ax[0].set_ylim(1e-9,2e3); ax[0].set_xlabel("iteration $k$"); ax[0].set_ylabel(r"$\Gamma(\pi_k)-\Gamma^\star$")
ax[0].legend(frameon=False,fontsize=6,loc="lower center",bbox_to_anchor=(0.6,0.0)); ax[0].set_title("(a) convergence",fontsize=7)
# (b) rate vs horizon
Ts=[10,30,100]; obs=[];bnd=[]
for T in Ts:
    e=f"{1/(T+1):.4g}"; obs.append(1-summ["sweep"][f"{T}|{e}"]["rate"]); bnd.append(1/(T+1))
ax[1].loglog(Ts,obs,"o-",color=teal,ms=3,label=r"measured, $\eta=1/(T+1)$")
ax[1].loglog(Ts,bnd,"s--",color="gray",ms=3,label=r"finite-space bound $1/(T+1)$")
ax[1].set_xlabel("horizon $T$"); ax[1].set_ylabel("contraction per step, $1-q$"); ax[1].legend(frameon=False,fontsize=6)
ax[1].set_title("(b) rate against horizon",fontsize=7)
# (c) ellipses, T=30, beta=1
d=r["arms"]["1.0,1.0"]; e=max(d["runs"],key=float); T=30
K=[Kref.copy() for _ in range(T)]; Sg=[Sref.copy() for _ in range(T)]
for _ in range(600):
    K,Sg=md_step(K,Sg,1.0,1.0,float(e),T)
Co=moments(K,Sg,T); Cr=moments([Kref]*T,[Sref]*T,T)
def ell(a,Cm,**kw):
    w,V=np.linalg.eigh(Cm); th=np.linspace(0,2*np.pi,120); P=V@np.diag(np.sqrt(w))@np.vstack([np.cos(th),np.sin(th)]); a.plot(P[0],P[1],**kw)
for i,t in enumerate([0,10,20,30]):
    ell(ax[2],Cr[t],color="gray",lw=0.7,alpha=0.35+0.2*i)
    ell(ax[2],Co[t],color=teal,lw=0.9,alpha=0.35+0.2*i)
ell(ax[2],Pt,color="k",ls="--",lw=0.9)
ax[2].set_aspect("equal"); ax[2].set_xlim(-2,2); ax[2].set_ylim(-2.6,2.6)
ax[2].set_xlabel("position"); ax[2].set_ylabel("velocity"); ax[2].set_title("(c) state marginals",fontsize=7)
plt.tight_layout(pad=0.3)
plt.savefig("lqr_gaussian.pdf"); plt.savefig("lqr_gaussian.png",dpi=150)
