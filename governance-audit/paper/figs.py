import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D="/home/claude/gov/res/"
plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":8,"axes.titlesize":8.5,"axes.labelsize":8,
  "xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":6.5,"axes.spines.top":False,"axes.spines.right":False,
  "axes.grid":True,"grid.color":"#E6E2D8","grid.linewidth":0.5,"axes.axisbelow":True,"pdf.fonttype":42})
CFG=["int8","int4","int2","svd_q8_r128","mlp_geo_q8_r128","kan_geo_q8_r128","kan_geo_q4_r192"]
SH={"fp16":"fp16","int8":"int8","int4":"int4","int2":"int2","svd_q8_r128":"SVD-q8","mlp_geo_q8_r128":"MLP-q8","kan_geo_q8_r128":"KAN-q8","kan_geo_q4_r192":"KAN-q4"}
COL={"fp16":"#14213D","int8":"#9DBFE6","int4":"#3B6EA5","int2":"#1F3F66","svd_q8_r128":"#8A94A6","mlp_geo_q8_r128":"#8E6BBF","kan_geo_q8_r128":"#F2A65A","kan_geo_q4_r192":"#E07B24"}
MK={"AG News":"o","SST-2":"s","AI-vs-Human":"^"}
R=pd.read_csv(D+"metrics_long.csv")
piv=R[R.condition=="clean"].pivot_table(index=["config","task"],columns="metric",values="mean")
# Fig 2: churn vs accuracy drop
fig,ax=plt.subplots(figsize=(3.45,2.45))
for c in CFG:
    for t,m in MK.items():
        a0=piv.loc[("fp16",t),"accuracy"]; x=a0-piv.loc[(c,t),"accuracy"]; y=piv.loc[(c,t),"churn"]
        ax.scatter(x,y,marker=m,s=26,color=COL[c],edgecolor="white",linewidth=0.5,zorder=3)
lim=34; ax.plot([0,lim],[0,lim],ls=":",color="#555",lw=0.8); ax.text(15.2,12.4,"churn = accuracy drop",fontsize=6.2,color="#555")
ax.set_xlim(-1.5,21); ax.set_ylim(-1,40); ax.set_xlabel("accuracy drop vs. fp16 (pp)"); ax.set_ylabel("predictions changed vs. fp16 (%)")
ax.annotate("int4, AG News: accuracy +0.1 pp,\nyet 3.4% of outputs flip",xy=(-0.1,3.4),xytext=(9.5,2.2),fontsize=6.2,arrowprops=dict(arrowstyle="-",lw=0.5,color="#333"))
h=[Line2D([],[],ls="none",marker="o",color=COL[c],ms=4,label=SH[c]) for c in CFG]+[Line2D([],[],ls="none",marker=m,color="#555",ms=4,mfc="none",label=t) for t,m in MK.items()]
ax.legend(handles=h,ncol=2,frameon=False,loc="upper left",handletextpad=0.2,columnspacing=0.6,borderaxespad=0.1,labelspacing=0.25)
fig.tight_layout(); fig.savefig("fig_churn.pdf"); plt.close(fig)
# Fig 3: gates (a) per-use matrix (b) sensitivity
U=pd.read_csv(D+"gate_per_use.csv"); S=pd.read_csv(D+"gate_sensitivity.csv")
uses=["AG News","SST-2","AI-vs-Human"]; tier={"AG News":"lenient","SST-2":"moderate","AI-vs-Human":"strict"}
fig,axes=plt.subplots(1,2,figsize=(7.16,2.25),gridspec_kw=dict(width_ratios=[1.25,1]))
ax=axes[0]; ax.grid(False)
for i,c in enumerate(CFG):
    for j,u in enumerate(uses):
        r=U[(U.config==c)&(U.use==u)].iloc[0]
        for k,(col,x0) in enumerate([("accuracy_only",j*2.2),("full",j*2.2+1)]):
            ok=r[col]=="PASS"; flip=(col=="full" and r["accuracy_only"]=="PASS" and not ok)
            ax.add_patch(plt.Rectangle((x0,i),0.95,0.9,color=("#7FB77E" if ok else ("#E07B24" if flip else "#E9C8B5")),lw=0))
            ax.text(x0+0.475,i+0.45,"pass" if ok else ("blocked" if flip else "fail"),ha="center",va="center",fontsize=5.8,color="white" if flip else "#222")
ax.set_xlim(-0.05,6.6); ax.set_ylim(len(CFG),-0.15)
ax.set_yticks([i+0.45 for i in range(len(CFG))]); ax.set_yticklabels([SH[c] for c in CFG])
ax.set_xticks([j*2.2+0.475 for j in range(3)]+[j*2.2+1.475 for j in range(3)])
ax.set_xticklabels(["acc."]*3+["multi"]*3,fontsize=6.3); ax.tick_params(length=0)
for j,u in enumerate(uses): ax.text(j*2.2+0.97,-0.55,f"{u} ({tier[u]})",ha="center",fontsize=6.8)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("(a) release decisions per intended use",pad=13,fontsize=8)
ax=axes[1]
for u,colr in zip(uses,["#E07B24","#8E6BBF","#3B6EA5"]):
    d=S[S.use==u]; ax.step(d.churn_threshold,d.approved_full,where="post",color=colr,lw=1.3,label=f"{u}: multi-criteria")
    ax.plot(d.churn_threshold,d.approved_accuracy_only,ls=(0,(2,2)),color=colr,lw=0.9,label=f"{u}: accuracy only")
ax.axvline(15,color="#555",lw=0.6,ls=":"); ax.text(14.6,0.35,"pre-set lenient limit",fontsize=6,color="#555",ha="right")
ax.set_xlabel("churn limit (%)"); ax.set_ylabel("variants approved (of 7)"); ax.set_ylim(0,7); ax.set_xlim(1,30)
ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(0.0,0.93),fontsize=5.5,handlelength=1.6,ncol=1,labelspacing=0.25); ax.set_ylim(0,9.5); ax.set_title("(b) sensitivity to the churn limit",fontsize=8)
fig.tight_layout(w_pad=1.2); fig.savefig("fig_gates.pdf"); plt.close(fig)
# Fig 4: detector (a) FPR on human essays, (b) evasion
F=pd.read_csv(D+"detector_fairness.csv"); E=pd.read_csv(D+"detector_evasion.csv")
ALL=["fp16"]+CFG
fig,axes=plt.subplots(1,2,figsize=(7.16,2.45))
ax=axes[0]; groups=["non-native: TOEFL essays","native: college essays","native: CS224N abstracts"]; gl=["TOEFL (non-native)","college essays (native)","CS224N abstracts (native)"]
w=0.27
for j,(g,lab,colr) in enumerate(zip(groups,gl,["#E07B24","#3B6EA5","#C9D3E3"])):
    v=F[F.group==g].set_index("config").reindex(ALL)
    ax.bar(np.arange(len(ALL))+(j-1)*w,v.fpr,w,yerr=v.fpr_sd,color=colr,label=lab,error_kw=dict(lw=0.5,capsize=0))
ax.axhline(1.7,color="#14213D",lw=0.7,ls="--",label="fp16 FPR on its own test set (1.7%)")
ax.set_xticks(range(len(ALL))); ax.set_xticklabels([SH[c] for c in ALL],rotation=30,ha="right"); ax.set_ylabel("human essays flagged as AI (%)"); ax.set_ylim(0,105)
ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(0.5,1.25),fontsize=6,handlelength=1)
ax.set_title("(a) false positives on real human writing",pad=24)
ax=axes[1]; conds=["clean","typo10","typo25","drop15"]; cl=["clean","10% typos","25% typos","15% words dropped"]
for j,(c,lab,colr) in enumerate(zip(conds,cl,["#14213D","#9DBFE6","#3B6EA5","#E07B24"])):
    v=E[E.condition==c].set_index("config").reindex(ALL)
    ax.bar(np.arange(len(ALL))+(j-1.5)*0.2,v.fnr,0.2,color=colr,label=lab)
ax.set_xticks(range(len(ALL))); ax.set_xticklabels([SH[c] for c in ALL],rotation=30,ha="right"); ax.set_ylabel("AI essays missed (%)"); ax.set_ylim(0,85)
ax.legend(frameon=False,ncol=4,loc="upper center",bbox_to_anchor=(0.5,1.17),fontsize=6,handlelength=1)
ax.set_title("(b) evasion by simple text edits",pad=24)
fig.tight_layout(w_pad=1.5); fig.savefig("fig_detector.pdf"); plt.close(fig)
# Fig 5: token damage by frequency
T=pd.read_csv(D+"token_damage.csv"); bins=["frequent (≥100)","common (10–99)","rare (1–9)","unseen (0)"]
fig,ax=plt.subplots(figsize=(3.45,2.1))
for c in CFG:
    v=T[(T.config==c)&(T.grouping=="freq_bin")].set_index("group").reindex(bins).knn_retention
    ax.plot(range(4),v,marker="o",ms=3,color=COL[c],lw=1.3 if c.startswith("kan") else 0.9,label=SH[c])
ax.set_xticks(range(4)); ax.set_xticklabels(["frequent (≥100)","common (10–99)","rare (1–9)","unseen (0)"]); ax.set_ylabel("neighbours kept, kNN@10 (%)")
ax.set_xlabel("token frequency in the task training text"); ax.legend(frameon=False,ncol=4,fontsize=5.8,loc="upper center",bbox_to_anchor=(0.5,1.22),handlelength=1.2,columnspacing=0.7)
fig.tight_layout(); fig.savefig("fig_tokens.pdf"); plt.close(fig)
print("ok")
