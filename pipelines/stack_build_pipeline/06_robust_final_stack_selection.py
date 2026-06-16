"""Robustly determine the best DEFENSIBLE honest stack for the last submission.
Compare pool variants and check stability across fold seeds. year-IWCV is the
LB proxy (independent EDA). Build final submission with correct test ids."""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge

BASE = r"C:\Users\ozanm\Desktop\ML Agent\Datathon 2026"
tr = pd.read_csv(BASE + r"\train.csv"); te = pd.read_csv(BASE + r"\test_x.csv")
y = tr["career_success_score"].values; year = tr["application_year"].values; N=len(y)
tr_prop=pd.Series(year).value_counts(normalize=True); te_prop=te["application_year"].value_counts(normalize=True)
wmap={v: te_prop.get(v,0)/tr_prop.get(v,1e-9) for v in tr_prop.index}
W=np.array([wmap[v] for v in year]); W=W/W.mean()
def mse(p): return float(np.mean((np.clip(p,0,100)-y)**2))
def iw(p):  return float(np.average((np.clip(p,0,100)-y)**2,weights=W))

inv = pd.read_csv(BASE + r"\codex\claude_independent_eda\artifacts\oof_inventory.csv")
inv = inv[(inv.cv_mse < 130) & (inv.has_test)].copy().sort_values("cv_mse").reset_index(drop=True)
STACKY=("meta","stack","honest","importance100","native_text_blend","focused_family",
        "best_meta","medium_stacker","tabpfn3_honest")
def is_stacky(n): return any(s in n.lower() for s in STACKY)

def load_pool(rows):
    O=[];T=[];nm=[]
    for _,r in rows.iterrows():
        try:
            o=np.load(r.oof,allow_pickle=True).ravel().astype(float)
            t=np.load(r.test,allow_pickle=True).ravel().astype(float)
        except Exception: continue
        if o.shape[0]!=N or t.shape[0]!=len(te) or np.isnan(o).any() or np.isnan(t).any(): continue
        O.append(np.clip(o,0,100)); T.append(np.clip(t,0,100)); nm.append(r["name"])
    return np.column_stack(O), np.column_stack(T), nm

def dedup(O, names, thr):
    order=np.argsort([mse(O[:,i]) for i in range(O.shape[1])]); keep=[]
    C=np.corrcoef(O.T)
    for i in order:
        if all(abs(C[i,j])<thr for j in keep): keep.append(i)
    return keep

def nested_multi(Ok, alpha, seeds=(42,1,2,7,2024)):
    cvs=[];iws=[]
    for s in seeds:
        kf=KFold(5,shuffle=True,random_state=s); moof=np.zeros(N)
        for tri,vai in kf.split(Ok):
            mm=Ridge(alpha=alpha).fit(Ok[tri],y[tri]); moof[vai]=mm.predict(Ok[vai])
        moof=np.clip(moof,0,100); cvs.append(mse(moof)); iws.append(iw(moof))
    return np.mean(cvs),np.std(cvs),np.mean(iws),np.std(iws)

variants = {
 "BASE-only dedup<0.999": load_pool(inv[~inv.name.map(is_stacky)]),
 "FULL incl stacks":      load_pool(inv),
}
print("=== Pool variants: honest nested-CV (5 seeds) ===")
results={}
for label,(O,T,nm) in variants.items():
    for thr in [0.999, 0.995]:
        keep=dedup(O,nm,thr); Ok=O[:,keep]
        best=None
        for a in [1,5,10,30,100]:
            cm,cs,im,isd=nested_multi(Ok,a)
            if best is None or im<best[2]: best=(cm,cs,im,isd,a)
        results[(label,thr)]=(O,T,nm,keep,best)
        print("%-26s thr=%.3f n=%3d -> bestA=%d  CV %.3f±%.3f  IWCV %.3f±%.3f"
              % (label,thr,len(keep),best[4],best[0],best[1],best[2],best[3]))

# pick the most DEFENSIBLE: base-only (no stack-leakage), best IWCV
key=("BASE-only dedup<0.999",0.999)
O,T,nm,keep,best=results[key]
Ok=O[:,keep]; Tk=T[:,keep]; alpha=best[4]
kf=KFold(5,shuffle=True,random_state=42); moof=np.zeros(N)
for tri,vai in kf.split(Ok):
    mm=Ridge(alpha=alpha).fit(Ok[tri],y[tri]); moof[vai]=mm.predict(Ok[vai])
moof=np.clip(moof,0,100)
print("\n=== CHOSEN defensible (base-only) ===")
print("n=%d alpha=%d | honest CV %.3f | honest IWCV %.3f" % (len(keep),alpha,mse(moof),iw(moof)))
final=Ridge(alpha=alpha).fit(Ok,y); tp=np.clip(final.predict(Tk),0,100)
sub=pd.DataFrame({"student_id":te["student_id"].values,"career_success_score":tp})
sub.to_csv(BASE+r"\codex\claude_independent_eda\artifacts\submission_CLAUDE_BASEONLY.csv",index=False)
np.save(BASE+r"\codex\claude_independent_eda\artifacts\baseonly_oof.npy",moof)
np.save(BASE+r"\codex\claude_independent_eda\artifacts\baseonly_test.npy",tp)
pd.Series([nm[i] for i in keep]).to_csv(BASE+r"\codex\claude_independent_eda\artifacts\baseonly_members.csv",index=False)

# also build the FULL-incl-stacks variant (optimistic) for comparison/choice
keyF=("FULL incl stacks",0.999)
Of,Tf,nmf,keepf,bestf=results[keyF]; Okf=Of[:,keepf]; Tkf=Tf[:,keepf]; af=bestf[4]
finalf=Ridge(alpha=af).fit(Okf,y); tpf=np.clip(finalf.predict(Tkf),0,100)
subf=pd.DataFrame({"student_id":te["student_id"].values,"career_success_score":tpf})
subf.to_csv(BASE+r"\codex\claude_independent_eda\artifacts\submission_CLAUDE_FULLPOOL.csv",index=False)
print("Built both submissions (BASEONLY defensible, FULLPOOL optimistic).")
print("test pred means: baseonly %.3f, fullpool %.3f" % (tp.mean(), tpf.mean()))
