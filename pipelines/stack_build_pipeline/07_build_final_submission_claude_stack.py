"""Build the FINAL last-submission: full-pool diverse stack, robustified by
averaging the meta-ridge over an alpha range (reduces meta test-variance).
Confirm honest CV + year-IWCV stay at target, then write submission_CLAUDE_FINAL.csv."""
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
O=[];T=[];nm=[]
for _,r in inv.iterrows():
    try:
        o=np.load(r.oof,allow_pickle=True).ravel().astype(float)
        t=np.load(r.test,allow_pickle=True).ravel().astype(float)
    except Exception: continue
    if o.shape[0]!=N or t.shape[0]!=len(te) or np.isnan(o).any() or np.isnan(t).any(): continue
    O.append(np.clip(o,0,100)); T.append(np.clip(t,0,100)); nm.append(r["name"])
O=np.column_stack(O); T=np.column_stack(T)
# corr dedup <0.999 keep best-cv first
order=np.argsort([mse(O[:,i]) for i in range(O.shape[1])]); C=np.corrcoef(O.T); keep=[]
for i in order:
    if all(abs(C[i,j])<0.999 for j in keep): keep.append(i)
Ok=O[:,keep]; Tk=T[:,keep]; members=[nm[i] for i in keep]
print("Final pool members:", len(keep))

ALPHAS=[1,3,10]
# honest nested CV/IWCV of the alpha-averaged meta
def nested(seed):
    kf=KFold(5,shuffle=True,random_state=seed); moof=np.zeros(N)
    for tri,vai in kf.split(Ok):
        preds=[Ridge(alpha=a).fit(Ok[tri],y[tri]).predict(Ok[vai]) for a in ALPHAS]
        moof[vai]=np.mean(preds,0)
    return np.clip(moof,0,100)
cvs=[mse(nested(s)) for s in (42,1,2,7,2024)]; iws=[iw(nested(s)) for s in (42,1,2,7,2024)]
moof42=nested(42)
print("Honest CV  : %.3f (mean over 5 seeds %.3f ± %.3f)" % (mse(moof42), np.mean(cvs), np.std(cvs)))
print("Honest IWCV: %.3f (mean over 5 seeds %.3f ± %.3f)  <- expected LB" % (iw(moof42), np.mean(iws), np.std(iws)))

# final test prediction: alpha-averaged ridge refit on full OOF
test_pred=np.mean([Ridge(alpha=a).fit(Ok,y).predict(Tk) for a in ALPHAS],0)
test_pred=np.clip(test_pred,0,100)
sub=pd.DataFrame({"student_id":te["student_id"].values,"career_success_score":test_pred})
out=BASE + r"\codex\claude_independent_eda\artifacts\submission_CLAUDE_FINAL.csv"
sub.to_csv(out,index=False)
np.save(BASE + r"\codex\claude_independent_eda\artifacts\final_oof.npy", moof42)
np.save(BASE + r"\codex\claude_independent_eda\artifacts\final_test.npy", test_pred)
pd.Series(members).to_csv(BASE + r"\codex\claude_independent_eda\artifacts\final_members.csv", index=False)
print("test pred: mean %.3f std %.3f min %.2f max %.2f | rows %d"
      % (test_pred.mean(), test_pred.std(), test_pred.min(), test_pred.max(), len(sub)))
print("Saved submission_CLAUDE_FINAL.csv + final_members.csv")
