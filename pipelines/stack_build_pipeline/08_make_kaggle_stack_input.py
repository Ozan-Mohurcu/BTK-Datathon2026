"""Package the EXACT 118-member stack pool into a clean Kaggle-uploadable input
folder: consolidated OOF/test matrices + member manifest + train/test meta.
Reproduces submission_CLAUDE_FINAL.csv bit-for-bit from these files alone."""
import os, numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge

BASE = r"C:\Users\ozanm\Desktop\ML Agent\Datathon 2026"
INP  = BASE + r"\codex\claude_independent_eda\input"
os.makedirs(INP, exist_ok=True)
tr = pd.read_csv(BASE + r"\train.csv"); te = pd.read_csv(BASE + r"\test_x.csv")
y = tr["career_success_score"].values; year = tr["application_year"].values; N=len(y)
def mse(p): return float(np.mean((np.clip(p,0,100)-y)**2))

inv = pd.read_csv(BASE + r"\codex\claude_independent_eda\artifacts\oof_inventory.csv")
inv = inv[(inv.cv_mse < 130) & (inv.has_test)].copy().sort_values("cv_mse").reset_index(drop=True)
O=[];T=[];nm=[];srcs=[]
for _,r in inv.iterrows():
    try:
        o=np.load(r.oof,allow_pickle=True).ravel().astype(float)
        t=np.load(r.test,allow_pickle=True).ravel().astype(float)
    except Exception: continue
    if o.shape[0]!=N or t.shape[0]!=len(te) or np.isnan(o).any() or np.isnan(t).any(): continue
    O.append(np.clip(o,0,100)); T.append(np.clip(t,0,100)); nm.append(r["name"]); srcs.append((r.oof,r.test))
O=np.column_stack(O); T=np.column_stack(T)
order=np.argsort([mse(O[:,i]) for i in range(O.shape[1])]); C=np.corrcoef(O.T); keep=[]
for i in order:
    if all(abs(C[i,j])<0.999 for j in keep): keep.append(i)
Ok=O[:,keep].astype(np.float32); Tk=T[:,keep].astype(np.float32)
members=[nm[i] for i in keep]
manifest=pd.DataFrame({"col":range(len(keep)),"member":members,
                       "oof_src":[os.path.relpath(srcs[i][0],BASE) for i in keep],
                       "test_src":[os.path.relpath(srcs[i][1],BASE) for i in keep],
                       "single_cv_mse":[round(mse(O[:,i]),3) for i in keep]})

np.save(INP+r"\stack_oof.npy", Ok)              # (10000,118) float32 OOF preds
np.save(INP+r"\stack_test.npy", Tk)             # (10000,118) float32 test preds
manifest.to_csv(INP+r"\members_manifest.csv", index=False)
pd.DataFrame({"student_id":tr["student_id"],"career_success_score":y,
              "application_year":year}).to_csv(INP+r"\train_meta.csv", index=False)
pd.DataFrame({"student_id":te["student_id"]}).to_csv(INP+r"\test_ids.csv", index=False)

# sanity: reproduce the submission from packaged files only
ALPHAS=[1,3,10]
tp=np.clip(np.mean([Ridge(alpha=a).fit(Ok.astype(float),y).predict(Tk.astype(float)) for a in ALPHAS],0),0,100)
orig=pd.read_csv(BASE+r"\codex\claude_independent_eda\artifacts\submission_CLAUDE_FINAL.csv")["career_success_score"].values
print("members:",len(keep),"| shapes",Ok.shape,Tk.shape)
print("reproduce max abs diff vs FINAL:", float(np.max(np.abs(tp-orig))))
print("files written to input/:", os.listdir(INP))
# size report
for f in os.listdir(INP):
    print("  %-22s %.2f MB"%(f, os.path.getsize(os.path.join(INP,f))/1e6))
