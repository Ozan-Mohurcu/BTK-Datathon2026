"""Honest meta-stack over diverse BASE OOFs.
Rules to avoid the meta-overfit trap:
 - Drop residual-target arrays (cv>200) and pure-noise/weak text (cv>95).
 - Exclude arrays whose path marks them as already-meta/stack (we stack bases,
   not stacks-of-stacks) to keep the meta-OOF honest.
 - Greedy correlation dedup (keep lower-cv first) so near-identical seeds don't
   give ridge false confidence.
 - Evaluate the meta via NESTED 5-fold (meta fit on outer-train only) -> honest
   CV and honest year-IWCV (the LB proxy from the independent EDA).
"""
import os, numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from scipy.optimize import nnls

BASE = r"C:\Users\ozanm\Desktop\ML Agent\Datathon 2026"
tr = pd.read_csv(BASE + r"\train.csv"); te = pd.read_csv(BASE + r"\test_x.csv")
y = tr["career_success_score"].values; year = tr["application_year"].values; N = len(y)
tr_prop = pd.Series(year).value_counts(normalize=True)
te_prop = te["application_year"].value_counts(normalize=True)
wmap = {v: te_prop.get(v, 0)/tr_prop.get(v, 1e-9) for v in tr_prop.index}
W = np.array([wmap[v] for v in year]); W = W/W.mean()
def mse(p): return float(np.mean((np.clip(p,0,100)-y)**2))
def iw(p):  return float(np.average((np.clip(p,0,100)-y)**2, weights=W))

inv = pd.read_csv(BASE + r"\codex\claude_independent_eda\artifacts\oof_inventory.csv")
# keep usable base models
STACKY = ("meta","stack","honest","importance100","native_text_blend","focused_family",
          "best_meta","medium_stacker","tabpfn3_honest")
def is_stacky(n): return any(s in n.lower() for s in STACKY)
inv = inv[(inv.cv_mse < 95) & (inv.has_test)].copy()
inv = inv[~inv.name.map(is_stacky)].copy()
inv = inv.sort_values("cv_mse").reset_index(drop=True)

# load matrices
oofs, tests, names = [], [], []
for _, r in inv.iterrows():
    try:
        o = np.load(r.oof, allow_pickle=True).ravel().astype(float)
        t = np.load(r.test, allow_pickle=True).ravel().astype(float)
    except Exception: continue
    if o.shape[0]!=N or t.shape[0]!=len(te) or np.isnan(o).any() or np.isnan(t).any(): continue
    oofs.append(np.clip(o,0,100)); tests.append(np.clip(t,0,100)); names.append(r["name"])
O = np.column_stack(oofs); T = np.column_stack(tests)
print("Loaded base pool:", O.shape[1])

# greedy correlation dedup (keep best cv first)
order = np.argsort([mse(O[:,i]) for i in range(O.shape[1])])
keep = []
CORR = np.corrcoef(O.T)
for i in order:
    if all(abs(CORR[i,j]) < 0.985 for j in keep):
        keep.append(i)
print("After corr-dedup (<0.985):", len(keep))
for i in keep: print("  %6.3f cv | %6.3f iw | %s" % (mse(O[:,i]), iw(O[:,i]), names[i]))
Ok = O[:,keep]; Tk = T[:,keep]; kept_names=[names[i] for i in keep]

def nested(meta_fit_predict, weighted=False):
    kf = KFold(5, shuffle=True, random_state=42)
    meta_oof = np.zeros(N)
    for tri, vai in kf.split(Ok):
        meta_oof[vai] = meta_fit_predict(Ok[tri], y[tri], Ok[vai], W[tri] if weighted else None)
    return np.clip(meta_oof,0,100)

def ridge_fp(alpha):
    def f(Xt, yt, Xv, w):
        m = Ridge(alpha=alpha, positive=False)
        m.fit(Xt, yt, sample_weight=w); return m.predict(Xv)
    return f
def nnls_fp(Xt, yt, Xv, w):
    # weighted NNLS via sqrt-weight scaling
    if w is not None:
        sw = np.sqrt(w); Xt = Xt*sw[:,None]; yt = yt*sw
    coef,_ = nnls(Xt, yt); return Xv @ coef

print("\n=== HONEST nested-CV meta ===")
best = None
for alpha in [0.1,0.5,1,2,5,10,20,50]:
    p = nested(ridge_fp(alpha))
    pw = nested(ridge_fp(alpha), weighted=True)
    print("ridge a=%-5.1f  cv %.3f iw %.3f | yearW-ridge cv %.3f iw %.3f"
          % (alpha, mse(p), iw(p), mse(pw), iw(pw)))
p = nested(nnls_fp); pw = nested(nnls_fp, weighted=True)
print("NNLS           cv %.3f iw %.3f | yearW-NNLS   cv %.3f iw %.3f"
      % (mse(p), iw(p), mse(pw), iw(pw)))

# also simple mean of top-k diverse
for k in [3,5,8,len(keep)]:
    pm = Ok[:,:k].mean(1)
    print("mean top-%d diverse: cv %.3f iw %.3f" % (k, mse(pm), iw(pm)))
np.save(BASE + r"\codex\claude_independent_eda\artifacts\stack_pool_oof.npy", Ok)
np.save(BASE + r"\codex\claude_independent_eda\artifacts\stack_pool_test.npy", Tk)
pd.Series(kept_names).to_csv(BASE + r"\codex\claude_independent_eda\artifacts\stack_pool_names.csv", index=False)
print("\nSaved stack pool (%d members) for final build." % len(keep))
