"""Inventory every oof.npy under the project, score it (CV MSE + year-IWCV),
pair with its test.npy if present, and dump a ranked table. Leakage-safe: we
only READ existing artifacts; no model is retrained here."""
import os, glob, json
import numpy as np, pandas as pd

BASE = r"C:\Users\ozanm\Desktop\ML Agent\Datathon 2026"
tr = pd.read_csv(BASE + r"\train.csv"); te = pd.read_csv(BASE + r"\test_x.csv")
y = tr["career_success_score"].values
year = tr["application_year"].values
N = len(y)

# year-IWCV weights (clean LB proxy from independent EDA)
tr_prop = pd.Series(year).value_counts(normalize=True)
te_prop = te["application_year"].value_counts(normalize=True)
wmap = {v: te_prop.get(v, 0) / tr_prop.get(v, 1e-9) for v in tr_prop.index}
W = np.array([wmap[v] for v in year]); W = W / W.mean()

def mse(p): return float(np.mean((np.clip(p, 0, 100) - y) ** 2))
def iwcv(p): return float(np.average((np.clip(p, 0, 100) - y) ** 2, weights=W))

rows = []
# pattern A: dirs with oof.npy + test.npy
for f in glob.glob(BASE + r"\**\oof.npy", recursive=True):
    if "claude_independent_eda" in f: continue
    try:
        a = np.load(f, allow_pickle=True).ravel()
    except Exception as e:
        continue
    if a.shape[0] != N or not np.issubdtype(a.dtype, np.number): continue
    if np.isnan(a).any(): continue
    d = os.path.dirname(f)
    tp = os.path.join(d, "test.npy")
    has_test = os.path.exists(tp)
    name = os.path.relpath(d, BASE).replace("\\", "/")
    rows.append(dict(name=name, oof=f, test=tp if has_test else "", has_test=has_test,
                     cv_mse=mse(a), iwcv=iwcv(a)))
# pattern B: named *_oof.npy with *_test.npy sibling (10.06 outputs)
for f in glob.glob(BASE + r"\**\*_oof.npy", recursive=True):
    if "claude_independent_eda" in f: continue
    try: a = np.load(f, allow_pickle=True).ravel()
    except Exception: continue
    if a.shape[0] != N or not np.issubdtype(a.dtype, np.number): continue
    if np.isnan(a).any(): continue
    tp = f.replace("_oof.npy", "_test.npy")
    has_test = os.path.exists(tp)
    name = os.path.relpath(f, BASE).replace("\\", "/").replace("_oof.npy", "")
    rows.append(dict(name=name, oof=f, test=tp if has_test else "", has_test=has_test,
                     cv_mse=mse(a), iwcv=iwcv(a)))

df = pd.DataFrame(rows).drop_duplicates("oof").sort_values("cv_mse").reset_index(drop=True)
df_out = df[["name", "cv_mse", "iwcv", "has_test"]]
pd.set_option("display.max_rows", 200); pd.set_option("display.width", 160)
print("Total usable OOF arrays:", len(df))
print(df_out.to_string())
df.to_csv(BASE + r"\codex\claude_independent_eda\artifacts\oof_inventory.csv", index=False)
print("\nWith test.npy (usable for final submission):", df["has_test"].sum())
