"""Tests extrapolation to residue identities the training set never contained.

Venturing outside known sequence space means scoring a design built from choices
that were not in the training data. Holding out every arm carrying one amino acid
at one varying position reproduces that: the sequence model's one-hot column for
that residue is all zero in training, so the model cannot use it and must infer
from correlated positions. The MD features, by contrast, are measured on the
held-out arms directly, so if the trajectories carry transferable physics this is
where they should win.
"""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ".")
from ba_retrain_eval import prepare_mode
from ml_utils import make_pipeline
from seq_utils import variable_positions

MIN_HELD = 20      # enough held-out arms for a stable AUC
MIN_MINORITY = 8   # enough of the rarer class for the AUC to mean anything

ba, Xmd, y, md_cols, fgc = prepare_mode("ba_500ns_feat_table_280_orient.csv",
                                        "pooled", label_col="Label_corr")
seqs = ba["Sequence"].astype(str).str.strip().tolist()
vp = variable_positions(seqs, min_entropy=0.1)
pairs = [(p, aa) for p in vp for aa in sorted({s[p] for s in seqs})]
Xseq = np.array([[1.0 if s[p] == aa else 0.0 for s in seqs] for p, aa in pairs],
                dtype=float).T

def rf(seed):
    return RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                  class_weight="balanced", random_state=seed)

print(f"{len(y)} arms | {len(vp)} varying positions | {Xseq.shape[1]} one-hot columns\n")
out = []
for p, aa in pairs:
    held = np.array([s[p] == aa for s in seqs])
    nb, nbind = int((~y[held].astype(bool)).sum()), int(y[held].sum())
    if held.sum() < MIN_HELD or min(nb, nbind) < MIN_MINORITY:
        continue
    tr, te = ~held, held
    aucs = {"seq": [], "md": []}
    for seed in range(5):
        aucs["seq"].append(roc_auc_score(
            y[te], rf(seed).fit(Xseq[tr], y[tr]).predict_proba(Xseq[te])[:, 1]))
        aucs["md"].append(roc_auc_score(
            y[te], make_pipeline(fgc, md_cols, clf=rf(seed))
            .fit(Xmd[tr], y[tr]).predict_proba(Xmd[te])[:, 1]))
    r = {"position": p + 1, "aa": aa, "held_out": int(held.sum()),
         "binders": nbind, "nonbinders": nb,
         "seq": np.mean(aucs["seq"]), "md": np.mean(aucs["md"])}
    r["md_minus_seq"] = r["md"] - r["seq"]
    out.append(r)
    print(f"hold out {aa} at position {p+1:<4} n={held.sum():>3} "
          f"({nbind}b/{nb}nb)   seq {r['seq']:.3f}   md {r['md']:.3f}   "
          f"md-seq {r['md_minus_seq']:+.3f}")

if out:
    df = pd.DataFrame(out)
    print(f"\n=== {len(df)} qualifying holdouts ===")
    print(f"  mean seq AUC {df.seq.mean():.3f} | mean md AUC {df.md.mean():.3f}")
    print(f"  MD beats sequence in {int((df.md_minus_seq > 0).sum())}/{len(df)}")
    df.to_csv("analysis/ML/ba_aa_holdout_280.csv", index=False)
else:
    print("no position/residue combination met the size requirements")
