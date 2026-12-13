"""Tests whether sequence keeps its edge as test designs are forced further from training.

Clustering more loosely puts genuinely dissimilar designs in the same group, so a
held-out fold contains sequences the model has seen no close relative of. If the
sequence model's lead is near-neighbour lookup it should collapse as the threshold
drops; if the MD features generalize further in sequence space, the gap should close.
"""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, ".")
from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, RANDOM_STATE, make_pipeline
from seq_utils import sequence_similarity_groups, variable_positions

ba, Xmd, y, md_cols, fgc = prepare_mode("ba_500ns_feat_table_280_orient.csv",
                                        "pooled", label_col="Label_corr")
seqs = ba["Sequence"].astype(str).str.strip().tolist()
vp = variable_positions(seqs, min_entropy=0.1)
Xseq = np.array([[1.0 if s[p] == aa else 0.0 for s in seqs]
                 for p in vp for aa in sorted({s[p] for s in seqs})], dtype=float).T

def rf():
    return RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                  class_weight="balanced", random_state=RANDOM_STATE)

print(f"{len(y)} arms | MD {Xmd.shape[1]} features | sequence {Xseq.shape[1]} features\n")
out = []
for thr in (0.875, 0.75, 0.625, 0.5):
    g = sequence_similarity_groups(seqs, identity_threshold=thr)
    nsp = min(N_SPLITS, len(set(g)))
    res = {"seq": [], "md": []}
    for seed in range(5):
        p = {k: np.zeros(len(y)) for k in res}
        cv = StratifiedGroupKFold(n_splits=nsp, shuffle=True, random_state=seed)
        for tr, te in cv.split(Xmd, y, g):
            p["seq"][te] = rf().fit(Xseq[tr], y[tr]).predict_proba(Xseq[te])[:, 1]
            p["md"][te] = (make_pipeline(fgc, md_cols, clf=rf())
                           .fit(Xmd[tr], y[tr]).predict_proba(Xmd[te])[:, 1])
        for k in res:
            res[k].append(roc_auc_score(y, p[k]))
    row = {"threshold": thr, "clusters": len(set(g)), "folds": nsp,
           "seq": np.mean(res["seq"]), "seq_sd": np.std(res["seq"]),
           "md": np.mean(res["md"]), "md_sd": np.std(res["md"])}
    row["gap"] = row["seq"] - row["md"]
    out.append(row)
    print(f"thr {thr:<6} clusters {row['clusters']:>3} folds {nsp}  "
          f"seq {row['seq']:.4f}+/-{row['seq_sd']:.4f}  "
          f"md {row['md']:.4f}+/-{row['md_sd']:.4f}  gap {row['gap']:+.4f}")
pd.DataFrame(out).to_csv("analysis/ML/ba_seq_vs_md_thresholds.csv", index=False)
