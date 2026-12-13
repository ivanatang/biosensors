#!/usr/bin/env python3
"""Asks whether the MD features add anything on top of the sequence they came from.

The plain comparison (sequence model vs MD model) is not the deployment question:
the sequence is always known before any simulation runs, so the only thing that
justifies the compute is information the trajectories add on top of it. Two tests
here answer that directly.

1. A stacked test. The sequence model's predicted probability becomes a single
   feature, and the MD features are offered alongside it. Nested CV generates the
   sequence probability for training rows from inner folds only, so the stacked
   model never sees a sequence probability that was fitted on its own test fold.

2. A within-cluster concordance test. Among pairs of arms whose designed residues
   are near-identical (same similarity cluster, same ligand) but whose experimental
   labels disagree, sequence carries almost no information by construction. If the
   trajectories see binding physics, they should rank these pairs correctly.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, ".")
from ba_retrain_eval import prepare_mode
from ml_utils import N_SPLITS, RANDOM_STATE, make_pipeline
from seq_utils import sequence_similarity_groups, variable_positions

TABLE = "ba_500ns_feat_table_280_orient.csv"
SEEDS = [0, 1, 2, 3, 4]


def onehot_sequences(seqs):
    """Builds a one-hot matrix over the positions that vary across the cohort.

    Args:
        seqs: Equal-length amino-acid sequences.

    Returns:
        Tuple of the (n, k) float matrix and the list of column names.
    """
    var_pos = variable_positions(seqs, min_entropy=0.1)
    cols, mat = [], []
    for p in var_pos:
        for aa in sorted({s[p] for s in seqs}):
            cols.append(f"pos{p + 1}_{aa}")
            mat.append([1.0 if s[p] == aa else 0.0 for s in seqs])
    return np.array(mat, dtype=float).T, cols


def rf():
    """Returns a forest matching the project's configured classifier."""
    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def main():
    ba, Xmd, y, md_cols, fgc = prepare_mode(TABLE, "pooled", label_col="Label_corr")
    seqs = ba["Sequence"].astype(str).str.strip().tolist()
    groups = sequence_similarity_groups(seqs, identity_threshold=0.875)
    Xseq, seq_cols = onehot_sequences(seqs)
    lig = ba["Ligand"].to_numpy()

    print(f"{len(y)} arms, {int(y.sum())} binders, {len(set(groups))} clusters")
    print(f"MD features {Xmd.shape[1]} | sequence one-hot {Xseq.shape[1]}\n")

    rows = []
    store = {k: np.zeros((len(SEEDS), len(y))) for k in ("seq", "md", "stack")}

    for si, seed in enumerate(SEEDS):
        outer = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in outer.split(Xmd, y, groups):
            # Sequence probability for the held-out rows, fitted on outer-train only.
            m = rf().fit(Xseq[tr], y[tr])
            store["seq"][si, te] = m.predict_proba(Xseq[te])[:, 1]

            # Sequence probability for the training rows, from inner folds only, so
            # the stacked model is never handed a probability fitted on its test fold.
            inner_oof = np.zeros(len(tr))
            inner = StratifiedGroupKFold(
                n_splits=N_SPLITS, shuffle=True, random_state=seed
            )
            for itr, ite in inner.split(Xseq[tr], y[tr], groups[tr]):
                mi = rf().fit(Xseq[tr][itr], y[tr][itr])
                inner_oof[ite] = mi.predict_proba(Xseq[tr][ite])[:, 1]

            pipe = make_pipeline(fgc, md_cols, clf=rf()).fit(Xmd[tr], y[tr])
            store["md"][si, te] = pipe.predict_proba(Xmd[te])[:, 1]

            Atr = np.hstack([inner_oof[:, None], Xmd[tr]])
            Ate = np.hstack([store["seq"][si, te][:, None], Xmd[te]])
            sfgc = {**fgc, "seqprob": ["seqprob"]}
            spipe = make_pipeline(sfgc, ["seqprob"] + md_cols, clf=rf()).fit(Atr, y[tr])
            store["stack"][si, te] = spipe.predict_proba(Ate)[:, 1]

        rows.append({k: roc_auc_score(y, store[k][si]) for k in store})
        print(f"  seed {seed}  " + "  ".join(f"{k} {rows[-1][k]:.4f}" for k in store))

    df = pd.DataFrame(rows)
    print("\n=== pooled out-of-fold AUC over 5 seeds ===")
    for k in store:
        print(f"  {k:6s} {df[k].mean():.4f} +/- {df[k].std():.4f}")
    print(f"\n  stack minus seq: {df['stack'].mean() - df['seq'].mean():+.4f} "
          f"({int((df['stack'] > df['seq']).sum())}/5 seeds)")

    # Within-cluster discordant pairs: same designed neighbourhood, opposite label.
    print("\n=== within-cluster discordant pairs (same cluster, same ligand) ===")
    mp, sp = store["md"].mean(axis=0), store["seq"].mean(axis=0)
    pairs = []
    for g in set(groups):
        for L in set(lig):
            m = (groups == g) & (lig == L)
            bi, ni = np.where(m & (y == 1))[0], np.where(m & (y == 0))[0]
            for b in bi:
                for n in ni:
                    pairs.append((b, n))
    if not pairs:
        print("  none")
        return
    md_win = np.mean([mp[b] > mp[n] for b, n in pairs])
    seq_win = np.mean([sp[b] > sp[n] for b, n in pairs])
    clusters = len({groups[b] for b, _ in pairs})
    print(f"  {len(pairs)} pairs across {clusters} clusters")
    print(f"  MD model ranks the binder higher:       {md_win:.3f}")
    print(f"  sequence model ranks the binder higher: {seq_win:.3f}")
    print("  (0.5 = no information)")

    pd.DataFrame(
        {"name": ba["name"], "Label_corr": y, "Ligand": lig, "cluster": groups,
         "p_seq": sp, "p_md": mp, "p_stack": store["stack"].mean(axis=0)}
    ).to_csv("analysis/ML/ba_md_value_280.csv", index=False)
    df.to_csv("analysis/ML/ba_md_value_280_seeds.csv", index=False)


if __name__ == "__main__":
    main()
