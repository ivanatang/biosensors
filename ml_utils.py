"""
ml_utils.py

Shared CV/model-selection pieces for comparing the binder/nonbinder RF
classifier across feature tables built at different MD trajectory durations
(feat_table_100ns.xlsx / feat_table_250ns.xlsx / feat_table_500ns.xlsx).

This is a verbatim copy (not a refactor) of the GroupAwareSelector,
_feature_score, grouped_permutation_test, CORR_PRUNE_GROUPS, and K_PER_GROUP
definitions from ML_classification.ipynb's cell 2, plus the feature-group
column layout from cell 1 and the CV/pipeline setup from cell 5. Kept as a
copy rather than importing ML_classification.ipynb so the primary,
already-working notebook is never modified or re-pointed at this module.

Used by ML_duration_comparison.ipynb.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from seq_utils import sequence_similarity_groups

# ── Feature-group layout (mirrors ML_classification.ipynb cell 1) ────────────
POCKET_RESIDUES = [58, 59, 62, 83, 87, 88, 89, 92, 110, 115, 116, 117, 120, 122, 159, 160, 163, 164]
RMSD_REGIONS = ["Gate", "Latch"]

CORR_PRUNE_GROUPS = {"dw_pocket", "water_bridge"}

# Orientation-aware, role-based water-bridge columns, added by
# build_ba_feat_table.py --role_bridge_csv. Named by chemistry role and pocket
# region rather than by atom name, so they carry over to a bile acid the model
# was not trained on. They are NOT part of the 106-column schema the trained
# LCA model expects, so they are opt-in: passing include_role_bridge=True is
# only valid when the model is being retrained.
#
# Three of the original six, chosen by the 20-seed ablation and subset sweep on
# the 280-arm cohort (analysis/ML/rb_ablation_280, analysis/ML/rb_subsets_280):
# rb_d_site_tail carried the effect on its own, rb_d_latch was the best single
# column for LCA ranking, and rb_d_site_nuc was the only other with positive
# marginal value. The three dropped (rb_fullany, rb_fullany_donor, rb_d_sc) were
# negative or zero on every metric that moved, and keeping them cost LCA-3-S a
# reproducible -0.005 AUC that the trimmed set does not (-0.0008, p = 0.52).
# rb_fullany_donor is additionally a zero-variance column for LCA-3-S: its
# 3-sulfate is acceptor-only, so the donor-mediated route cannot exist.
# The three geometry columns plus the spanning-bridge persistence, chosen by a
# 20-seed paired sweep over the six candidates (analysis/ML/rb_subsets_persist).
# Persistence carries no standalone signal there (-0.0012 pooled auc_oof, 5/20
# seeds), so the run lengths only earn a place on top of the distances, and only
# the spanning route does: this subset gives the largest vs-base gain of any
# tested (+0.0051, 16/20, p=0.0012) and is the only one whose LCA-3-S penalty is
# not significant (-0.0014, p=0.31, against -0.0037 at p=0.014 for the distances
# alone). The gate-side and latch-side run lengths stay in the table as
# censoring diagnostics. Caveat for anyone re-tuning: the differences between
# subsets are all inside noise (this one vs the distances alone is p=0.65), so
# the resolved claim is only that any distance-containing subset beats base
# pooled while persistence alone does not.
ROLE_BRIDGE_COLS = ["rb_d_site_tail", "rb_d_latch", "rb_d_site_nuc",
                    "rb_persist_both"]

# Every column the role-feature CSV can supply, which is what
# build_ba_feat_table.py --role_bridge_csv keeps in the table. The model uses
# ROLE_BRIDGE_COLS; the rest stay available for re-ablation without rebuilding.
ROLE_BRIDGE_COLS_ALL = ["rb_fullany", "rb_fullany_donor", "rb_d_latch",
                        "rb_d_sc", "rb_d_site_nuc", "rb_d_site_tail",
                        "rb_persist_gate", "rb_persist_latch",
                        "rb_persist_both", "rb_n_runs_gate",
                        "rb_n_runs_latch", "rb_n_runs_both"]
K_PER_GROUP = {"dw_pocket": 12, "core_tail_delta": 16,
               # pharm_end_delta replaces core_tail_delta one for one, 36
               # columns from the same 18 residues and the same two channels,
               # so it inherits the same budget. Giving it a different cap
               # would confound the feature change with a capacity change.
               "pharm_end_delta": 16}

# The three ligand-agnostic replacements, produced by
# ba_generalizable_contacts.py. Each keeps the question its predecessor asked
# and drops the bile-acid assumption that made it uncomputable for a ligand
# outside the series. Column counts are deliberately identical so a comparison
# between the two models is a comparison of features, not of model size.
#
#   core_tail_delta -> pharm_end_delta  the two ends come from the graph
#       diameter rather than from one fused ring system plus one acyclic side
#       chain, so a ligand with two ring systems and no side chain still splits.
#   role_bridge     -> pocket_frame     the ligand is placed in the protein's
#       frame, along an axis from the site centre into the pocket, rather than
#       indexed into a cross-ligand MCS that collapses from 26 atoms to 7 when a
#       non-steroid joins.
#   salt_bridge     -> polar_anchor     every ligand-polar to pocket-polar pair
#       is scored rather than requiring exactly one deprotonated carboxylate,
#       which makes find_carboxylate raise on any neutral ligand.
POCKET_FRAME_COLS = ["pf_depth_A", "pf_depth_B", "pf_depth_centroid",
                     "pf_span_axis"]

# Same two families with the ligand's ends ordered by pocket depth instead of
# by anionic content. Ordering by chemistry is ligand-agnostic but not
# ligand-consistent: end A is the C24 carboxylate for LCA and the 3-sulfate for
# LCA-3-S, so one column means opposite things for the two ligands, and for PZQ,
# whose ends are identical on every chemical criterion (anion 0 against 0, hba 1
# against 1, hbd 0 against 0), the ordering is a canonical-rank tie-break
# corresponding to nothing physical. The pocket is the same for every ligand, so
# ordering by depth means the same thing for CDCA, PZQ and TETRAC as here.
POCKET_FRAME_COLS_ANCHORED = ["opf_depth_shallow", "opf_depth_deep",
                              "pf_depth_centroid", "pf_span_axis"]
POLAR_ANCHOR_COLS = ["pa_max_occupancy_pct", "pa_n_anchors_gt50pct",
                     "pa_mean_top3_occupancy_pct"]

# Which family each replacement stands in for, so a caller can swap them as a
# set and nothing silently keeps one of each pair.
GENERALIZABLE_SWAP = {"core_tail_delta": "pharm_end_delta",
                      "role_bridge": "pocket_frame",
                      "salt_bridge": "polar_anchor"}

N_SPLITS = 7
RANDOM_STATE = 42

SCORING = {
    "accuracy":          "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc":           "roc_auc",
    "f1":                make_scorer(f1_score,        zero_division=0),
    "precision":         make_scorer(precision_score, zero_division=0),
    "recall":            make_scorer(recall_score,    zero_division=0),
}


def build_feature_group_cols(include_role_bridge: bool = False,
                            include_water_bridge: bool = False,
                            generalizable: bool = False,

                            end_anchor: str = "chemistry"):
    """Builds the feature-group column layout.

    Mirrors ML_classification.ipynb's FEATURE_GROUP_COLS. Valid for any
    duration, since build_feat_table.py reproduces this exact column
    naming for every window.

    Args:
        include_role_bridge: Adds the orientation-aware role_bridge family as a
            ninth group. Off by default because those columns are absent from
            every table built for the trained model, so requesting them there
            raises a KeyError. Its own group, rather than folded into
            water_bridge, so GroupAwareSelector cannot drop it in favour of the
            correlated legacy triple-bridge columns.
        generalizable: Swaps the three bile-acid-specific families for their
            ligand-agnostic replacements, as a set: core_tail_delta for
            pharm_end_delta, role_bridge for pocket_frame, salt_bridge for
            polar_anchor. The column count is unchanged, 36, 4 and 3, so a model
            built this way is the same size as the one it is compared against.
            Requires a table built by ba_generalizable_contacts.py.
        end_anchor: How a ligand's two ends are ordered, with generalizable.
            "chemistry" orders them by anionic content, "protein" by depth in
            the pocket. Only "protein" means the same thing across ligands, and
            it is what the paired comparison supports: it lifts pooled ROC AUC
            from 0.899 to 0.912 and recovers the precision that chemistry
            ordering loses (0.747 to 0.825), both on 19 or 20 of 20 seeds.
            Requires a table from ba_end_anchor_test.py's build_oriented.
        include_water_bridge: Restores the retired legacy water_bridge family.
            Off by default: four of its five columns are reconstructible from
            the other families at R-squared 0.92 or better on held-out sequence
            clusters, core_tail_delta alone accounting for all of it, because
            delta_W_88 and delta_W_116 measure water-mediated occupancy at the
            gate and the latch, the same quantity by another route. Its fifth
            column, bridge persistence, now has a chemistry-derived counterpart
            in role_bridge's rb_persist_both, measuring how long a single water
            spans the gate and the latch at once. The family also resolves
            head-group atoms by
            identity, which is what blocks a third ligand. Pass True only to
            reproduce a model trained before the removal.

    Returns:
        dict: Maps group name to its list of column names.
    """
    dw_cols = []
    for r in POCKET_RESIDUES:
        dw_cols += [f"D_{r}", f"W_{r}"]

    gl_cols = []
    for r in RMSD_REGIONS:
        gl_cols += [f"{r} RMSD mean (A)", f"{r} RMSD SD (A)", f"{r} drift100 (A)", f"{r} slope (A/ns)"]

    ct_cols = []
    for r in POCKET_RESIDUES:
        for letter in ("D", "W"):
            ct_cols.append(f"delta_{letter}_{r}")

    groups = {
        "dw_pocket":        dw_cols,
        "contact_type":     ["mean_n_neg_charged", "std_n_neg_charged", "occ_n_neg_charged_gt0"],
        "rmsf":             ["Y23 RMSF (A)", "R79 RMSF (A)", "I110 RMSF (A)", "G163 RMSF (A)",
                              "Gate (r84-90) mean (A)", "Gate (r84-90) SD (A)"],
        "gate_latch_rmsd":  gl_cols,
        "salt_bridge":      ["max_saltbridge_occupancy_pct", "n_saltbridges_gt50pct", "mean_top3_occupancy_pct"],
        "core_tail_delta":  ct_cols,
        "hydration_pocket": ["hydration_count_pocket_4A_mean", "hydration_count_pocket_4A_std",
                              "hydration_count_pocket_4A_min", "hydration_count_pocket_4A_max",
                              "hydration_count_pocket_4A_early20_mean", "hydration_count_pocket_4A_late20_mean",
                              "hydration_count_pocket_4A_drift20", "hydration_count_pocket_4A_slope",
                              "hydration_count_pocket_4A_slope_per_ns"],
    }
    if include_water_bridge:
        groups["water_bridge"] = ["gate_bridge_occupancy", "triple_bridge_occupancy",
                                  "mean_n_triple_bridge_waters",
                                  "co_occurrence_occupancy", "mean_run_duration_ns"]
    if include_role_bridge:
        groups["role_bridge"] = list(ROLE_BRIDGE_COLS)
    if generalizable:
        # Swapped as a set. Keeping one of a pair would leave the model with
        # both a bile-acid-specific family and its replacement, which is neither
        # the old model nor the new one.
        pre = "o" if end_anchor == "protein" else ""
        ped = [f"{pre}ped_{letter}_{r}" for r in POCKET_RESIDUES
               for letter in ("D", "W")]
        for old_name in GENERALIZABLE_SWAP:
            groups.pop(old_name, None)
        groups["pharm_end_delta"] = ped
        groups["pocket_frame"] = list(POCKET_FRAME_COLS_ANCHORED
                                      if end_anchor == "protein"
                                      else POCKET_FRAME_COLS)
        groups["polar_anchor"] = list(POLAR_ANCHOR_COLS)
    elif end_anchor != "chemistry":
        raise ValueError("end_anchor only applies with generalizable=True")
    return groups


def load_feat_table(path, sheet_name):
    """Loads a self-contained feat_table_{N}ns.xlsx built by build_feat_table.py.

    Args:
        path (str): Path to the .xlsx file.
        sheet_name (str): Sheet to load.

    Returns:
        tuple: (df, feature_cols, feature_group_cols) — the loaded
        DataFrame, the flat list of feature column names, and the
        group -> columns mapping from build_feature_group_cols.
    """
    df = pd.read_excel(path, sheet_name=sheet_name)
    # These tables predate the water_bridge removal and the notebooks that read
    # them compare durations against published numbers, so the family stays.
    feature_group_cols = build_feature_group_cols(include_water_bridge=True)
    feature_cols = [c for cols in feature_group_cols.values() for c in cols]
    return df, feature_cols, feature_group_cols


# ── GroupAwareSelector: fold-safe transformer (verbatim from cell 2) ─────────
def _feature_score(x_col, y):
    """Scores one feature's separation of the target.

    Args:
        x_col: Feature values, one per sample.
        y: Class labels, one per sample.

    Returns:
        float: |AUC - 0.5| for binary y; for >2 classes, the best
        one-vs-rest |AUC - 0.5| across classes.
    """
    classes = np.unique(y)
    if len(classes) <= 2:
        y_bin = (y == classes[-1]).astype(int)
        if y_bin.sum() in (0, len(y_bin)):
            return 0.0
        return abs(roc_auc_score(y_bin, x_col) - 0.5)
    best = 0.0
    for c in classes:
        y_bin = (y == c).astype(int)
        if y_bin.sum() in (0, len(y_bin)):
            continue
        best = max(best, abs(roc_auc_score(y_bin, x_col) - 0.5))
    return best


def _feature_score_regression(x_col, y):
    """Scores one feature's association with a continuous target.

    The classification scorer is |AUC - 0.5|, which needs classes. Handed a
    continuous y it would treat every distinct value as its own class and run
    a one-vs-rest AUC with a single positive each, which is meaningless. Rank
    correlation is the regression analogue: monotonic, scale-free, and like
    AUC it is 0 for no association.

    Args:
        x_col: Feature values, one per sample.
        y: Continuous target, one per sample.

    Returns:
        float: |Spearman rho|, or 0.0 when it is undefined (a constant column).
    """
    if np.std(x_col) == 0 or np.std(y) == 0:
        return 0.0
    rho = spearmanr(x_col, y).statistic
    return 0.0 if np.isnan(rho) else abs(float(rho))


class GroupAwareSelector(BaseEstimator, TransformerMixin):
    """Feature selector that prunes and budgets columns within named groups.

    Within each group, correlated features are first cluster-pruned to one
    representative (by |Spearman r|), then capped to the top-k by
    `_feature_score`. Fold-safe: `fit` only sees training-fold data.

    Args:
        groups (dict): Maps group name to a list of column indices into X.
        corr_prune_groups (frozenset): Group names to cluster-prune by
            |Spearman r| before budgeting (default: none).
        k_per_group (dict | None): Maps group name to a cap (int) on
            columns kept after pruning, or None for no cap.
        corr_threshold (float): |corr| above this collapses two columns
            into the same cluster, keeping one representative (default: 0.8).
    """
    def __init__(self, groups, corr_prune_groups=frozenset(), k_per_group=None,
                 corr_threshold=0.8, score_func=None):
        self.groups = groups
        self.corr_prune_groups = corr_prune_groups
        self.k_per_group = k_per_group or {}
        self.corr_threshold = corr_threshold
        # None keeps the classification scorer, so every caller that predates
        # the regression work selects exactly the features it selected before.
        self.score_func = score_func

    def fit(self, X, y):
        """Prunes and budgets each group's columns, storing the selection.

        Args:
            X: Feature matrix, shape (n_samples, n_features).
            y: Target labels, shape (n_samples,).

        Returns:
            GroupAwareSelector: self, with `selected_indices_` and
            `group_report_` set.
        """
        X = np.asarray(X)
        y = np.asarray(y)
        scorer = self.score_func if self.score_func is not None else _feature_score
        selected = []
        self.group_report_ = {}

        for gname, idx in self.groups.items():
            idx = np.array(idx)
            variances = X[:, idx].var(axis=0)
            valid = idx[variances > 1e-12]
            if len(valid) == 0:
                self.group_report_[gname] = {"input": len(idx), "after_corr": 0, "kept": 0}
                continue

            if gname in self.corr_prune_groups and len(valid) > 1:
                Xg = X[:, valid]
                corr, _ = spearmanr(Xg)
                corr = np.atleast_2d(corr)
                if corr.shape[0] == 1:   # spearmanr collapses to scalar for exactly 2 cols
                    corr = np.array([[1.0, corr.item()], [corr.item(), 1.0]])
                dist = 1.0 - np.abs(np.nan_to_num(corr, nan=0.0))
                np.fill_diagonal(dist, 0.0)
                dist = (dist + dist.T) / 2   # enforce symmetry against fp noise
                Z = linkage(squareform(dist, checks=False), method="average")
                cluster_ids = fcluster(Z, t=(1 - self.corr_threshold), criterion="distance")
                reps = []
                for cid in np.unique(cluster_ids):
                    members = valid[cluster_ids == cid]
                    scores = [scorer(X[:, m], y) for m in members]
                    reps.append(members[int(np.argmax(scores))])
                pruned = np.array(reps)
            else:
                pruned = valid

            k = self.k_per_group.get(gname)
            if k is not None and len(pruned) > k:
                scores = np.array([scorer(X[:, m], y) for m in pruned])
                top_k = pruned[np.argsort(scores)[-k:]]
            else:
                top_k = pruned

            self.group_report_[gname] = {
                "input": len(idx), "after_corr": len(pruned), "kept": len(top_k)
            }
            selected.extend(top_k.tolist())

        self.selected_indices_ = np.array(sorted(selected))
        return self

    def transform(self, X):
        """Selects the columns chosen by `fit`.

        Args:
            X: Feature matrix, shape (n_samples, n_features).

        Returns:
            numpy.ndarray: X restricted to `selected_indices_`.
        """
        return np.asarray(X)[:, self.selected_indices_]


def grouped_permutation_test(estimator, X, y, groups, cv, scoring="balanced_accuracy",
                              n_permutations=100, random_state=None):
    """Runs a group-safe permutation test for a CV score.

    Shuffles y completely freely each permutation, not just within-group
    (which would be close to a no-op given how many singleton sequence-
    similarity groups exist), while still using `groups` for fold-safe CV
    splitting on every permuted run.

    Args:
        estimator: Unfitted sklearn-compatible estimator/pipeline.
        X: Feature matrix.
        y: Target labels.
        groups: Group labels for fold-safe splitting (see `cv`).
        cv: A CV splitter compatible with `groups` (e.g. StratifiedGroupKFold).
        scoring (str): sklearn scoring name (default: "balanced_accuracy").
        n_permutations (int): Number of label permutations (default: 100).
        random_state: Seed for the permutation RNG.

    Returns:
        tuple: (observed, perm_scores, pval) — the true mean CV score, the
        array of permuted mean CV scores, and the permutation p-value.
    """
    rng = np.random.default_rng(random_state)

    observed = cross_validate(estimator, X, y, cv=cv, groups=groups,
                               scoring=scoring)["test_score"].mean()

    perm_scores = np.empty(n_permutations)
    for i in range(n_permutations):
        y_perm = rng.permutation(y)
        perm_scores[i] = cross_validate(estimator, X, y_perm, cv=cv, groups=groups,
                                         scoring=scoring)["test_score"].mean()

    pval = (1 + np.sum(perm_scores >= observed)) / (1 + n_permutations)
    return observed, perm_scores, pval


def make_pipeline(feature_group_cols, feature_cols, clf=None,
                  k_per_group=None, corr_prune_groups=None, score_func=None):
    """Builds the scale -> GroupAwareSelector -> classifier pipeline.

    Args:
        feature_group_cols (dict): Maps group name to its column names
            (see build_feature_group_cols).
        feature_cols (list[str]): Flat, ordered list of all feature
            columns; used to translate `feature_group_cols` into indices.
        clf: Unfitted classifier for the final step. None builds the
            standard 500-tree balanced random forest, so the five callers
            that predate classifier swapping behave exactly as before.
        k_per_group (dict | None): Overrides K_PER_GROUP. None uses it
            unchanged. Only a group named here is capped at all, so widening
            a family without adding an entry keeps every one of its columns.
        corr_prune_groups: Overrides CORR_PRUNE_GROUPS. None uses it
            unchanged. Same caveat: a family absent from this set is never
            pruned, however correlated its columns are with each other.
        score_func: Per-feature scorer for the selector's top-k cap. None
            keeps the |AUC - 0.5| classification scorer. Pass
            _feature_score_regression for a continuous target.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted pipeline.
    """
    col_index = {c: i for i, c in enumerate(feature_cols)}
    feature_groups = {g: [col_index[c] for c in cols] for g, cols in feature_group_cols.items()}
    if clf is None:
        clf = RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                      class_weight="balanced", random_state=RANDOM_STATE)
    return Pipeline([
        ("scale",  MinMaxScaler()),
        ("select", GroupAwareSelector(
            groups=feature_groups,
            corr_prune_groups=(CORR_PRUNE_GROUPS if corr_prune_groups is None
                               else corr_prune_groups),
            k_per_group=(K_PER_GROUP if k_per_group is None else k_per_group),
            score_func=score_func)),
        # The step name stays "rf" whatever the classifier is, because
        # qfix_shap_summary.py, qfix_ml_performance_plots.py,
        # ba_feature_importance_compare.py and ML_classification.ipynb all
        # reach into the fitted pipeline via named_steps["rf"].
        ("rf",     clf),
    ])


def run_cv(df, feature_cols, feature_group_cols, n_splits=N_SPLITS, random_state=RANDOM_STATE):
    """Runs the same StratifiedGroupKFold CV as ML_classification.ipynb cell 5.

    Args:
        df: DataFrame with `feature_cols`, a "Label" column, and a
            "Sequence" column.
        feature_cols (list[str]): Feature columns to use.
        feature_group_cols (dict): Group -> columns mapping (see
            build_feature_group_cols), used to build the pipeline's
            GroupAwareSelector.
        n_splits (int): Number of CV folds (default: N_SPLITS).
        random_state (int): CV shuffle seed (default: RANDOM_STATE).

    Returns:
        tuple: (metrics_df, cv_results, seq_groups) — a summary DataFrame
        (mean/SD per metric), the raw cross_validate output filtered to
        test scores, and the sequence-similarity group labels used for CV.
    """
    X = df[feature_cols].values
    y = df["Label"].values
    sequences = df["Sequence"].astype(str).str.strip().tolist()
    seq_groups = sequence_similarity_groups(sequences, identity_threshold=0.95)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pipe = make_pipeline(feature_group_cols, feature_cols)

    cv_results = cross_validate(pipe, X, y, cv=cv, groups=seq_groups,
                                 scoring=SCORING, return_train_score=False)
    metrics = {k.replace("test_", ""): v for k, v in cv_results.items() if k.startswith("test_")}

    metrics_df = pd.DataFrame({
        k: {"Mean": round(v.mean(), 3), "SD": round(v.std(), 3)}
        for k, v in metrics.items()
    }).T

    return metrics_df, metrics, seq_groups
