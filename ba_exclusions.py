"""
ba_exclusions.py

Single source of truth for bile-acid arms that are excluded from the model.

An excluded arm keeps its simulation, its trajectory, its feature row and its
provenance in orig_data/. Only the model and the analyses built on it drop it.
That split is deliberate: the exclusions are experimental reclassifications,
not MD failures, so the trajectories stay valid as structural evidence and the
feature rows stay available for auditing what the exclusion changed. Deleting
the rows instead would make the before/after comparison impossible to redo.

The arm list lives in ba_excluded_arms.csv, not in this file, so a change to
the cohort is a one-line data edit rather than a code edit, and so the reason
and the date travel with the arm.

Every script that trains or evaluates on a bile-acid feature table routes its
read through drop_excluded(), which keys on whichever arm column the table
carries ("name" in the feature tables, "seq_id" in the arm metadata, "key" or
"arm" in the role-feature and pose-build tables).
"""
import os

import pandas as pd

# Resolved against this module's directory, not the caller's, so scripts in
# pymol_renders/ and sequence_similarity/ find the same list as the root ones.
EXCLUSIONS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "ba_excluded_arms.csv")

# Arm columns seen across the bile-acid tables, in the order they are tried.
ARM_COLUMNS = ("name", "seq_id", "key", "arm")

_CACHE = {}


def load_exclusions(path: str = EXCLUSIONS_CSV) -> pd.DataFrame:
    """Loads the excluded-arm table.

    Args:
        path: Path to the exclusions CSV.

    Returns:
        The exclusions table, one row per excluded arm.

    Raises:
        FileNotFoundError: If the exclusions CSV is missing. This is fatal
            rather than an empty default, because silently training on a
            cohort that still holds excluded arms is the failure this module
            exists to prevent.
    """
    if path not in _CACHE:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} is missing. It is the source of truth for which "
                "bile-acid arms are excluded from the model; without it a run "
                "would silently include them.")
        _CACHE[path] = pd.read_csv(path)
    return _CACHE[path]


def excluded_seq_ids(path: str = EXCLUSIONS_CSV) -> frozenset:
    """Returns the excluded arms' seq_ids, e.g. "lcam_0973_binder"."""
    return frozenset(load_exclusions(path)["seq_id"])


def excluded_arms(path: str = EXCLUSIONS_CSV) -> frozenset:
    """Returns the excluded arms' bare arm keys, e.g. "lcam_0973"."""
    return frozenset(load_exclusions(path)["arm"])


def excluded_designs(path: str = EXCLUSIONS_CSV) -> frozenset:
    """Returns the excluded arms' design ids, e.g. "BA_PYR1_0973"."""
    return frozenset(load_exclusions(path)["design"])


def arm_column(df: pd.DataFrame) -> str:
    """Finds the column holding the arm identifier.

    Args:
        df: A bile-acid table.

    Returns:
        The first of ARM_COLUMNS present in df.

    Raises:
        KeyError: If the table carries none of them, so the caller cannot be
            told which rows to drop.
    """
    for col in ARM_COLUMNS:
        if col in df.columns:
            return col
    raise KeyError(
        f"No arm column in {list(df.columns)[:8]}...; expected one of "
        f"{ARM_COLUMNS}. Exclusions cannot be applied to this table.")


def drop_excluded(df: pd.DataFrame, source: str = "", col: str = None,
                  verbose: bool = True,
                  path: str = EXCLUSIONS_CSV) -> pd.DataFrame:
    """Drops the excluded arms from a bile-acid table.

    Matches on seq_id and on the bare arm key, so it works whether the table
    is keyed "lcam_0973_binder" or "lcam_0973". The index is left alone;
    callers that need positional alignment with a matrix should
    .reset_index(drop=True) themselves, as they already do after read_csv.

    Args:
        df: The table to filter.
        source: Path or name of the table, for the log line only.
        col: Arm column to match on. Detected from the table when omitted.
        verbose: Whether to print which arms were dropped.
        path: Path to the exclusions CSV.

    Returns:
        A copy of df without the excluded arms.
    """
    col = col or arm_column(df)
    drop = excluded_seq_ids(path) | excluded_arms(path)
    mask = df[col].isin(drop)
    if verbose:
        tag = f" from {source}" if source else ""
        if mask.any():
            print(f"[exclusions] dropped {int(mask.sum())} arm(s){tag}: "
                  f"{', '.join(sorted(df.loc[mask, col].astype(str)))}")
        else:
            print(f"[exclusions] no excluded arms present{tag} "
                  f"({len(df)} rows kept)")
    return df.loc[~mask].copy()


def read_ba_table(path: str, verbose: bool = True, **kwargs) -> pd.DataFrame:
    """Reads a bile-acid feature table with the excluded arms already dropped.

    Args:
        path: Path to the feature table CSV.
        verbose: Whether to print which arms were dropped.
        **kwargs: Passed through to pandas.read_csv.

    Returns:
        The table without the excluded arms.
    """
    return drop_excluded(pd.read_csv(path, **kwargs), source=path,
                         verbose=verbose)


def assert_not_excluded(arms, context: str = "",
                        path: str = EXCLUSIONS_CSV) -> None:
    """Fails if any hand-picked arm is on the exclusion list.

    For figures and reports that name an exemplar arm in code. Those cannot be
    filtered silently: dropping a panel's arm would leave the panel empty, and
    keeping it would illustrate a claim with an arm the model no longer uses.
    Failing here forces a deliberate choice of replacement.

    Args:
        arms: Arm keys or seq_ids referenced explicitly by the caller.
        context: What names them, for the error message.
        path: Path to the exclusions CSV.

    Raises:
        SystemExit: If any named arm is excluded.
    """
    drop = excluded_seq_ids(path) | excluded_arms(path)
    hit = sorted(a for a in arms if a in drop)
    if hit:
        where = f" in {context}" if context else ""
        raise SystemExit(
            f"\nExcluded arm(s) named explicitly{where}: {', '.join(hit)}.\n"
            f"They are on the exclusion list in {os.path.basename(path)} and "
            "cannot stand for a cohort they are no longer part of. Pick a "
            "replacement arm and update the caller.")
