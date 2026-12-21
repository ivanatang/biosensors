#!/usr/bin/env python3
"""Turns gmx sasa output into buried-surface features, one row per arm.

Buried solvent-accessible surface area is the area a partner hides when the
complex forms: A_alone - A_in_complex. It is computed here on the SAME frames
of the SAME trajectory with the other partner deleted, so it is a rigid-body
reference and the difference is burial rather than any conformational change.

Why this is worth adding to a model built from distances and contact counts:
a contact count says two atoms are near each other, while buried area says how
much water each one displaced. The hydrophobic effect scales with apolar area
removed from solvent (roughly 25 cal/mol per square Angstrom of apolar burial),
whereas burying a polar group costs desolvation unless it is compensated by a
hydrogen bond or salt bridge. So the apolar and polar components carry opposite
thermodynamic signs and are kept separate here rather than summed.

Fractions are reported alongside absolute areas because a fraction is
dimensionless and therefore comparable across ligands of very different size,
which absolute Angstroms are not. That matters for transferring the feature to
CDCA, praziquantel or tetraiodothyroacetic acid.

Usage:
    python sasa_burial/build_sasa_features.py --in_dir <dir> --out table.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

A2_PER_NM2 = 100.0


def read_xvg(path: str) -> np.ndarray:
    """Reads a GROMACS .xvg into an array, dropping comment and legend lines.

    Args:
        path: Path to the .xvg file.

    Returns:
        A 2-D array whose first column is time in ps.

    Raises:
        ValueError: If the file holds no data rows.
    """
    rows = [l for l in open(path) if l and l[0] not in "#@"]
    if not rows:
        raise ValueError(f"{path} has no data rows")
    return np.array([[float(x) for x in r.split()] for r in rows])


def arm_features(prefix: str) -> dict:
    """Derives one arm's burial features from its three gmx sasa outputs.

    Args:
        prefix: Path prefix shared by the _cplx, _lig and _prot .xvg files.

    Returns:
        A dict of feature name to value, all areas in square Angstroms.

    Raises:
        ValueError: If the three runs do not cover the same frames, which
            would silently misalign the alone and complex references.
    """
    cplx = read_xvg(f"{prefix}_cplx.xvg")
    lig = read_xvg(f"{prefix}_lig.xvg")
    prot = read_xvg(f"{prefix}_prot.xvg")
    n = min(len(cplx), len(lig), len(prot))
    if not (np.allclose(cplx[:n, 0], lig[:n, 0])
            and np.allclose(cplx[:n, 0], prot[:n, 0])):
        raise ValueError(f"{prefix}: the three runs cover different frames")

    a_cplx_tot = cplx[:n, 1] * A2_PER_NM2        # whole complex
    a_cplx_lig = cplx[:n, 2] * A2_PER_NM2        # ligand, still exposed
    a_cplx_pol = cplx[:n, 3] * A2_PER_NM2        # its polar part
    a_cplx_prot = cplx[:n, 4] * A2_PER_NM2
    a_cplx_pkt = cplx[:n, 5] * A2_PER_NM2
    a_free_lig = lig[:n, 1] * A2_PER_NM2         # ligand alone
    a_free_pol = lig[:n, 2] * A2_PER_NM2
    a_free_prot = prot[:n, 1] * A2_PER_NM2
    a_free_pkt = prot[:n, 2] * A2_PER_NM2

    # Apolar is taken as total minus polar so that every hydrogen is counted
    # with the heavy atom it belongs to; H carries roughly three quarters of
    # an all-atom ligand's surface, so dropping it would distort the split.
    bsa_lig = a_free_lig - a_cplx_lig
    bsa_pol = a_free_pol - a_cplx_pol
    bsa_apol = bsa_lig - bsa_pol
    with np.errstate(invalid="ignore", divide="ignore"):
        f_bur = np.where(a_free_lig > 0, bsa_lig / a_free_lig, np.nan)
        f_apol = np.where(bsa_lig > 0, bsa_apol / bsa_lig, np.nan)
    # The interface is counted once, not twice: each partner buries its own
    # side of it, so the sum of the two losses is halved.
    bsa_iface = (a_free_prot + a_free_lig - a_cplx_tot) / 2.0
    bsa_pkt = a_free_pkt - a_cplx_pkt

    return dict(
        sasa_bur_lig_mean=np.nanmean(bsa_lig), sasa_bur_lig_std=np.nanstd(bsa_lig),
        sasa_bur_lig_min=np.nanmin(bsa_lig),
        sasa_bur_apolar_mean=np.nanmean(bsa_apol),
        sasa_bur_apolar_std=np.nanstd(bsa_apol),
        sasa_bur_polar_mean=np.nanmean(bsa_pol),
        sasa_frac_bur_mean=np.nanmean(f_bur), sasa_frac_bur_std=np.nanstd(f_bur),
        sasa_frac_bur_min=np.nanmin(f_bur),
        # How much of the run keeps the ligand essentially engulfed. A mean
        # hides a ligand that leaves and returns; this does not.
        sasa_occ_bur_gt90=float(np.nanmean(f_bur > 0.90)),
        sasa_occ_bur_gt75=float(np.nanmean(f_bur > 0.75)),
        sasa_apolar_frac_mean=np.nanmean(f_apol),
        sasa_bur_iface_mean=np.nanmean(bsa_iface),
        sasa_bur_pocket_mean=np.nanmean(bsa_pkt),
        sasa_n_frames=int(n))


def main() -> None:
    """Builds the per-arm burial table from a directory of gmx sasa outputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in_dir", required=True,
                   help="Directory holding <arm>_cplx.xvg and friends.")
    p.add_argument("--out", default="ba_sasa_burial.csv")
    a = p.parse_args()

    # The arm name is taken from the file stem, so the SLURM job must write
    # its outputs under the full arm name (lcam_1047_binder), not a short one,
    # or the merge against the feature table silently finds nothing.
    rows = []
    for f in sorted(glob.glob(os.path.join(a.in_dir, "*_cplx.xvg"))):
        arm = os.path.basename(f)[: -len("_cplx.xvg")]
        try:
            rows.append(dict(arm=arm, **arm_features(f[: -len("_cplx.xvg")])))
        except (OSError, ValueError) as exc:
            print(f"  SKIP {arm}: {exc}")
    if not rows:
        raise SystemExit(f"no complete arms found under {a.in_dir}")
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.round(2).to_string(index=False))
    print(f"\nwrote {a.out} ({len(df)} arms)")


if __name__ == "__main__":
    main()
