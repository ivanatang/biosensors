# LCA vs LCA-3-S comparison (bile-acid arms)

Each folder named `LCA_LCA3S_compare` holds one part of the same analysis.

| Folder | Contents |
| --- | --- |
| `water_analysis/LCA_LCA3S_compare/` | Analysis scripts, result CSVs, summary figure |
| `interactive/LCA_LCA3S_compare/` | `feature_explorer.ipynb`, its library, and the cache builder |
| `interactive/cache/LCA_LCA3S_compare/` | Trajectory caches, per-arm tables, labels (gitignored) |
| `pymol_renders/LCA_LCA3S_compare/` | Movie scripts: prep, render, compose (run in that order) |
| `pymol_renders/output/LCA_LCA3S_compare/` | Movies |
| `pymol_renders/scratch_traj/LCA_LCA3S_compare/` | Movie intermediates (gitignored, about 2 GB, safe to delete) |

The cache builder and `bridge_atom_analysis.py` need mdtraj and run on Alpine
(`/scratch/alpine/ivta1597/bridge_atom_228`, flat copies). The rest run locally.
Rerun the statistics from the repo root:

    python water_analysis/LCA_LCA3S_compare/bridge_atom_stats.py \
        --data interactive/cache/LCA_LCA3S_compare/ba_tables \
        --labels interactive/cache/LCA_LCA3S_compare/ba_arm_labels_228.csv \
        --out water_analysis/LCA_LCA3S_compare

## Ligand orientation (regenerated 2026-11-26)

A flipped pose, tail carboxylate at the top of the pocket near the gate and
latch, is a predicted binding orientation, not a QC failure. **43 of the 228
arms sit flipped**, 6 of them labelled binders. The earlier version of these
features counted only the 3-position oxygen and the sulfate oxygens, so every
one of those arms recorded a water bridge and a direct latch contact of exactly
zero.

All outputs here were regenerated from the trajectories (Alpine job 36436047,
228 arms, out3) with the carboxylate included. What moved:

| Column | Arms changed |
| --- | --- |
| `polar_occ`, `hbond_occ` | 43 |
| `direct116N` | 39 |
| `legacy_occ`, `common_occ`, `site_occ` | 0 (definitions untouched) |

`hbond_nuc_occ` and `direct116N_nuc` keep the old head-group-only values
alongside, and `tail_up` is how often the tail is the end nearest the site.

**Including the carboxylate does not simply improve the feature.** For LCA it
*weakens* the univariate binder/nonbinder separation, from Cliff's delta 0.42
(head group only, CI 0.03 to 0.63) to 0.35 (inclusive, CI -0.10 to 0.61, now
spanning zero). For LCA-3-S the direct contact improves slightly, 0.69 to 0.73.
Orientation on its own (`tail_up`) separates nothing, CI spanning zero for both
ligands.

The gain is multivariate, not univariate: a model given the inclusive route
*plus* the region distances can condition on which way the ligand sits, whereas
one column pooling the two orientations conflates two different binding modes.
Keep both the inclusive and the head-group-only columns rather than replacing
one with the other. See `role_features_test/README.md` for the measured model
comparison.

`interactive/cache/LCA_LCA3S_compare/ba_tables_headgroup_only_STALE/` is the
superseded pre-regeneration set, kept only so the change can be audited. Do not
aggregate it with the current tables.
