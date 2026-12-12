# Role-based feature prototype (test only)

Nothing here replaces the existing pipeline. The name-based analysis in
`water_analysis/LCA_LCA3S_compare/` and its outputs are untouched.

## What it does

`build_role_map.py` describes every ligand heavy atom by two transferable
properties instead of its name:

* **role**: hydroxyl (donates and accepts), anionic (accepts only), ester,
  amide_N, carbon. Derived from the SDF, which carries bond orders and charges.
* **position**: an index into the maximum common substructure of all four bile
  acids, so the LCA 3-hydroxyl and the LCA-3-S 3-sulfate share a position while
  differing in role, and the CDCA 7-hydroxyl gets a position of its own.

The SDF atom order does not match the simulation atom order, so the two are
matched by graph isomorphism on heavy-atom connectivity, not by name or ordinal.

`role_features.py` scores gate and latch engagement per frame as routes
(direct, water-mediated, full bridge), each split by whether the ligand group
involved can donate a hydrogen. No atom name appears anywhere in it.

## Reproduce

    python build_role_map.py --out role_map.json                      # needs rdkit, networkx
    python role_features.py --cache <explorer cache> --map role_map.json --out out_local --nproc 8

`build_role_map.py` needs the `biosensors` env (rdkit). On Alpine the 228-arm
run is `rolefeat.sbatch` in `/scratch/alpine/ivta1597/bridge_atom_228`.

## Validation (228 arms)

| Role feature | Name-based equivalent | Agreement |
| --- | --- | --- |
| `fullany_nuc` | `n_hbond > 0` | r = 1.0000, max diff 0.003 |
| `d_latch_nuc` | `hb_dir_116N or hb_dir_117N` | r = 1.0000, max diff 0.003 |
| `d_sc` | `hb_dir_116side` | matches on the head group |

`d_latch` and `d_sc` without the `_nuc` restriction are higher than the
name-based flags *as they were originally written*, because those flags counted
only the 3-position oxygen and the sulfate oxygens and ignored the tail
carboxylate. Both sides now count the carboxylate (see below).

## Orientation (added 2026-11-25)

A ligand can sit flipped, with its tail carboxylate at the top of the pocket
near the gate and latch. That is a predicted binding orientation, not a bad
pose, so the carboxylate now forms the bridge on the same terms as a
3-hydroxyl or a sulfate.

No distance test is needed to require that the group be "at the top" of the
pocket. A water H-bonded to the ligand and to both the gate and the latch
already forces that geometry, and a direct H-bond to a latch backbone N forces
it even more tightly.

Features carrying this:

| Feature | Meaning |
| --- | --- |
| `fullany`, `d_latch`, `d_sc`, ... | region agnostic: whichever polar end did it |
| `*_nuc` | the same route restricted to the steroid nucleus (head group) |
| `*_tail` | the same route restricted to the tail carboxylate |
| `orient_tail` | fraction of frames where the tail is the end nearer the site |
| `d_site_nuc`, `d_site_tail` | distance from each end to the Pro88 O / Arg116 N midpoint |

The site midpoint is the same one used elsewhere in the project, so
`orient_tail` is directly comparable to `d_lig_mid`.

## Changes made to the main pipeline

`water_analysis/LCA_LCA3S_compare/bridge_atom_analysis.py` was edited too, so
the two implementations stay consistent:

* `atom_class()` now **raises** on an unrecognized non-carbon atom instead of
  silently returning `C_core`. This was a real hazard for CDCA, whose
  7-hydroxyl has no entry in the hardcoded name lists and would have been
  counted as a carbon with no error.
* The water bridge (`n_hbond`) and the direct-contact flags now count the tail
  carboxylate. `n_hbond_nuc` and the `hb_dir_*_nuc` columns preserve the old
  head-group-only values.
* Each frame records `mid_class`, the class of the ligand atom nearest the
  site midpoint, as a compact orientation readout.

**The committed CSVs in `water_analysis/LCA_LCA3S_compare/` predate these
changes** and still hold the head-group-only values. They need regenerating
before they are compared against anything produced by the current code.

## Measured result (228 arms, job 36412255, 2026-11-26)

43 of 228 arms sit flipped (`orient_tail > 0.5`), and the separation is not
borderline: in those arms the tail is a median 4.1 A from the site midpoint and
the head group 14.2 A.

| | arms | flipped | of which binders |
| --- | --- | --- | --- |
| LCA | 111 | 29 | 5 |
| LCA-3-S | 117 | 14 | 1 |

In the flipped arms the old head-group-only features read exactly zero
(`fullany_nuc` 0.000, `d_latch_nuc` 0.000) while the orientation-aware ones see
a real interaction (`fullany_tail` 0.042, `d_latch_tail` 0.341).

AUC, 5-fold CV grouped by sequence cluster at 0.875 identity, 20 seeds, paired
on seed:

| Feature set | LCA-3-S | LCA | Pooled |
| --- | --- | --- | --- |
| Old, head group only | 0.875 | 0.739 | 0.807 |
| Orientation aware | 0.865 | 0.769 | 0.841 |
| Orientation aware + donor route | 0.870 | **0.784** | **0.861** |

LCA and the pooled model improve on 20 of 20 seeds (p = 1.9e-6). LCA-3-S loses
0.005, consistently but negligibly (p = 7e-3), because it has only one flipped
binder, so for that ligand the orientation columns are mostly noise against an
already dominant sulfate-to-Arg116 contact.

**Merging the routes without orientation is actively harmful.** Collapsing head
and tail into one column and stopping there scores 0.672 on LCA, well below the
old 0.739: it conflates two mechanistically different binding modes. The gain
only appears once the model is also told which mode each frame is in.

`orient_tail` itself is redundant with `d_site_nuc` and `d_site_tail`, which
carry the same information continuously (importance 0.005 against 0.227
combined). Dropping it is neutral to very slightly positive, so the recommended
set omits it.

## The 95-sequence LCA cohort

The original PYR1 binder model was trained on 95 `ngs_observed` sequences, a
cohort that predates the bile-acid set entirely. Scoring the generalizable model
on it needed role features for those arms, which turned up two obstacles worth
recording.

**No solvated trajectory survives.** Scratch purges after 90 days and the
`LCA_boltz_models` tree now holds zero `.xtc` files. The PetaLibrary archive at
`/pl/active/shirts_archive/IvanaTang/biosensors` kept `PL_only_40_500ns.xtc`
(protein and ligand, 2947 atoms, no `SOL`) and `medoid_PL.pdb` for all 95 arms,
and nothing with water. `build_explorer_cache.py` therefore has nothing to read,
so `role_features.py` grew an `--arms` mode that takes a topology and trajectory
path per arm directly, plus `--stride` (10 turns the raw 37.5 ps trajectory into
the same 1227 frames over 40-500 ns the explorer caches carry).

This is enough for the model as it stands. The three columns in
`ROLE_BRIDGE_COLS` are two distances to the gate-latch midpoint and one direct
ligand-to-latch H-bond, none of which involves a water. The water-mediated
columns are written as NaN rather than zero, so an absent measurement cannot be
read later as a measured absence, and `ba_task_perf_eval.py` refuses to run if
any cohort arm is missing a role value.

**The atom ordering differs from the bile-acid set.** Both cohorts are LCA, but
this one lists its three oxygens first (`OOOCCC...`) where the BA set does not
(`CCCCCOO...`), so the role map's stored `by_ordinal` table does not apply. This
is the Boltz-batch reordering the whole role-based approach exists to survive:
`resolve_roles` falls back to inferring bonds from one frame and matching the
graph against the reference by VF2 isomorphism, and recovers the chemistry
correctly with no new table and no code change.

    2 anionic oxygens  -> tail       (the carboxylate)
    1 hydroxyl         -> nucleus    (the 3-OH)
    24 carbons

Rerunning two arms of the 228-arm explorer cache through the refactored script
reproduced the committed values exactly (42 columns, max absolute difference
0.0), so the `--arms` mode and the graph fallback did not disturb the cache path.

**No arm in this cohort is flipped.** `orient_tail` is 0 for all 95, against
34.5% of the 145 new LCA arms and 6.7% of the 135 LCA-3-S arms. The blind spot
the orientation features were built to close simply did not exist in the cohort
the first model was trained on, which is why head-group-only features looked
adequate for as long as they did.
