# biosensors
Simulations for PYR1 + LCA system

## Dataset exclusions

`ba_excluded_arms.csv` is the single source of truth for bile-acid arms that are
excluded from the model. Each row carries the arm, the reason, the date and who
called it.

An excluded arm keeps everything except its vote in the model: its simulation,
its trajectory, its feature row, and its provenance in `orig_data/` all stay.
Only the training and evaluation step drops it. That split is deliberate, since
these are experimental reclassifications rather than MD failures, so the
trajectories remain valid structural evidence and the feature rows stay
available for auditing what the exclusion changed.

To exclude an arm, add a row to `ba_excluded_arms.csv`. No code change is
needed: every script that trains or evaluates on a bile-acid feature table
reads it through `ba_exclusions.read_ba_table`, which drops the listed arms and
prints which ones it dropped. `ba_retrain_eval.prepare_mode` is the shared
entry point, so the sixteen scripts that import it are covered by that one
call. Scripts that name an exemplar arm in code (the PyMOL mechanism figure and
its frame renderer) call `ba_exclusions.assert_not_excluded` instead and fail
rather than render an excluded arm, because a hand-picked panel cannot be
filtered silently.

Results and figures built before an arm was added to the list still include it.
Regenerate them after any change to the list.
