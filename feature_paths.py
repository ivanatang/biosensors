#!/usr/bin/env python3
"""Shared --base/--config path overrides for the feature-extraction scripts.

The feature scripts hardcode the LCA cohort's PetaLibrary input tree and
scratch output tree. The bile-acid (BA) 228-arm set lives under a different
base with a different run-directory name, so each script needs a way to be
pointed elsewhere without editing it.

Defaults are deliberately unchanged: a script invoked with none of these
flags resolves exactly the paths it resolved before, so re-running it on the
LCA cohort reproduces the stored CSVs byte for byte.

Precedence, highest first: --input-base / --output-base, then --base, then
--config, then the script's own defaults.

Usage:

    import feature_paths
    feature_paths.add_base_args(parser)
    args = parser.parse_args()
    input_base, output_base, prod = feature_paths.resolve_bases(
        args, default_input=input_base, default_output=output_base,
        default_runrel=prod)
"""
import os

import yaml


def add_base_args(parser):
    """Adds the path-override flags to an argument parser.

    Args:
        parser (argparse.ArgumentParser): Parser to extend.
    """
    parser.add_argument(
        "--base",
        help="Override both the trajectory input tree and the results output "
             "tree (e.g. /scratch/alpine/ivta1597/BA_boltz_models). Default: "
             "the script's built-in LCA cohort paths.")
    parser.add_argument(
        "--input-base",
        help="Override only the trajectory input tree. Takes precedence over "
             "--base and --config.")
    parser.add_argument(
        "--output-base",
        help="Override only the results output tree. Takes precedence over "
             "--base and --config.")
    parser.add_argument(
        "--config",
        help="YAML config (e.g. config_ba.yaml) to read paths.base and "
             "paths.runrel from. Lower precedence than the explicit flags.")


def resolve_bases(args, default_input, default_output, default_runrel=None):
    """Resolves the input/output bases and run directory for this invocation.

    Args:
        args (argparse.Namespace): Parsed args carrying the flags that
            add_base_args() defined. Missing attributes are treated as unset,
            so a parser that didn't call add_base_args() still works.
        default_input: Input tree the script would use with no overrides.
        default_output: Output tree the script would use with no overrides.
        default_runrel: Run subdirectory the script would use with no
            overrides. Pass None if the caller builds its own.

    Returns:
        tuple: (input_base, output_base, runrel). `runrel` is the
        `default_runrel` passed in unless a --config supplied paths.runrel.

    Raises:
        FileNotFoundError: --config was given but the file doesn't exist.
        KeyError: --config was given but has no paths.base entry.
    """
    get = lambda name: getattr(args, name, None)

    cfg_base = cfg_runrel = None
    if get("config"):
        if not os.path.isfile(args.config):
            raise FileNotFoundError(f"--config not found: {args.config}")
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh) or {}
        paths = cfg.get("paths", {})
        if "base" not in paths:
            raise KeyError(f"{args.config} has no paths.base entry")
        cfg_base = paths["base"]
        cfg_runrel = paths.get("runrel")

    base = get("base") or cfg_base
    input_base = get("input_base") or base or default_input
    output_base = get("output_base") or base or default_output
    runrel = cfg_runrel or default_runrel
    return input_base, output_base, runrel
