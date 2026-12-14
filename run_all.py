r"""Run the whole analysis with one command:   python run_all.py

Outputs go to ..\shank_outputs_v2 (see common.py).  Raw data are only read.
Options (only needed if something is not found automatically):
  --data-root DIR     version 1 data folder
  --long-root DIR     Longitudinal folder with *s1_SelfPace.csv / *s2_SelfPace.csv
  --old-tables DIR    an earlier outputs\tables folder to compare the new results with
  --check-only        only check packages and folders, run nothing
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", type=Path)
ap.add_argument("--long-root", type=Path)
ap.add_argument("--old-tables", type=Path)
ap.add_argument("--check-only", action="store_true")
args = ap.parse_args()

if sys.version_info < (3, 9):
    sys.exit("STOP: Python 3.9 or newer is needed.")
HAS_BUILDER = (Path(__file__).resolve().parent / "build_manuscript.py").exists()   # optional, not part of the public release
need = ["numpy", "pandas", "scipy", "matplotlib", "statsmodels"] + (["docx"] if HAS_BUILDER else [])
missing = [m for m in need if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"STOP: missing packages: {', '.join(missing)}\nRun:  python -m pip install {' '.join('python-docx' if m == 'docx' else m for m in missing)}")

import numpy as np
import pandas as pd
import common as C

HERE = Path(__file__).resolve().parent
PROJECT = C.PROJECT_DIR


def stop(msg: str):
    sys.exit("STOP: " + msg)


# ------------------------------------------------------------ find the data
data_root = args.data_root or C.DATA_BASE / C.DATA_SUBFOLDER
if not data_root.is_dir():
    stop(f"version 1 data folder not found: {data_root}\nGive it with --data-root \"<folder>\"")
for name in (C.REFERENCE_FILENAME, C.PD_CLINICAL_FILENAME, C.CONTROL_CLINICAL_FILENAME):
    C.find_named_file(data_root, name)

long_root = args.long_root
if long_root is None:
    hits = sorted({p.parent for p in PROJECT.rglob("*s1_SelfPace.csv")})
    if len(hits) > 1:
        stop("several Longitudinal folders found, choose one with --long-root:\n  " + "\n  ".join(map(str, hits)))
    long_root = hits[0] if hits else None
elif not long_root.is_dir():
    stop(f"--long-root is not a folder: {long_root}")
long_clin = sorted(p for p in PROJECT.rglob("*.csv") if "Longitudinal" in p.name and "Clinical" in p.name)

print(f"Version 1 data : {data_root}")
print(f"Longitudinal   : {long_root or 'NOT FOUND - step4c will be skipped'}")
print(f"Long. clinical : {long_clin[0] if long_clin else 'not found'}")
print(f"Outputs        : {C.WORK_DIR}")
if long_root is None:
    stop("Longitudinal folder not found. The analysis needs it. Give it with --long-root \"<folder>\"")
if args.check_only:
    sys.exit(0)

# keep the previous results and start clean, so that no old table can enter the new results
if any(C.TABLE_DIR.glob("*.csv")):
    kept = C.WORK_DIR.with_name(f"{C.WORK_DIR.name}_previous_{time.strftime('%Y%m%d_%H%M%S')}")
    try:
        C.WORK_DIR.rename(kept)
    except OSError:
        stop(f"cannot rename {C.WORK_DIR}. Close Word, Excel and any window open in that folder, then run again.")
    for d in (C.OUT_DIR, C.TABLE_DIR, C.FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    print(f"Previous results kept in: {kept}")

# ------------------------------------------------------------ run the steps
LOG_DIR = C.WORK_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
(C.WORK_DIR / "environment.txt").write_text(
    f"Python {platform.python_version()} on {platform.platform()}\nRun {time.strftime('%Y-%m-%d %H:%M')}\n\n{freeze}",
    encoding="utf-8")

steps = [("step0_audit_data.py", []),
         ("step1_build_dataset.py", []),
         ("step2_exploratory_analysis.py", []),
         ("step3_additional_analyses.py", ["--recompute"]),
         ("step3b_sensitivity_checks.py", []),
         ("step4a_height_adjustment.py", []),
         ("step4b_shank_speed.py", ["--recompute"])]
if long_root:
    extra = ["--long-root", str(long_root), "--recompute"]
    if long_clin:
        extra += ["--clinical", str(long_clin[0])]
    steps.append(("step4c_between_session_reliability.py", extra))
steps.append(("step5_review_round2.py", []))
steps += [("step7_extra_checks.py", []), ("step8_subsample_stride_time.py", [])]
steps += [("check_walkway_pairing.py", []), ("step6_manuscript_checks.py", [])]
if HAS_BUILDER:                                          # manuscript files are built only where the builder is present
    steps.append(("build_manuscript.py", []))

for i, (script, extra) in enumerate(steps, 1):
    print(f"\n===== [{i}/{len(steps)}] {script} =====", flush=True)
    t0 = time.time()
    with open(LOG_DIR / (Path(script).stem + ".log"), "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, str(HERE / script), "--data-root", str(data_root), *extra],
                             cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="")
            log.write(line)
        p.wait()
    if p.returncode != 0:
        stop(f"{script} failed. Send me {LOG_DIR / (Path(script).stem + '.log')}")
    print(f"----- done in {(time.time() - t0) / 60:.1f} min")

# ------------------------------------------------------------ compare with earlier results
if args.old_tables:
    old_dirs = [args.old_tables]
elif (HERE / "baseline_v2").is_dir():
    old_dirs = [HERE / "baseline_v2"]                    # frozen v2 summary tables
else:
    old_dirs = sorted({p.parent for p in PROJECT.rglob("analysis_dataset_participant_level.csv")
                       if C.WORK_DIR not in p.parents and "before_verify" not in p.parent.name})

report = []


def say(s: str):
    print(s)
    report.append(s)


say("\n===== Comparison with earlier results =====")
if not old_dirs:
    say("NOT COMPARED: no earlier tables found. Copy your old outputs\\tables folder anywhere inside")
    say(f"'{PROJECT.name}' (not inside shank_outputs_v2) or use --old-tables, then run again.")
SKIP = {"audit_file_inventory.csv"}                      # holds machine-specific file paths
for old_dir in old_dirs:
    say(f"\nEarlier tables: {old_dir}")
    same, diff, absent = 0, [], []
    for old in sorted(old_dir.glob("*.csv")):
        if old.name in SKIP:
            continue
        new = C.TABLE_DIR / old.name
        if not new.exists():
            absent.append(old.name)
            continue
        a, b = pd.read_csv(old), pd.read_csv(new)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            diff.append(f"{old.name}: size or columns differ {a.shape} -> {b.shape}")
            continue
        bad = []
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                if not np.isclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True).all():
                    d = np.abs(x - y)
                    big = np.nanmax(d) if np.isfinite(d).any() else float("nan")
                    bad.append(f"{c} (largest difference {big:.3g})")
            elif not a[c].astype(str).equals(b[c].astype(str)):
                bad.append(f"{c} (text)")
        if bad:
            diff.append(f"{old.name}: " + "; ".join(bad[:5]) + (f"; +{len(bad) - 5} more columns" if len(bad) > 5 else ""))
        else:
            same += 1
    say(f"identical: {same}   different: {len(diff)}   not produced this time: {len(absent)}")
    for line in diff:
        say("  DIFFERENT  " + line)
    for name in absent:
        say("  NOT PRODUCED  " + name)

(C.WORK_DIR / "comparison_report.txt").write_text("\n".join(report), encoding="utf-8")
print(f"\nFinished. Everything is in {C.WORK_DIR}")
