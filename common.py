"""Shared helpers for the WearGait-PD shank study.

Folder layout expected (paths are worked out from where this file is):
  Parkinson Data/
    WearGait_PD_CSV_FILES1/WearGait-PD/    version 1 data
    <Longitudinal folder>/                 *s1_SelfPace.csv, *s2_SelfPace.csv
    GIT/
      <this code folder>/                  these scripts
      shank_outputs_v2/                    all outputs
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ folders
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent                 # the "Parkinson Data" folder
DATA_BASE = PROJECT_DIR / "WearGait_PD_CSV_FILES1"
DATA_SUBFOLDER = "WearGait-PD"
WORK_DIR = SCRIPT_DIR.parent / "shank_outputs_v2"                # all outputs go here
OUT_DIR = WORK_DIR / "outputs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
for _d in (OUT_DIR, TABLE_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASET_CSV = TABLE_DIR / "analysis_dataset_participant_level.csv"

REFERENCE_FILENAME = "PKMAS Walkway Gait Metrics - HP+SP.csv"
PD_CLINICAL_FILENAME = "PD - Demographic+Clinical - datasetV1.csv"
CONTROL_CLINICAL_FILENAME = "CONTROLS - Demographic+Clinical - datasetV1.csv"

# Version-1 (cross-sectional) participant IDs look like NLS022, HC105, WPD003,
# WHC014.  IDs with a suffix (NLS103_2, ..._s2) are repeat sessions -> excluded
# so that every participant appears exactly once.
BASELINE_ID = re.compile(r"^[A-Za-z]+\d+$")


# ------------------------------------------------------------------ locating
def parse_args(description: str, extra=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-root", type=Path, default=None,
                   help="Optional. Folder containing the dataset (searched recursively). "
                        "Default: auto-detected from the folder layout described at the top of this file.")
    if extra:
        extra(p)
    # parse_known_args so the scripts also run inside notebooks / interactive windows
    args, _ = p.parse_known_args()
    return args


def _find_files(root: Path, filename: str) -> list[Path]:
    low = filename.lower()
    return [p for p in root.rglob("*")
            if p.is_file() and p.name.lower() == low and WORK_DIR not in p.parents]


def find_data_root(cli_root: Path | None = None) -> Path:
    """Priority: --data-root  >  DATA_BASE\\WearGait-PD  >  auto-search upward from the scripts."""
    if cli_root is not None:
        if not cli_root.is_dir():
            sys.exit(f"ERROR: --data-root is not a folder: {cli_root}")
        return cli_root.resolve()
    for cand in (DATA_BASE / DATA_SUBFOLDER, DATA_BASE):
        if cand.is_dir() and _find_files(cand, REFERENCE_FILENAME):
            return cand
    for anc in [SCRIPT_DIR, SCRIPT_DIR.parent, *list(SCRIPT_DIR.parents)[1:3]]:
        if _find_files(anc, REFERENCE_FILENAME):
            return anc
    sys.exit(f"ERROR: dataset not found. Looked in {DATA_BASE / DATA_SUBFOLDER} and above {SCRIPT_DIR}.\n"
             f"Could not find '{REFERENCE_FILENAME}'. Run with:  --data-root \"<folder>\"")


def find_named_file(root: Path, filename: str) -> Path:
    hits = _find_files(root, filename)
    if not hits:
        sys.exit(f"ERROR: '{filename}' not found under {root}")
    if len(hits) > 1:
        print(f"  note: {len(hits)} copies of '{filename}' found; using {hits[0]}")
    return hits[0]


# ------------------------------------------------------------------ parsing
def clean_id(x: Any) -> str:
    """'NLS145 (control)' -> 'NLS145'  (some folders/rows carry a label in brackets)."""
    return re.sub(r"\s*\(.*?\)", "", str(x)).strip()


def safe_float(value: Any) -> float:
    try:
        text = str(value).strip()
        if text == "" or text.lower() in {"nan", "na", "n/a", "none", "-", "--"}:
            return np.nan
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def make_unique_names(names: list[str]) -> list[str]:
    out, counts = [], {}
    for i, name in enumerate(names):
        name = str(name).strip() if name is not None else ""
        if not name or name.lower() == "nan":
            name = f"unnamed_{i + 1}"
        if name in counts:
            counts[name] += 1
            name = f"{name}__{counts[name]}"
        else:
            counts[name] = 0
        out.append(name)
    return out


def parse_time_seconds(values: pd.Series) -> np.ndarray:
    """'0.01 sec' -> 0.01"""
    ext = values.astype(str).str.extract(
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)", expand=False)
    return pd.to_numeric(ext, errors="coerce").to_numpy(dtype=float)


def contiguous_segments(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of True runs with length >= min_len."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    out, start, prev = [], int(idx[0]), int(idx[0])
    for x in idx[1:]:
        x = int(x)
        if x != prev + 1:
            if prev - start + 1 >= min_len:
                out.append((start, prev))
            start = x
        prev = x
    if prev - start + 1 >= min_len:
        out.append((start, prev))
    return out


# ------------------------------------------------------------------ clinical
EXTRA_CLINICAL_PATTERN = re.compile(
    r"hoehn|h&y|h\s*&\s*y|ledd|levodopa|dbs|medication|on/off|moca|fall|freez|handed|race|ethnic",
    re.IGNORECASE)


def load_clinical_table(path: Path, cohort: str) -> pd.DataFrame:
    """Clinical CSVs have the real column names on the SECOND row."""
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, low_memory=False)
    headers = make_unique_names(raw.iloc[1].tolist())
    data = raw.iloc[2:].copy().reset_index(drop=True)
    data.columns = headers
    id_col = next((c for c in data.columns if c.strip().lower() == "subject id"), data.columns[0])
    data = data.rename(columns={id_col: "participant_id"})
    data["participant_id"] = data["participant_id"].map(clean_id)
    data = data[data["participant_id"].ne("")].copy()
    data["group"] = cohort

    low = {c.strip().lower(): c for c in data.columns}

    def pick(*names):
        return next((low[n] for n in names if n in low), None)

    out = pd.DataFrame({"participant_id": data["participant_id"], "group": data["group"]})
    c = pick("age (years)", "age")
    out["age_years"] = data[c].map(safe_float) if c else np.nan
    # Gender and Sex are separate columns and each has gaps -> use Gender, fill blanks from Sex
    g_col, s_col = pick("gender"), pick("sex")
    g = data[g_col].astype(str).str.strip() if g_col else pd.Series("", index=data.index)
    s_ = data[s_col].astype(str).str.strip() if s_col else pd.Series("", index=data.index)
    blank = lambda x: x.str.lower().isin({"", "nan", "none", "-", "na", "n/a"})
    out["sex_raw"] = np.where(blank(g), s_, g)
    out["site"] = out["participant_id"].str.extract(r"^([A-Za-z]+)", expand=False)
    c = pick("modified hoehn & yahr score")
    out["hoehn_yahr"] = data[c].map(safe_float) if c else np.nan
    c = pick("height (in)")
    out["height_cm"] = data[c].map(safe_float) * 2.54 if c else np.nan
    c = pick("weight (kg)")
    out["weight_kg"] = data[c].map(safe_float) if c else np.nan
    c = pick("years since pd diagnosis")
    out["years_since_dx"] = data[c].map(safe_float) if c else np.nan
    out["bmi"] = out["weight_kg"] / (out["height_cm"] / 100.0) ** 2

    # MDS-UPDRS Part III: total only when every item is answered
    p3 = [c for c in data.columns if c.strip().startswith("MDSUPDRS_3-")]
    if p3:
        items = data[p3].apply(pd.to_numeric, errors="coerce")
        out["updrs3_items_answered"] = items.notna().sum(axis=1)
        out["updrs3_total"] = np.where(items.notna().all(axis=1), items.sum(axis=1), np.nan)
    else:
        out["updrs3_items_answered"], out["updrs3_total"] = np.nan, np.nan
    gait_items = ["MDSUPDRS_3-10", "MDSUPDRS_3-11", "MDSUPDRS_3-12", "MDSUPDRS_3-13"]
    if all(c in data.columns for c in gait_items):
        g = data[gait_items].apply(pd.to_numeric, errors="coerce")
        out["updrs3_gait_item_3_10"] = g["MDSUPDRS_3-10"]
        out["updrs3_gait_posture_sum"] = np.where(g.notna().all(axis=1), g.sum(axis=1), np.nan)
    else:
        out["updrs3_gait_item_3_10"] = np.nan
        out["updrs3_gait_posture_sum"] = np.nan

    # keep any other clinically interesting columns as-is (prefixed "clin_")
    for c in data.columns:
        if c in {"participant_id", "group"} or c in p3:
            continue
        if EXTRA_CLINICAL_PATTERN.search(c):
            out["clin_" + re.sub(r"[^A-Za-z0-9]+", "_", c).strip("_")] = data[c].replace({"": np.nan})
    return out


def sex_to_male(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.lower()
    male = s.str.startswith("m")                         # male, man, M
    female = s.str.startswith("f") | s.str.startswith("w")   # female, F, woman, W
    return pd.Series(np.where(male, 1.0, np.where(female, 0.0, np.nan)), index=series.index)


# ------------------------------------------------------------------ reference
REF_METRICS = {   # output name -> PKMAS column (".1" = the summary block used in the earlier pipeline)
    "step_length_cm": "Step Length (cm.).1",
    "stride_length_cm": "Stride Length (cm.).1",
    "step_time_s": "Step Time (sec.).1",
    "stride_time_s": "Stride Time (sec.).1",
    "velocity_cm_s": "Velocity (cm./sec.)",
    "cadence_spm": "Cadence (steps/min.)",
    "ambulation_time_s": "Ambulation Time (sec.)",
    "fap": "FAP",
    "mean_egvi": "Mean eGVI",
}


# Walkway rows that are not usable. Decided from walkway data only (no sensor values).
# NLS165 SelfPace repeats NLS166's row (193 of 195 other columns identical) and does not match
# the foot contacts in NLS165's own recording.
EXCLUDED_WALKWAY_ROWS = {("NLS165", "SelfPace")}


def load_reference_wide(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per participant: SelfPace (_sp) and HurriedPace (_hp) walkway rows.

    A trailing space in the Task column does NOT mark a different recording: rows with and
    without it match the foot contacts of the standard (non-mat) files.
    Returns (wide table, audit table of rows).
    """
    ref = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    ref["participant_id"] = ref["Participant ID"].map(clean_id)
    ref = ref[ref["participant_id"].ne("")].copy()
    ref["task_raw"] = ref["Task"].astype(str)
    ref["task_base"] = ref["task_raw"].str.strip()
    ref["trailing_space"] = ref["task_raw"].str.endswith(" ")
    for new, src in REF_METRICS.items():
        ref[new] = ref[src].map(safe_float) if src in ref.columns else np.nan
    audit = ref[["participant_id", "task_raw", "trailing_space"]].copy()

    std = ref[ref["task_base"].isin(["SelfPace", "HurriedPace"])].copy()
    excl = pd.Series([k in EXCLUDED_WALKWAY_ROWS for k in zip(std["participant_id"], std["task_base"])],
                     index=std.index)
    audit["excluded_copied_row"] = False
    audit.loc[std.index[excl], "excluded_copied_row"] = True
    std = std[~excl]
    dup = std.duplicated(["participant_id", "task_base"], keep="first")
    audit["dropped_duplicate_row"] = False
    audit.loc[std.index[dup], "dropped_duplicate_row"] = True
    std = std[~dup]
    parts = []
    for task, suffix in (("SelfPace", "sp"), ("HurriedPace", "hp")):
        t = std[std["task_base"] == task].set_index("participant_id")[list(REF_METRICS)]
        t.columns = [f"{c}_{suffix}" for c in t.columns]
        parts.append(t)
    wide = pd.concat(parts, axis=1).reset_index()
    return wide, audit


# ------------------------------------------------------------------ statistics
def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN-safe)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(pv)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out
