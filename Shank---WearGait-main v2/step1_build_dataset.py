"""STEP 1 - Build the common analysis file: ONE ROW PER UNIQUE PARTICIPANT (version 1).

Merges
  * demographics + MDS-UPDRS (PD and control tables)
  * PKMAS walkway reference gait metrics (SelfPace _sp, HurriedPace _hp; standard, non-mat rows)
  * IMU features from ONE lower-limb site (default: shank; both sides + mean + asymmetry)

Sensor features deliberately avoid fragile stride-event detection (the first pipeline over-detected
peaks).  Instead, per side:
  - amplitude: RMS, 95th/99th percentile of the angular-velocity magnitude (rad/s)
  - rhythm   : stride time + stride regularity from the autocorrelation of the dominant
               (largest-variance) gyroscope axis; axis is chosen from the sensor only.
Walking samples = GeneralEvent == "walk".  The walkway reference is NOT used to tune anything.

Run:  python step1_build_dataset.py            (optionally  --site ankle|foot|thigh|shank)
Outputs (MyWork/outputs/tables): analysis_dataset_participant_level.csv,
                                 data_dictionary.csv, build_log.txt
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

import common as C

warnings.filterwarnings("ignore", category=RuntimeWarning)

SITES = {  # site -> (left IMU, right IMU)  [names from the WearGait-PD data description]
    "shank": ("L_LatShank", "R_LatShank"),
    "ankle": ("L_Ankle", "R_Ankle"),
    "foot": ("L_DorsalFoot", "R_DorsalFoot"),
    "thigh": ("L_MidLatThigh", "R_MidLatThigh"),
}
MIN_SEG_S = 5.0          # shortest walking segment used for rhythm features
TRIM_S = 0.5             # trimmed from both ends of every segment (start/stop transients)
STRIDE_LAG_RANGE_S = (0.7, 2.0)


def extra(p):
    p.add_argument("--site", choices=list(SITES), default="shank",
                   help="Which lower-limb IMU site to analyse (default: shank).")


args = C.parse_args("Build participant-level analysis dataset", extra)
ROOT = C.find_data_root(args.data_root)
SITE = args.site
LOG: list[str] = []
def say(s=""):
    print(s); LOG.append(s)

say(f"Data root: {ROOT}\nSensor site: {SITE} {SITES[SITE]}")


# ---------------------------------------------------------------- sensor features
def gyro_columns(header: list[str], loc: str) -> list[str]:
    pat = re.compile(rf"^{re.escape(loc)}_?Gyr_?[XYZ]$", re.IGNORECASE)
    cols = [c for c in header if pat.match(c)]
    return sorted(cols, key=lambda c: c[-1].upper())


def side_features(path, loc: str) -> dict:
    out = {"ok": False}
    header = list(pd.read_csv(path, nrows=0).columns)
    gcols = gyro_columns(header, loc)
    if len(gcols) < 3 or "Time" not in header or "GeneralEvent" not in header:
        return out
    df = pd.read_csv(path, usecols=["Time", "GeneralEvent"] + gcols, low_memory=False)
    t = C.parse_time_seconds(df["Time"])
    dt = np.nanmedian(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        return out
    fs = 1.0 / dt
    g = np.array(df[gcols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    walk = np.array(df["GeneralEvent"].astype(str).str.strip().str.lower().eq("walk")) & np.isfinite(g).all(axis=1)
    segs = C.contiguous_segments(walk, int(MIN_SEG_S * fs))
    trim = int(TRIM_S * fs)
    segs = [(a + trim, b - trim) for a, b in segs if (b - a + 1) > 2 * trim + int(2 * fs)]
    if not segs:
        return out

    sos_lp = butter(4, min(12.0, 0.4 * fs), btype="low", fs=fs, output="sos")
    sos_bp = butter(3, [0.5, min(5.0, 0.4 * fs)], btype="band", fs=fs, output="sos")
    mags, rhythm = [], []
    for a, b in segs:
        x = g[a:b + 1]
        mags.append(np.linalg.norm(sosfiltfilt(sos_lp, x, axis=0), axis=1))
    var = np.var(np.vstack([g[a:b + 1] for a, b in segs]), axis=0)
    axis = int(np.argmax(var))                       # dominant axis, chosen from the sensor only
    lo, hi = (int(STRIDE_LAG_RANGE_S[0] * fs), int(STRIDE_LAG_RANGE_S[1] * fs))
    for a, b in segs:
        s = sosfiltfilt(sos_bp, g[a:b + 1, axis])
        s = s - s.mean()
        n = len(s)
        if n < hi + int(fs):
            continue
        ac = np.correlate(s, s, mode="full")[n - 1:]
        ac = ac / ac[0] if ac[0] > 0 else ac
        ac = np.clip(ac / (1.0 - np.arange(n) / n), -1, 1)   # unbiased correction, bounded
        seg = ac[lo:hi + 1]
        pk, _ = find_peaks(seg)
        if len(pk) == 0:
            continue
        # first peak that is nearly as high as the best one -> avoids picking 2x the stride time
        k = int(next(i for i in pk if seg[i] >= 0.85 * seg[pk].max()))
        rhythm.append((n, (lo + k) / fs, float(seg[k])))
    allmag = np.concatenate(mags)
    out.update({
        "ok": True,
        "gyr_rms": float(np.sqrt(np.mean(allmag ** 2))),
        "gyr_p95": float(np.percentile(allmag, 95)),
        "gyr_p99": float(np.percentile(allmag, 99)),
        "walk_seconds": float(len(allmag) / fs),
        "n_segments": len(segs),
        "dominant_axis": "XYZ"[axis],
    })
    if rhythm:
        w = np.array([r[0] for r in rhythm], float)
        out["stride_time_s"] = float(np.average([r[1] for r in rhythm], weights=w))
        out["stride_regularity"] = float(np.average([r[2] for r in rhythm], weights=w))
        out["stride_time_cv_pct"] = (float(np.std([r[1] for r in rhythm], ddof=1) /
                                           np.mean([r[1] for r in rhythm]) * 100)
                                     if len(rhythm) > 2 else np.nan)
    return out


def participant_site_features(pid: str, paths: dict, suffix: str) -> dict:
    res = {}
    for side, loc in zip(("L", "R"), SITES[SITE]):
        res[side] = side_features(paths[pid], loc) if pid in paths else {"ok": False}
    row = {}
    for side in ("L", "R"):
        for k in ("gyr_rms", "gyr_p95", "gyr_p99", "stride_time_s", "stride_regularity"):
            row[f"{SITE}_{side}_{k}_{suffix}"] = res[side].get(k, np.nan)
    for k in ("gyr_rms", "gyr_p95", "gyr_p99", "stride_time_s", "stride_regularity"):
        a, b = row[f"{SITE}_L_{k}_{suffix}"], row[f"{SITE}_R_{k}_{suffix}"]
        row[f"{SITE}_mean_{k}_{suffix}"] = np.nanmean([a, b]) if np.isfinite([a, b]).any() else np.nan
        if np.isfinite(a) and np.isfinite(b) and (a + b) > 0 and k in ("gyr_p99", "gyr_rms", "stride_time_s"):
            row[f"{SITE}_asym_{k}_pct_{suffix}"] = abs(a - b) / ((a + b) / 2) * 100
    row[f"{SITE}_cadence_spm_{suffix}"] = (120.0 / row[f"{SITE}_mean_stride_time_s_{suffix}"]
                                           if np.isfinite(row[f"{SITE}_mean_stride_time_s_{suffix}"]) else np.nan)
    row[f"{SITE}_walk_seconds_{suffix}"] = float(np.nansum([res[s].get("walk_seconds", np.nan) for s in "LR"]))
    return row


# ---------------------------------------------------------------- load tables
pd_c = C.load_clinical_table(C.find_named_file(ROOT, C.PD_CLINICAL_FILENAME), "PD")
co_c = C.load_clinical_table(C.find_named_file(ROOT, C.CONTROL_CLINICAL_FILENAME), "Control")
clin = pd.concat([pd_c, co_c], ignore_index=True)
n0 = len(clin)
clin = clin[clin["participant_id"].str.match(C.BASELINE_ID)]
clin = clin.drop_duplicates("participant_id", keep="first").reset_index(drop=True)
clin["sex_male"] = C.sex_to_male(clin["sex_raw"])
say(f"Clinical rows: {n0} -> {len(clin)} unique baseline participants "
    f"(PD={int((clin.group == 'PD').sum())}, Control={int((clin.group == 'Control').sum())})")

ref_wide, ref_audit = C.load_reference_wide(C.find_named_file(ROOT, C.REFERENCE_FILENAME))
ref_wide = ref_wide[ref_wide["participant_id"].str.match(C.BASELINE_ID)]
say(f"Walkway reference: {len(ref_wide)} participants with SelfPace/HurriedPace rows; "
    f"excluded copied rows: {int(ref_audit['excluded_copied_row'].sum())}; "
    f"dropped duplicate rows: {int(ref_audit['dropped_duplicate_row'].sum())}")

# sensor file index  {ID: path} per task (standard, non-mat files only)
index = {"SelfPace": {}, "HurriedPace": {}}
for p in ROOT.rglob("*.csv"):
    if C.WORK_DIR in p.parents:
        continue
    m = re.match(r"^([^_]+)_(SelfPace|HurriedPace)$", p.stem, re.IGNORECASE)
    if m:
        task = "SelfPace" if m.group(2).lower() == "selfpace" else "HurriedPace"
        index[task].setdefault(C.clean_id(m.group(1)), p)
say(f"Sensor files: SelfPace={len(index['SelfPace'])}  HurriedPace={len(index['HurriedPace'])} (standard, non-mat)")

# ---------------------------------------------------------------- sensor features
rows = []
ids = clin["participant_id"].tolist()
for i, pid in enumerate(ids, 1):
    if i % 20 == 0 or i == len(ids):
        print(f"  sensor features {i}/{len(ids)}")
    row = {"participant_id": pid}
    for task, suf in (("SelfPace", "sp"), ("HurriedPace", "hp")):
        try:
            row.update(participant_site_features(pid, index[task], suf))
        except Exception as exc:                      # keep going; record the failure
            say(f"  WARNING {pid} {task}: {type(exc).__name__}: {exc}")
    rows.append(row)
sens = pd.DataFrame(rows)

# ---------------------------------------------------------------- merge + derived variables
ds = clin.merge(ref_wide, on="participant_id", how="left").merge(sens, on="participant_id", how="left")
ds["has_walkway_sp"] = ds["velocity_cm_s_sp"].notna()
ds["has_sensor_sp"] = ds[f"{SITE}_mean_gyr_p99_sp"].notna()
for suf in ("sp", "hp"):
    ds[f"stride_length_norm_{suf}"] = ds[f"stride_length_cm_{suf}"] / ds["height_cm"]       # x height
    ds[f"velocity_norm_{suf}"] = ds[f"velocity_cm_s_{suf}"] / ds["height_cm"]               # heights / s
ds["velocity_reserve_cm_s"] = ds["velocity_cm_s_hp"] - ds["velocity_cm_s_sp"]                 # hurried - self
ds["velocity_reserve_pct"] = ds["velocity_reserve_cm_s"] / ds["velocity_cm_s_sp"] * 100

assert ds["participant_id"].is_unique, "participant_id not unique!"
ds.to_csv(C.DATASET_CSV, index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- flow + dictionary
say("\nPARTICIPANT FLOW")
say(ds.groupby("group").agg(n=("participant_id", "size"),
                            with_walkway_sp=("has_walkway_sp", "sum"),
                            with_sensor_sp=("has_sensor_sp", "sum"),
                            with_updrs3=("updrs3_total", lambda s: int(s.notna().sum()))).to_string())
say("\nWalkway (self-paced) availability by site:")
say(ds.groupby("site").agg(n=("participant_id", "size"), with_walkway_sp=("has_walkway_sp", "sum"),
                           with_sensor_sp=("has_sensor_sp", "sum")).to_string())
say("\nMissingness (% of rows) for key variables:")
key = ["age_years", "sex_male", "height_cm", "updrs3_total", "velocity_cm_s_sp", "cadence_spm_sp",
       f"{SITE}_mean_gyr_p99_sp", f"{SITE}_mean_stride_time_s_sp"]
say((ds[key].isna().mean() * 100).round(1).to_string())

dd = pd.DataFrame({"variable": ds.columns,
                   "dtype": [str(t) for t in ds.dtypes],
                   "n_non_missing": ds.notna().sum().values})
dd.to_csv(C.TABLE_DIR / "data_dictionary.csv", index=False, encoding="utf-8-sig")
(C.TABLE_DIR / "build_log.txt").write_text("\n".join(LOG), encoding="utf-8")
say(f"\nSaved analysis file: {C.DATASET_CSV}  ({ds.shape[0]} rows x {ds.shape[1]} columns)")