"""STEP 3b - Two sensitivity checks suggested by the dataset documentation (exploratory, post hoc).

A. CLINICAL-EVALUATION TIMING (PD only)
   The WearGait-PD documentation says the MDS-UPDRS was completed on the day of the session "when possible";
   otherwise the most recent evaluation was used.  The PD clinical file has a column
   "Days since Part III Clinical Evaluation".  This check repeats the partial Spearman association of shank
   angular velocity with item 3.10, items 3.10-3.13 and the MDS-UPDRS III total in subsets defined by that
   column: all PD with a value, same day (0 days), within 30 days (absolute value), and more than 30 days.
   The 30-day window is an arbitrary convenience threshold, chosen before looking at results.
   Controls have no such column and are not part of this check.

B. MANUALLY ALIGNED RECORDINGS
   The documentation lists participants whose walkway and sensor streams needed manual alignment in all trials
   (NLS141, HC100, HC106).  This check repeats the sensor-vs-walkway agreement for stride time and cadence
   with and without them.

Reads : outputs/tables/analysis_dataset_participant_level.csv (from step 1) and the PD clinical file in the dataset.
Writes: T10_clinical_timing_associations.csv, T11_agreement_excluding_manual_alignment.csv,
        additional_checks_3b_summary.txt   (all in outputs/tables)
Run   : python step3b_sensitivity_checks.py [--data-root "<folder>"] [--n-boot 2000]
Everything here is exploratory; no multiplicity correction is applied.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import common as C

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 20261020
MANUAL_ALIGN_IDS = ["NLS141", "HC100", "HC106"]     # listed in the dataset documentation
WINDOW_DAYS = 30


def _extra(p):
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--clinical-csv", type=str, default=None,
                   help="optional explicit path to the PD clinical CSV (default: found under the data root)")


args = C.parse_args("Sensitivity checks 3b", _extra)
B = args.n_boot
rng = np.random.default_rng(SEED)
SUMMARY: list[str] = []


def say(s: str = ""):
    print(s)
    SUMMARY.append(s)


if not C.DATASET_CSV.exists():
    raise SystemExit(f"Run step1_build_dataset.py first (missing {C.DATASET_CSV})")
ds = pd.read_csv(C.DATASET_CSV)
SITE = next((c.split("_mean_gyr_p99_sp")[0] for c in ds.columns if c.endswith("_mean_gyr_p99_sp")), "shank")
ds["site_va"] = ds["site"].isin(["WPD", "WHC"]).astype(int)
COVARS = ["age_years", "sex_male", "site_va"]


def rank_cols(a):
    return np.column_stack([stats.rankdata(a[:, j]) for j in range(a.shape[1])])


def partial_rho(x, y, Z) -> float:
    """Same definition as steps 2 and 3."""
    Z = np.asarray(Z, float).reshape(len(x), -1)
    R = rank_cols(np.column_stack([x, y, Z]))
    D = np.column_stack([np.ones(len(R)), R[:, 2:]])
    res = lambda v: v - D @ np.linalg.lstsq(D, v, rcond=None)[0]
    rx, ry = res(R[:, 0]), res(R[:, 1])
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def rho_p(rho, n, k):
    dof = n - 2 - k
    if dof < 1 or not np.isfinite(rho):
        return np.nan
    t = rho * np.sqrt(dof / max(1e-12, 1 - rho ** 2))
    return float(2 * stats.t.sf(abs(t), dof))


def boot_ci(fn, n):
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        try:
            v = fn(idx)
        except Exception:
            continue
        if np.all(np.isfinite(v)):
            vals.append(np.atleast_1d(v))
    if len(vals) < 0.5 * B:
        return None
    a = np.array(vals)
    return np.percentile(a, 2.5, axis=0), np.percentile(a, 97.5, axis=0)


say("ADDITIONAL CHECKS 3b - exploratory, post hoc, no multiplicity correction\n"
    f"Sensor site: {SITE}.  Bootstrap resamples: {B}.  Seed: {SEED}.\n")

# ------------------------------------------------------------------ A. clinical timing
if args.clinical_csv:
    clin_path = Path(args.clinical_csv)
else:
    ROOT = C.find_data_root(args.data_root)
    clin_path = C.find_named_file(ROOT, C.PD_CLINICAL_FILENAME)
# the clinical CSVs carry the real column names on the SECOND row (same reading as common.load_clinical_table)
raw = pd.read_csv(clin_path, header=None, dtype=str, keep_default_na=False, low_memory=False)
clin = raw.iloc[2:].copy().reset_index(drop=True)
clin.columns = C.make_unique_names(raw.iloc[1].tolist())
id_col = next((c for c in clin.columns if c.strip().lower() in ("subject id", "participant id")), clin.columns[0])
day_col = next((c for c in clin.columns if re.search(r"days\s+since\s+part\s*iii", c, re.IGNORECASE)), None)
if day_col is None:
    cand = [c for c in clin.columns if re.search(r"day|evaluation", c, re.IGNORECASE)]
    raise SystemExit("Column 'Days since Part III Clinical Evaluation' not found in the PD clinical file. "
                     f"Columns mentioning day/evaluation: {cand}")
clin = clin.assign(participant_id=clin[id_col].map(C.clean_id))
raw_days = clin[day_col]
days = pd.to_numeric(raw_days, errors="coerce")
n_text = int(raw_days.notna().sum() - days.notna().sum())
clin["days_since_part3"] = days
dd = ds.merge(clin[["participant_id", "days_since_part3"]].drop_duplicates("participant_id"),
              on="participant_id", how="left")
pdd = dd[dd.group == "PD"].copy()

say("A. CLINICAL-EVALUATION TIMING (PD only)")
say(f"  Column used: '{day_col}'. PD rows: {len(pdd)}; numeric value present: {int(pdd.days_since_part3.notna().sum())}; "
    f"non-numeric entries ignored in the whole clinical file: {n_text}.")
dv = pdd.days_since_part3.dropna()
if len(dv):
    say(f"  Distribution (days): min {dv.min():.0f}, median {dv.median():.0f}, max {dv.max():.0f}; "
        f"exactly 0: {int((dv == 0).sum())}; |days| <= {WINDOW_DAYS}: {int((dv.abs() <= WINDOW_DAYS).sum())}; "
        f"|days| > {WINDOW_DAYS}: {int((dv.abs() > WINDOW_DAYS).sum())}; negative values: {int((dv < 0).sum())}.")

subsets = {
    "all PD with a days value": pdd.days_since_part3.notna(),
    "same day (0 days)": pdd.days_since_part3 == 0,
    f"within {WINDOW_DAYS} days (absolute)": pdd.days_since_part3.abs() <= WINDOW_DAYS,
    f"more than {WINDOW_DAYS} days (absolute)": pdd.days_since_part3.abs() > WINDOW_DAYS,
}
imu = {f"{SITE}_mean_gyr_rms_sp": "Angular velocity RMS", f"{SITE}_mean_gyr_p99_sp": "Peak angular velocity (p99)"}
scores = {"updrs3_gait_item_3_10": "Item 3.10", "updrs3_gait_posture_sum": "Items 3.10-3.13",
          "updrs3_total": "MDS-UPDRS III total"}
rows = []
for sname, mask in subsets.items():
    sub = pdd[mask]
    for xv, xl in imu.items():
        for sc, scl in scores.items():
            if xv not in sub.columns or sc not in sub.columns:
                continue
            d = sub[[xv, sc] + COVARS].dropna()
            row = {"subset": sname, "imu_outcome": xl, "clinical_score": scl, "n": len(d)}
            if len(d) >= 15:
                x, y, Z = d[xv].to_numpy(float), d[sc].to_numpy(float), d[COVARS].to_numpy(float)
                r = partial_rho(x, y, Z)
                bc = boot_ci(lambda idx: partial_rho(x[idx], y[idx], Z[idx]), len(d))
                row.update({"partial_rho": r, "ci_low": bc[0][0] if bc else np.nan,
                            "ci_high": bc[1][0] if bc else np.nan, "p": rho_p(r, len(d), len(COVARS))})
            rows.append(row)
t10 = pd.DataFrame(rows)
t10.to_csv(C.TABLE_DIR / "T10_clinical_timing_associations.csv", index=False, encoding="utf-8-sig")
for _, r in t10.iterrows():
    if pd.isna(r.get("partial_rho", np.nan)):
        say(f"  {r.subset}: {r.imu_outcome} vs {r.clinical_score}: n={r.n} (too few for an estimate)")
    else:
        say(f"  {r.subset}: {r.imu_outcome} vs {r.clinical_score}: n={r.n}; partial rho {r.partial_rho:.2f} "
            f"(95% CI {r.ci_low:.2f} to {r.ci_high:.2f}).")
say("  Reading guide: compare the 'same day' and 'within 30 days' rows with 'all PD'. A similar rho supports the main "
    "result; a much weaker rho (or a very small n) means the same-day subset cannot confirm it.  Small subsets give wide intervals.\n")

# ------------------------------------------------------------------ B. manually aligned recordings
say("B. AGREEMENT WITH AND WITHOUT MANUALLY ALIGNED RECORDINGS")
pairs = [(f"{SITE}_mean_stride_time_s_sp", "stride_time_s_sp", "Stride time (s)"),
         (f"{SITE}_cadence_spm_sp", "cadence_spm_sp", "Cadence (steps/min)")]
rows = []
present = [p for p in MANUAL_ALIGN_IDS if p in set(ds.participant_id)]
say(f"  Listed manually aligned participants present in the analysis file: {present}")
for est, ref, lab in pairs:
    if est not in ds.columns or ref not in ds.columns:
        continue
    base = ds[["participant_id", "group", est, ref]].dropna()
    for sname, d in (("all participants with both measures", base),
                     ("excluding manually aligned", base[~base.participant_id.isin(MANUAL_ALIGN_IDS)])):
        diff = (d[est] - d[ref]).to_numpy(float)
        if len(diff) < 8:
            continue
        bias, sd = diff.mean(), diff.std(ddof=1)
        bc = boot_ci(lambda idx: [diff[idx].mean(), np.abs(diff[idx]).mean()], len(diff))
        rows.append({"measure": lab, "subset": sname, "n": len(d), "bias_imu_minus_walkway": bias,
                     "bias_ci_low": bc[0][0] if bc else np.nan, "bias_ci_high": bc[1][0] if bc else np.nan,
                     "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd, "mae": np.abs(diff).mean(),
                     "pearson_r": stats.pearsonr(d[est], d[ref])[0]})
        say(f"  {lab}, {sname}: n={len(d)}; bias {bias:.3f}, limits of agreement {bias - 1.96 * sd:.3f} to "
            f"{bias + 1.96 * sd:.3f}, MAE {np.abs(diff).mean():.3f}, r {stats.pearsonr(d[est], d[ref])[0]:.3f}.")
    # the manually aligned participants on their own (descriptive only)
    own = base[base.participant_id.isin(MANUAL_ALIGN_IDS)]
    for _, r in own.iterrows():
        say(f"     {r.participant_id}: {lab} sensor {r[est]:.3f} vs walkway {r[ref]:.3f} (difference {r[est] - r[ref]:+.3f})")
pd.DataFrame(rows).to_csv(C.TABLE_DIR / "T11_agreement_excluding_manual_alignment.csv", index=False, encoding="utf-8-sig")
say("  Reading guide: if the estimates barely change, the manual alignment does not affect the reported agreement.")

(C.TABLE_DIR / "additional_checks_3b_summary.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
print(f"\nSaved to {C.TABLE_DIR}")