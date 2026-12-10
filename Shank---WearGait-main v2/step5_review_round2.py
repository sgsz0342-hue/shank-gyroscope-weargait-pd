"""STEP 5 - remaining supervisor requests (round 2), all from the participant-level CSV + the clinical CSVs.
  A  single-shank analyses (left, right, random side, more affected side) - group comparison, clinical associations, agreement
  B  agreement against a +/-5% limit (chosen on review, after the main results) (stride time, cadence)
  C  medication timing (hours since last dose) as covariate; DBS excluded for the clinical associations
  D  control-group sensitivity (controls with item 3.10 >= 2 removed; 1:1 age-matched subset)
  E  proportional-odds (ordinal logistic) model for item 3.10; Hoehn & Yahr partial p-values
Run:  python step5_review_round2.py [--data-root "<folder with the V1 clinical CSVs>"] [--pd-clinical X --control-clinical Y]
Outputs: outputs/tables/T19..T23, step5_summary.txt.   All analyses are exploratory.
"""
from __future__ import annotations
import re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import common as C
warnings.filterwarnings("ignore")
SEED = 20261115
SUMMARY = []
def say(s=""): print(s); SUMMARY.append(s)
def _extra(p):
    p.add_argument("--pd-clinical", type=Path, default=None); p.add_argument("--control-clinical", type=Path, default=None)
args = C.parse_args("Supervisor round-2 analyses", _extra)
ds = pd.read_csv(C.DATASET_CSV)
ds["is_pd"] = (ds.group == "PD").astype(int); ds["site_va"] = ds.site.isin(["WPD", "WHC"]).astype(int)
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.3f}".format)
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------- helpers
def ols_pd(d, y, xs):
    X = np.column_stack([np.ones(len(d))] + [d[x] for x in xs]).astype(float); yy = d[y].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, yy, rcond=None); r = yy - X @ b; dof = len(yy) - X.shape[1]
    se = np.sqrt(np.diag(r @ r / dof * np.linalg.inv(X.T @ X))); t = stats.t.ppf(.975, dof)
    return b[1], b[1] - t * se[1], b[1] + t * se[1], 2 * stats.t.sf(abs(b[1] / se[1]), dof), len(yy)
def prank(d, x, y, cov):
    r = d[[x, y] + cov].dropna().rank()
    if len(r) < 10: return np.nan, np.nan, len(r)
    Z = np.column_stack([np.ones(len(r))] + [r[c] for c in cov]); res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    rho = np.corrcoef(res(r[x].to_numpy(float)), res(r[y].to_numpy(float)))[0, 1]; dof = len(r) - 2 - len(cov)
    return rho, 2 * stats.t.sf(abs(rho * np.sqrt(dof / (1 - rho ** 2))), dof), len(r)
def rows_group(d, y, label, extra):
    s = d[["is_pd", "age_years", "sex_male", y]].dropna()
    if (s.is_pd == 1).sum() < 8 or (s.is_pd == 0).sum() < 8: return None
    b, lo, hi, p, n = ols_pd(s, y, ["is_pd", "age_years", "sex_male"])
    return {**extra, "outcome": label, "n_pd": int((s.is_pd == 1).sum()), "n_control": int((s.is_pd == 0).sum()), "diff_pd_minus_control": b, "ci_low": lo, "ci_high": hi, "p": p}

# ----------------------------------------------------------------- clinical (lateralised sub-items, dosing time)
def read_clin(path):
    d = pd.read_csv(path, header=1); d["participant_id"] = d["Subject ID"].astype(str).map(C.clean_id); return d
root = None
def find(fname, given):
    global root
    if given: return given
    root = root or C.find_data_root(None); return C.find_named_file(root, fname)
pdc = read_clin(find(C.PD_CLINICAL_FILENAME, args.pd_clinical))
num = lambda s: pd.to_numeric(s, errors="coerce")
R_ITEMS = ["3-3-RUE", "3-3-RLE", "3-4-R", "3-5-R", "3-6-R", "3-7-R", "3-8-R", "3-15-R", "3-16-R", "3-17-RUE", "3-17-RLE"]
L_ITEMS = [i.replace("R", "L").replace("-LLE", "-LLE") if False else i for i in []]
Lmap = {"3-3-RUE": "3-3-LUE", "3-3-RLE": "3-3-LLE", "3-4-R": "3-4-L", "3-5-R": "3-5-L", "3-6-R": "3-6-L", "3-7-R": "3-7-L", "3-8-R": "3-8-L",
        "3-15-R": "3-15-L", "3-16-R": "3-16-L", "3-17-RUE": "3-17-LUE", "3-17-RLE": "3-17-LLE"}
col = lambda k: "MDSUPDRS_" + k
rs = pd.concat([num(pdc[col(i)]) for i in R_ITEMS], axis=1); ls = pd.concat([num(pdc[col(Lmap[i])]) for i in R_ITEMS], axis=1)
# compare only items answered on BOTH sides, and need at least 9 such pairs
both = rs.notna().to_numpy() & ls.notna().to_numpy()
ok = pd.Series(both.sum(axis=1) >= 9, index=pdc.index)
pdc["R_score"] = pd.Series(np.where(both, rs.to_numpy(), 0).sum(axis=1), index=pdc.index).where(ok)
pdc["L_score"] = pd.Series(np.where(both, ls.to_numpy(), 0).sum(axis=1), index=pdc.index).where(ok)
pdc["affected_side"] = np.where(~ok | (pdc.R_score == pdc.L_score), "", np.where(pdc.R_score > pdc.L_score, "R", "L"))
ds = ds.merge(pdc[["participant_id", "R_score", "L_score", "affected_side", "Time of research session", "Time of last medication dose"]], on="participant_id", how="left")
def tmin(x):
    m = re.search(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*([AP]M)", str(x), re.I)
    if not m: return np.nan
    h = int(m.group(1)) % 12 + (12 if m.group(3).upper() == "PM" else 0); return h * 60 + int(m.group(2))
ds["hours_since_dose"] = ((ds["Time of research session"].map(tmin) - ds["Time of last medication dose"].map(tmin)) / 60.0)
ds.loc[(ds.hours_since_dose < 0) | (ds.hours_since_dose > 24), "hours_since_dose"] = np.nan
say(f"PD with a determinable more-affected side: {int((ds.affected_side.isin(['L','R'])).sum())} (L {int((ds.affected_side=='L').sum())}, R {int((ds.affected_side=='R').sum())}); "
    f"hours since last dose available for {int(ds.loc[ds.is_pd==1,'hours_since_dose'].notna().sum())} PD (median {ds.loc[ds.is_pd==1,'hours_since_dose'].median():.1f} h)")

_h = ds.loc[ds.is_pd == 1, "hours_since_dose"]
pd.DataFrame([{"affected_side_rule": "paired_items", "n_affected_side": int(ds.affected_side.isin(["L", "R"]).sum()),
               "n_hours_since_dose": int(_h.notna().sum()), "median_hours_since_dose": float(_h.median())}]
             ).to_csv(C.TABLE_DIR / "T19d_step5_counts.csv", index=False, encoding="utf-8-sig")

# ----------------------------------------------------------------- A  single-shank
FEATS = {"gyr_rms": "RMS angular velocity", "gyr_p99": "Peak angular velocity p99", "stride_time_s": "Stride time", "stride_regularity": "Stride regularity"}
def sidecol(f, s): return f"shank_{s}_{f}_sp"
rand_side = pd.Series(rng.choice(["L", "R"], len(ds)), index=ds.index)
ds["random_side"] = rand_side
for f in FEATS:
    for nm, sel in (("random", ds.random_side), ("affected", ds.affected_side.where(ds.is_pd == 1, ds.random_side))):
        ds[f"{nm}_{f}"] = [ds.loc[i, sidecol(f, s)] if s in ("L", "R") else np.nan for i, s in sel.items()]
    ds[f"mean_{f}"] = ds[[sidecol(f, "L"), sidecol(f, "R")]].mean(axis=1)
G, A, AG = [], [], []
VARIANTS = {"Both averaged (main)": "mean_", "Left only": None, "Right only": None, "Random side": "random_", "More affected side (PD) / random side (controls)": "affected_"}
for vname, pref in VARIANTS.items():
    for f, lab in FEATS.items():
        c = {"Left only": sidecol(f, "L"), "Right only": sidecol(f, "R")}.get(vname, f"{pref}{f}" if pref else None)
        g = rows_group(ds, c, lab, {"variant": vname}); G += [g] if g else []
        pdd = ds[ds.is_pd == 1]
        for sc in ("updrs3_gait_item_3_10", "hoehn_yahr"):
            rho, p, n = prank(pdd, c, sc, ["age_years", "sex_male", "site_va"])
            A.append({"variant": vname, "feature": lab, "score": sc, "n": n, "partial_rho": rho, "p": p})
    # agreement of stride time against walkway
    c = {"Left only": sidecol("stride_time_s", "L"), "Right only": sidecol("stride_time_s", "R")}.get(vname, f"{pref}stride_time_s" if pref else None)
    s = ds[[c, "stride_time_s_sp"]].dropna(); dd = s[c] - s["stride_time_s_sp"]
    AG.append({"variant": vname, "n": len(s), "bias_s": dd.mean(), "loa_low": dd.mean() - 1.96 * dd.std(ddof=1), "loa_high": dd.mean() + 1.96 * dd.std(ddof=1),
               "MAE_s": dd.abs().mean(), "pct_within_5pct": 100 * np.mean(np.abs(dd) / s["stride_time_s_sp"] <= 0.05)})
TG, TA, TAG = pd.DataFrame(G), pd.DataFrame(A), pd.DataFrame(AG)
out = C.TABLE_DIR
TG.to_csv(out / "T19a_single_shank_group.csv", index=False, encoding="utf-8-sig"); TA.to_csv(out / "T19b_single_shank_clinical.csv", index=False, encoding="utf-8-sig")
TAG.to_csv(out / "T19c_single_shank_agreement.csv", index=False, encoding="utf-8-sig")
say("\nA. single-shank group differences (PD minus controls, adj age & sex):"); say(TG.to_string(index=False))
say("\nA. single-shank partial rho (age, sex, site):"); say(TA.to_string(index=False)); say("\nA. single-shank stride-time agreement:"); say(TAG.to_string(index=False))

# ----------------------------------------------------------------- B  agreement against a +/-5% limit
rows = []
for lab, e, r in (("Stride time", "shank_mean_stride_time_s_sp", "stride_time_s_sp"), ("Cadence", "shank_cadence_spm_sp", "cadence_spm_sp")):
    s = ds[[e, r, "is_pd"]].dropna(); pct = 100 * (s[e] - s[r]) / s[r]
    for g, m in (("All", np.ones(len(s), bool)), ("PD", s.is_pd.to_numpy() == 1), ("Control", s.is_pd.to_numpy() == 0)):
        x = pct[m]; rows.append({"measure": lab, "subset": g, "n": int(m.sum()), "mean_pct_error": x.mean(), "loa_low_pct": x.mean() - 1.96 * x.std(ddof=1),
                                 "loa_high_pct": x.mean() + 1.96 * x.std(ddof=1), "pct_within_5pct": 100 * np.mean(np.abs(x) <= 5), "max_abs_pct_error": np.abs(x).max()})
TB = pd.DataFrame(rows); TB.to_csv(out / "T20_agreement_percent_limits.csv", index=False, encoding="utf-8-sig")
say("\nB. agreement in percent (+/-5% limit, chosen on review):"); say(TB.to_string(index=False))

# ----------------------------------------------------------------- C  medication timing and DBS
pdd = ds[ds.is_pd == 1].copy(); pdd["dbs_yes"] = pdd.clin_DBS.astype(str).str.strip().str.lower().eq("yes")
rows = []
for xv, xl in (("shank_mean_gyr_rms_sp", "RMS"), ("shank_mean_gyr_p99_sp", "Peak p99")):
    for sc in ("updrs3_gait_item_3_10", "updrs3_gait_posture_sum", "hoehn_yahr"):
        for lab, d, cov in (("Main model (age, sex, site)", pdd, ["age_years", "sex_male", "site_va"]),
                            ("+ hours since last dose", pdd, ["age_years", "sex_male", "site_va", "hours_since_dose"]),
                            ("Same participants, main model", pdd.dropna(subset=["hours_since_dose"]), ["age_years", "sex_male", "site_va"]),
                            ("Excluding DBS", pdd[~pdd.dbs_yes], ["age_years", "sex_male", "site_va"])):
            rho, p, n = prank(d, xv, sc, cov); rows.append({"feature": xl, "score": sc, "model": lab, "n": n, "partial_rho": rho, "p": p})
TC = pd.DataFrame(rows); TC.to_csv(out / "T21_medication_DBS_clinical.csv", index=False, encoding="utf-8-sig")
say("\nC. medication timing / DBS exclusion:"); say(TC.to_string(index=False))
rows = []
for y in ("shank_mean_gyr_rms_sp", "shank_mean_gyr_p99_sp"):
    d = ds[~((ds.is_pd == 1) & ds.clin_DBS.astype(str).str.strip().str.lower().eq("yes"))]
    g = rows_group(d, y, y, {"subset": "Excluding DBS"}); rows += [g] if g else []
say(pd.DataFrame(rows).to_string(index=False))

# ----------------------------------------------------------------- D  control-group sensitivity
rows = []
ctr_bad = (ds.is_pd == 0) & (ds.updrs3_gait_item_3_10 >= 2)
subsets = {"All participants": ds, "Controls with item 3.10 >= 2 removed": ds[~ctr_bad]}
pdi, cti = ds[ds.is_pd == 1].index.tolist(), ds[ds.is_pd == 0].index.tolist(); used, keep = set(), []
for i in sorted(pdi, key=lambda i: ds.loc[i, "age_years"]):
    cand = [(abs(ds.loc[j, "age_years"] - ds.loc[i, "age_years"]), j) for j in cti if j not in used and ds.loc[j, "sex_male"] == ds.loc[i, "sex_male"]]
    cand = [c for c in cand if c[0] <= 3]
    if cand: j = min(cand)[1]; used.add(j); keep += [i, j]
subsets["1:1 age- and sex-matched (caliper 3 y)"] = ds.loc[keep]
for nm, d in subsets.items():
    for y, lab in (("shank_mean_gyr_rms_sp", "RMS"), ("shank_mean_gyr_p99_sp", "Peak p99"), ("shank_mean_stride_time_s_sp", "Stride time")):
        g = rows_group(d, y, lab, {"subset": nm}); rows += [g] if g else []
    a, b = d[d.is_pd == 1].age_years, d[d.is_pd == 0].age_years
    rows.append({"subset": nm, "outcome": "(age, PD vs controls, mean)", "n_pd": len(a), "n_control": len(b), "diff_pd_minus_control": a.mean() - b.mean()})
TD = pd.DataFrame(rows); TD.to_csv(out / "T22_control_sensitivity.csv", index=False, encoding="utf-8-sig")
say("\nD. control-group sensitivity:"); say(TD.to_string(index=False))

# ----------------------------------------------------------------- E  ordinal model + H&Y p-values
from statsmodels.miscmodels.ordinal_model import OrderedModel
rows = []
for xv, xl in (("shank_mean_gyr_rms_sp", "RMS"), ("shank_mean_gyr_p99_sp", "Peak p99")):
    d = pdd[[xv, "updrs3_gait_item_3_10", "age_years", "sex_male", "site_va"]].dropna().copy()
    d["z"] = (d[xv] - d[xv].mean()) / d[xv].std(); d["y"] = d.updrs3_gait_item_3_10.clip(upper=3).astype(int)
    m = OrderedModel(d["y"], d[["z", "age_years", "sex_male", "site_va"]], distr="logit").fit(method="bfgs", disp=False)
    b, se = m.params["z"], m.bse["z"]
    rows.append({"feature": xl, "n": len(d), "OR_per_SD": np.exp(b), "ci_low": np.exp(b - 1.96 * se), "ci_high": np.exp(b + 1.96 * se), "p": m.pvalues["z"],
                 "note": "item 3.10 categories 3 and 4 merged (n=2)"})
TE = pd.DataFrame(rows); TE.to_csv(out / "T23_ordinal_model_item310.csv", index=False, encoding="utf-8-sig")
say("\nE. proportional-odds model, item 3.10 on amplitude (OR for a 1-SD LOWER... see sign: OR<1 = higher amplitude, lower odds of worse gait):"); say(TE.to_string(index=False))
for xv in ("shank_mean_gyr_rms_sp", "shank_mean_gyr_p99_sp"):
    rho, p, n = prank(pdd, xv, "hoehn_yahr", ["age_years", "sex_male", "site_va"]); say(f"Hoehn & Yahr partial rho {xv}: {rho:.3f}, p={p:.4f}, n={n}")
(C.OUT_DIR / "step5_summary.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
