"""STEP 6 - checks that the manuscript needs, all from the participant-level CSV and earlier tables.
  A  exact-match walkway sensitivity (self-paced only)
  B  proportional bias (stride time, cadence, estimated speed)
  C  item 3.10 specificity, repeated with 20,000 bootstrap resamples and its own seed
  D  speed-model performance by sex, age and site
  E  race and walking duration, for the participant table
Needs step1, step3, step4b and pairing_check.csv. All analyses are exploratory.
No hurried-pace sensor-versus-walkway comparison is made here.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats
import common as C

C.parse_args("Manuscript checks")
SEED, B_SPEC = 20261208, 20000
COV = ["age_years", "sex_male", "site_va"]
RMS, P99 = "shank_mean_gyr_rms_sp", "shank_mean_gyr_p99_sp"
ITEM, SUM = "updrs3_gait_item_3_10", "updrs3_gait_posture_sum"
T = C.TABLE_DIR
read = lambda n: pd.read_csv(T / n, encoding="utf-8-sig")
save = lambda df, n: df.to_csv(T / n, index=False, encoding="utf-8-sig")

ds = pd.read_csv(C.DATASET_CSV, encoding="utf-8-sig")
ds["site_va"] = ds.site.isin(["WPD", "WHC"]).astype(int)
ds["is_pd"] = (ds.group == "PD").astype(int)

pc_path = next((p for p in (T / "pairing_check.csv", C.WORK_DIR / "pairing_check.csv") if p.exists()), None)
if pc_path is None:
    raise SystemExit("pairing_check.csv not found: run check_walkway_pairing.py first")
pc = pd.read_csv(pc_path, encoding="utf-8-sig")
nonexact = set(pc.loc[(pc.task == "SelfPace") & (pc.plain_match.astype(str) != "True"), "participant_id"])


def partial_rho(a: np.ndarray) -> float:
    """a columns: x, y, covariates. Spearman partial correlation (rank, residualise, correlate)."""
    R = stats.rankdata(a, axis=0)
    D = np.column_stack([np.ones(len(R)), R[:, 2:]])
    res = R[:, :2] - D @ np.linalg.lstsq(D, R[:, :2], rcond=None)[0]
    return float(np.corrcoef(res[:, 0], res[:, 1])[0, 1])


def prho(d, x, y, cov):
    s = d[[x, y] + cov].dropna()
    r = partial_rho(s.to_numpy(float))
    dof = len(s) - 2 - len(cov)
    return len(s), r, float(2 * stats.t.sf(abs(r * np.sqrt(dof / (1 - r * r))), dof))


def icc21(a, b):
    X = np.column_stack([a, b]).astype(float); n, k = X.shape; gm = X.mean()
    rm, cm = X.mean(1), X.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1); msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    mse = ((X - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def agree(est, ref):
    d = est - ref
    m = (est + ref) / 2
    lr = stats.linregress(m, d)
    return {"n": len(d), "bias": d.mean(), "loa_low": d.mean() - 1.96 * d.std(ddof=1),
            "loa_high": d.mean() + 1.96 * d.std(ddof=1), "mae": np.abs(d).mean(),
            "pearson_r": np.corrcoef(est, ref)[0, 1], "icc21": icc21(est, ref),
            "pct_within_5pct": 100 * np.mean(np.abs(d / ref) <= 0.05),
            "prop_slope": lr.slope, "prop_p": lr.pvalue}


# ---------------------------------------------------------------- speed model (same as step4b)
feat = read("T14_shank_speed_features.csv")
d = ds.merge(feat, on="participant_id", how="left")
d["leg_rom_over_T"] = 0.53 * (d.height_cm / 100.0) * 100 * d.rom_rad / d.stride_time_pp_s
need = ["velocity_cm_s_sp", RMS, "shank_cadence_spm_sp", "height_cm", "leg_rom_over_T"]
cal = d.dropna(subset=need).reset_index(drop=True)


def cv_m1(c):
    X = np.column_stack([np.ones(len(c)), c.leg_rom_over_T.to_numpy(float)])
    y = c.velocity_cm_s_sp.to_numpy(float)
    P = np.zeros((20, len(y)))
    for r in range(20):
        idx = np.random.default_rng(20261115 + r).permutation(len(y))
        for f in np.array_split(idx, 10):
            tr = np.setdiff1d(idx, f)
            P[r, f] = X[f] @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
    return P.mean(0), y, np.linalg.lstsq(X, y, rcond=None)[0]


pred, y, coef = cv_m1(cal)
v = read("T15_shank_speed_validation.csv")
ref_mae = float(v[v.model.str.startswith("M1") & (v.subset == "all")].MAE_cm_s.iloc[0])
if abs(np.abs(pred - y).mean() - ref_mae) > 0.01:
    raise SystemExit("Speed model does not reproduce T15 - rerun step4b with --recompute")
save(pd.DataFrame([{"intercept": coef[0], "slope": coef[1], "n": len(cal),
                    "n_pd": int(cal.is_pd.sum()), "n_control": int((1 - cal.is_pd).sum())}]),
     "T28_speed_model_coefficients.csv")

# ---------------------------------------------------------------- A  exact-match sensitivity
rows = []
WALK = ["velocity_cm_s_sp", "stride_time_s_sp", "cadence_spm_sp", "stride_length_norm_sp", "mean_egvi_sp"]
for label, drop in (("All retained rows", set()), ("Exact-match rows only", nonexact)):
    e = ds.copy()
    e.loc[e.participant_id.isin(drop), WALK] = np.nan
    for name, est, ref in (("Stride time agreement (s)", "shank_mean_stride_time_s_sp", "stride_time_s_sp"),
                           ("Cadence agreement (steps/min)", "shank_cadence_spm_sp", "cadence_spm_sp")):
        s = e[[est, ref]].dropna(); a = agree(s[est].to_numpy(float), s[ref].to_numpy(float))
        rows.append({"analysis": name, "rows": label, "n": a["n"], "estimate": a["bias"],
                     "low": a["loa_low"], "high": a["loa_high"], "kind": "bias, limits of agreement"})
    pdd = e[e.is_pd == 1]
    for name, x in (("Walking speed", "velocity_cm_s_sp"), ("Stride length / height", "stride_length_norm_sp"),
                    ("eGVI", "mean_egvi_sp")):
        n, r, p = prho(pdd, x, ITEM, COV)
        rows.append({"analysis": f"{name} vs item 3.10", "rows": label, "n": n, "estimate": r, "low": np.nan,
                     "high": np.nan, "kind": "partial rho"})
    s = pdd[[RMS, ITEM, "velocity_cm_s_sp"] + COV].dropna()
    for name, cols in (("RMS vs item 3.10, speed not in model", COV),
                       ("RMS vs item 3.10, speed in model", COV + ["velocity_cm_s_sp"])):
        n, r, p = prho(s, RMS, ITEM, cols)
        rows.append({"analysis": name, "rows": label, "n": n, "estimate": r, "low": np.nan, "high": np.nan,
                     "kind": "partial rho"})
    c = cal[~cal.participant_id.isin(drop)].reset_index(drop=True)
    pr, yy, _ = cv_m1(c); a = agree(pr, yy)
    rows.append({"analysis": "Estimated speed agreement (cm/s)", "rows": label, "n": a["n"], "estimate": a["bias"],
                 "low": a["loa_low"], "high": a["loa_high"], "kind": "bias, limits of agreement"})
save(pd.DataFrame(rows), "T24_exact_match_sensitivity.csv")

# ---------------------------------------------------------------- B  proportional bias
rows = []
s = ds[["shank_mean_stride_time_s_sp", "stride_time_s_sp"]].dropna()
rows.append({"measure": "Stride time (s)", **agree(s.iloc[:, 0].to_numpy(float), s.iloc[:, 1].to_numpy(float))})
s = ds[["shank_cadence_spm_sp", "cadence_spm_sp"]].dropna()
rows.append({"measure": "Cadence (steps/min)", **agree(s.iloc[:, 0].to_numpy(float), s.iloc[:, 1].to_numpy(float))})
rows.append({"measure": "Estimated speed (cm/s)", **agree(pred, y)})
save(pd.DataFrame(rows), "T25_proportional_bias.csv")

# ---------------------------------------------------------------- D  speed model by subgroup
age_cut = float(np.median(cal.age_years))
groups = {"Male": cal.sex_male == 1, "Female": cal.sex_male == 0,
          f"Age below {age_cut:.0f} years": cal.age_years < age_cut,
          f"Age {age_cut:.0f} years or more": cal.age_years >= age_cut,
          "Johns Hopkins": cal.site_va == 0, "VA Seattle": cal.site_va == 1}
save(pd.DataFrame([{"subgroup": k, **agree(pred[m.to_numpy()], y[m.to_numpy()])} for k, m in groups.items()]),
     "T26_speed_model_subgroups.csv")

# ---------------------------------------------------------------- C  specificity
ds["updrs3_nongait"] = ds.updrs3_total - ds[ITEM]
rng = np.random.default_rng(SEED)
rows = []
for x, xl in ((RMS, "RMS"), (P99, "Peak (p99)")):
    for other, ol in (("updrs3_total", "Part III total"), ("updrs3_nongait", "Part III total without item 3.10")):
        s = ds[ds.is_pd == 1][[x, ITEM, other] + COV].dropna().to_numpy(float)
        a1, a2 = s[:, [0, 1, 3, 4, 5]], s[:, [0, 2, 3, 4, 5]]
        r1, r2 = partial_rho(a1), partial_rho(a2)
        n = len(s); bs = np.empty(B_SPEC)
        for b in range(B_SPEC):
            i = rng.integers(0, n, n)
            bs[b] = abs(partial_rho(a1[i])) - abs(partial_rho(a2[i]))
        rows.append({"feature": xl, "comparison": ol, "n": n, "rho_item": r1, "rho_other": r2,
                     "abs_difference": abs(r1) - abs(r2), "ci_low": np.percentile(bs, 2.5),
                     "ci_high": np.percentile(bs, 97.5), "n_boot": B_SPEC, "seed": SEED})
save(pd.DataFrame(rows), "T27_specificity_20000.csv")

# ---------------------------------------------------------------- E  race, walking duration
race = ds.get("clin_Race", pd.Series(index=ds.index, dtype=object)).astype(str).str.strip().str.lower()
cat = np.select([race.eq("white"), race.isin(["black", "african american", "black or african american", "black/african american"]),
                 race.eq("asian"), race.isin(["", "nan", "-", "n/a", "na", "none", "unknown", "not reported"])], ["White", "Black or African American", "Asian", "Not recorded"],
                "More than one or other")
rows = [{"item": f"race: {k}", "PD": int(((cat == k) & (ds.is_pd == 1)).sum()),
         "Control": int(((cat == k) & (ds.is_pd == 0)).sum())}
        for k in ["White", "Black or African American", "Asian", "More than one or other", "Not recorded"]]
for label, q in (("walking seconds median", 50), ("walking seconds 25th", 25), ("walking seconds 75th", 75)):
    rows.append({"item": label, **{g: float(np.nanpercentile(ds.loc[ds.group == g, "shank_walk_seconds_sp"], q))
                                   for g in ("PD", "Control")}})
for label, col in (("sensor features", "shank_mean_gyr_rms_sp"), ("walkway self-paced", "velocity_cm_s_sp")):
    rows.append({"item": label, **{g: int(ds.loc[ds.group == g, col].notna().sum()) for g in ("PD", "Control")}})
rows.append({"item": "deep brain stimulation", "PD": int(ds.loc[ds.is_pd == 1, "clin_DBS"].astype(str).str.strip().str.lower().eq("yes").sum()), "Control": 0})
for s_ in ("NLS", "HC", "WPD", "WHC"):
    rows.append({"item": f"site {s_}", "PD": int(((ds.site == s_) & (ds.is_pd == 1)).sum()),
                 "Control": int(((ds.site == s_) & (ds.is_pd == 0)).sum())})
save(pd.DataFrame(rows), "T29_sample_description.csv")
print("step6 finished: T24-T29 written to", T)
