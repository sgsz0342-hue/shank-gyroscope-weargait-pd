"""STEP 7 - optional extra checks, all from the participant-level CSV and earlier tables (no raw data needed).
  A  confidence intervals for the 95% limits of agreement           -> T30_limits_of_agreement_CI.csv
  B  bootstrap confidence intervals for the Table 4 partial rho     -> T31_partial_rho_bootstrap_CI.csv
  C  agreement by walkway-speed tertile and by item 3.10 group      -> T32_agreement_by_speed_and_severity.csv
  D  likelihood-ratio tests: amplitude and walking speed, item 3.10 -> T33_likelihood_ratio_amplitude_speed.csv
Needs step1 and step3. Run after the main pipeline:   python step7_extra_checks.py
Options:  --n-boot 5000   (bootstrap resamples, parts A and B)
All analyses are exploratory and were added after the main results were seen.
"""
from __future__ import annotations
import warnings
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel
import common as C

warnings.filterwarnings("ignore")


def _extra(p):
    p.add_argument("--n-boot", type=int, default=5000, help="bootstrap resamples (default 5000)")


args = C.parse_args("Optional extra checks", _extra)
B = max(500, int(args.n_boot))
SEED = 20261213
rng = np.random.default_rng(SEED)
T = C.TABLE_DIR
read = lambda n: pd.read_csv(T / n, encoding="utf-8-sig")
save = lambda df, n: df.to_csv(T / n, index=False, encoding="utf-8-sig")

ds = pd.read_csv(C.DATASET_CSV, encoding="utf-8-sig")
ds["site_va"] = ds.site.isin(["WPD", "WHC"]).astype(int)
PD = ds[ds.group == "PD"].copy()
COV = ["age_years", "sex_male", "site_va"]


# ------------------------------------------------------------------ A  limits of agreement with CIs
def loa_ci(diff: np.ndarray) -> dict:
    """Bland-Altman (1986, 1999) approximate CI of each limit: limit +/- t(n-1) * SE, with
    SE = SD * sqrt(1/n + 1.96^2 / (2 (n-1))).  Also a percentile bootstrap of the same limits."""
    diff = np.asarray(diff, float); n = len(diff)
    bias, sd = diff.mean(), diff.std(ddof=1)
    return _loa_from_summary(n, bias, sd, diff)


def _loa_from_summary(n, bias, sd, diff=None) -> dict:
    t = stats.t.ppf(0.975, n - 1)
    se_loa = sd * np.sqrt(1 / n + 1.96 ** 2 / (2 * (n - 1)))
    se_bias = sd / np.sqrt(n)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    out = {"n": n, "bias": bias, "bias_ci_low": bias - t * se_bias, "bias_ci_high": bias + t * se_bias,
           "loa_low": lo, "loa_low_ci_low": lo - t * se_loa, "loa_low_ci_high": lo + t * se_loa,
           "loa_high": hi, "loa_high_ci_low": hi - t * se_loa, "loa_high_ci_high": hi + t * se_loa}
    if diff is not None:
        idx = rng.integers(0, n, (B, n)); s = diff[idx]
        m, sdb = s.mean(1), s.std(1, ddof=1)
        for nm, v in (("loa_low", m - 1.96 * sdb), ("loa_high", m + 1.96 * sdb)):
            out[nm + "_boot_low"], out[nm + "_boot_high"] = np.percentile(v, [2.5, 97.5])
    return out


rows = []
specs = [("Stride time (s), both shanks averaged", "shank_mean_stride_time_s_sp", "stride_time_s_sp"),
         ("Stride time (s), left shank", "shank_L_stride_time_s_sp", "stride_time_s_sp"),
         ("Stride time (s), right shank", "shank_R_stride_time_s_sp", "stride_time_s_sp"),
         ("Cadence (steps/min), both shanks averaged", "shank_cadence_spm_sp", "cadence_spm_sp")]
for lab, est, ref in specs:
    d = ds[[est, ref]].dropna()
    rows.append({"measure": lab, "source": "participant-level data", **loa_ci((d[est] - d[ref]).to_numpy())})
t25 = read("T25_proportional_bias.csv")
r = t25[t25.measure.str.startswith("Estimated speed")].iloc[0]
sd = (r.loa_high - r.loa_low) / (2 * 1.96)
rows.append({"measure": "Estimated speed (cm/s), out of fold", "source": "T25 summary (no bootstrap)",
             **_loa_from_summary(int(r.n), r.bias, sd)})
TA = pd.DataFrame(rows); save(TA, "T30_limits_of_agreement_CI.csv")
print("\nA. limits of agreement with 95% CIs")
print(TA.round(4).to_string(index=False))

# ------------------------------------------------------------------ B  bootstrap CIs, Table 4 partial rho
def partial_rho(a: np.ndarray) -> float:
    """a columns: x, y, covariates. Spearman partial correlation (rank, residualise, correlate)."""
    R = stats.rankdata(a, axis=0)
    D = np.column_stack([np.ones(len(R)), R[:, 2:]])
    res = R[:, :2] - D @ np.linalg.lstsq(D, R[:, :2], rcond=None)[0]
    return float(np.corrcoef(res[:, 0], res[:, 1])[0, 1])


t3 = read("T3_PD_clinical_associations.csv")
rows = []
for _, r in t3.iterrows():
    s = PD[[r.variable, r.score_var] + COV].dropna().to_numpy(float)
    n = len(s); est = partial_rho(s)
    boot = []
    for _ in range(B):
        b = s[rng.integers(0, n, n)]
        if len(np.unique(b[:, 0])) < 3 or len(np.unique(b[:, 1])) < 3:
            continue
        v = partial_rho(b)
        if np.isfinite(v):
            boot.append(v)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rows.append({"outcome": r.outcome, "clinical_score": r.clinical_score, "n": n, "partial_rho": est,
                 "ci_low": lo, "ci_high": hi, "n_valid_resamples": len(boot),
                 "partial_rho_in_T3": r.partial_rho_adj, "q_fdr": r.partial_p_fdr})
TB = pd.DataFrame(rows); save(TB, "T31_partial_rho_bootstrap_CI.csv")
print("\nB. partial rho with bootstrap 95% CI (max |difference| from T3: "
      f"{(TB.partial_rho - TB.partial_rho_in_T3).abs().max():.1e})")
print(TB.round(3).to_string(index=False))

# ------------------------------------------------------------------ C  agreement by speed tertile and severity
rows = []
base = ds[["participant_id", "group", "velocity_cm_s_sp", "updrs3_gait_item_3_10"]].copy()
pairs = {"Stride time (s)": ("shank_mean_stride_time_s_sp", "stride_time_s_sp"),
         "Cadence (steps/min)": ("shank_cadence_spm_sp", "cadence_spm_sp")}
for lab, (est, ref) in pairs.items():
    d = ds[["group", "velocity_cm_s_sp", "updrs3_gait_item_3_10", est, ref]].dropna(subset=[est, ref]).copy()
    d["diff"] = d[est] - d[ref]
    d["speed_tertile"] = pd.qcut(d.velocity_cm_s_sp, 3, labels=["slowest third", "middle third", "fastest third"])
    sev = d[d.group == "PD"].copy(); sev["sev"] = pd.cut(sev.updrs3_gait_item_3_10, [-1, 0, 1, 10], labels=["item 3.10 = 0", "item 3.10 = 1", "item 3.10 >= 2"])
    for strat, col, data in (("walkway speed (all)", "speed_tertile", d), ("gait severity (PD only)", "sev", sev)):
        for lev, g in data.dropna(subset=[col]).groupby(col, observed=True):
            if len(g) < 5:
                continue
            c = _loa_from_summary(len(g), g["diff"].mean(), g["diff"].std(ddof=1))
            rows.append({"measure": lab, "stratum": strat, "level": str(lev), "n": len(g), "bias": c["bias"],
                         "bias_ci_low": c["bias_ci_low"], "bias_ci_high": c["bias_ci_high"],
                         "sd_of_differences": g["diff"].std(ddof=1), "loa_low": c["loa_low"], "loa_high": c["loa_high"],
                         "mae": g["diff"].abs().mean()})
TC = pd.DataFrame(rows); save(TC, "T32_agreement_by_speed_and_severity.csv")
print("\nC. agreement by strata (descriptive; small groups)")
print(TC.round(4).to_string(index=False))

# ------------------------------------------------------------------ D  likelihood-ratio tests
def fit(d, cols):
    return OrderedModel(d["y"], d[cols], distr="logit").fit(method="bfgs", disp=False)


rows = []
for amp, al in (("shank_mean_gyr_rms_sp", "RMS"), ("shank_mean_gyr_p99_sp", "Peak p99")):
    d = PD[["updrs3_gait_item_3_10", amp, "velocity_cm_s_sp"] + COV].dropna().copy()
    d["y"] = d.updrs3_gait_item_3_10.clip(upper=3).astype(int)      # categories 3 and 4 merged, as in T23
    d["za"] = (d[amp] - d[amp].mean()) / d[amp].std()
    d["zs"] = (d.velocity_cm_s_sp - d.velocity_cm_s_sp.mean()) / d.velocity_cm_s_sp.std()
    m_c = fit(d, COV); m_s = fit(d, COV + ["zs"]); m_a = fit(d, COV + ["za"]); m_sa = fit(d, COV + ["zs", "za"])
    for test, small, big, term in (("amplitude added to a model with speed", m_s, m_sa, "za"),
                                   ("speed added to a model with amplitude", m_a, m_sa, "zs"),
                                   ("amplitude alone (covariates only)", m_c, m_a, "za"),
                                   ("speed alone (covariates only)", m_c, m_s, "zs")):
        lr = 2 * (big.llf - small.llf)
        rows.append({"amplitude": al, "test": test, "n": len(d), "LR_chi2_1df": lr, "p": stats.chi2.sf(lr, 1),
                     "OR_per_SD_in_larger_model": float(np.exp(big.params[term])),
                     "ci_low": float(np.exp(big.params[term] - 1.96 * big.bse[term])),
                     "ci_high": float(np.exp(big.params[term] + 1.96 * big.bse[term]))})
TD = pd.DataFrame(rows); save(TD, "T33_likelihood_ratio_amplitude_speed.csv")
print("\nD. likelihood-ratio tests, measured walkway speed (PD with walkway data)")
print(TD.round(4).to_string(index=False))
print("\nA non-significant LR test does not show that amplitude adds nothing: judge by the interval for the OR.")
