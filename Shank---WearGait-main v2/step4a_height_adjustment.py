"""STEP 4A - supervisor item 2: body-size (height) adjustment of shank amplitude features.
Needs only the participant-level CSV made by step1 (columns height_cm, shank_*, updrs3_*).
Run:  python step4a_height_adjustment.py [--data-root ...]   -> outputs/tables/T12_height_*.csv
Leg length is not recorded in WearGait-PD v1, so standing height is the body-size covariate and the
dimensionless amplitude is  omega * sqrt(H/g)  (H = height in m, g = 9.81 m/s^2), which assumes leg length ~ height.
"""
import sys, warnings
import numpy as np, pandas as pd
from scipy import stats
import common as C
warnings.filterwarnings("ignore")
ds = pd.read_csv(C.DATASET_CSV)
ds["is_pd"] = (ds.group == "PD").astype(int)
ds["site_va"] = ds.site.isin(["WPD", "WHC"]).astype(int)
G = 9.81
H = ds.height_cm / 100.0
for v in ["rms", "p95", "p99"]:
    c = f"shank_mean_gyr_{v}_sp"
    if c in ds: ds[c + "_dimless"] = ds[c] * np.sqrt(H / G)
ds["shank_stride_time_dimless"] = ds.shank_mean_stride_time_s_sp / np.sqrt(H / G)   # not used for inference, for reference
OUT = ["shank_mean_gyr_rms_sp", "shank_mean_gyr_p99_sp", "shank_mean_gyr_rms_sp_dimless", "shank_mean_gyr_p99_sp_dimless",
       "shank_mean_stride_time_s_sp", "shank_mean_stride_regularity_sp", "shank_asym_gyr_p99_pct_sp", "shank_cadence_spm_sp"]
OUT = [o for o in OUT if o in ds]

def ols(d, y, xs, term="is_pd"):
    X = np.column_stack([np.ones(len(d))] + [d[x] for x in xs]).astype(float); yy = d[y].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, yy, rcond=None); r = yy - X @ b; dof = len(yy) - X.shape[1]
    s2 = r @ r / dof; se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))); i = 1 + xs.index(term)
    t = stats.t.ppf(.975, dof); sd = yy.std(ddof=1)
    return b[i], b[i] - t * se[i], b[i] + t * se[i], 2 * stats.t.sf(abs(b[i] / se[i]), dof), len(yy), b[i] / sd

rows = []
for y in OUT:
    d = ds[[y, "is_pd", "age_years", "sex_male", "height_cm"]].dropna()
    for lab, xs in [("age+sex", ["is_pd", "age_years", "sex_male"]),
                    ("age+sex+height", ["is_pd", "age_years", "sex_male", "height_cm"])]:
        b, lo, hi, p, n, z = ols(d, y, xs)
        rows.append(dict(outcome=y, model=lab, n=n, pd_minus_control=b, ci_low=lo, ci_high=hi, p=p, diff_in_sd_units=z))
T = pd.DataFrame(rows); T["p_fdr_within_model"] = T.groupby("model")["p"].transform(lambda s: C.bh_fdr(s.to_numpy()))
T.to_csv(C.TABLE_DIR / "T12_height_group_comparison.csv", index=False, encoding="utf-8-sig")

def prank(d, x, y, cov):
    r = d[[x, y] + cov].rank(); Z = np.column_stack([np.ones(len(r))] + [r[c] for c in cov])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    rho = np.corrcoef(res(r[x].to_numpy(float)), res(r[y].to_numpy(float)))[0, 1]
    dof = len(r) - 2 - len(cov); t = rho * np.sqrt(dof / (1 - rho ** 2))
    return rho, 2 * stats.t.sf(abs(t), dof), len(r)

pdd = ds[ds.group == "PD"]; rows = []
for x in ["shank_mean_gyr_rms_sp", "shank_mean_gyr_p99_sp", "shank_mean_gyr_rms_sp_dimless", "shank_mean_gyr_p99_sp_dimless"]:
    for sc in ["updrs3_gait_item_3_10", "updrs3_total", "updrs3_gait_posture_sum", "hoehn_yahr", "years_since_dx"]:
        if x not in pdd or sc not in pdd: continue
        d = pdd[[x, sc, "age_years", "sex_male", "site_va", "height_cm"]].dropna()
        for lab, cov in [("age+sex+site", ["age_years", "sex_male", "site_va"]),
                         ("age+sex+site+height", ["age_years", "sex_male", "site_va", "height_cm"])]:
            rho, p, n = prank(d, x, sc, cov)
            rows.append(dict(imu=x, score=sc, model=lab, n=n, partial_rho=rho, p=p))
A = pd.DataFrame(rows); A["p_fdr_within_model"] = A.groupby("model")["p"].transform(lambda s: C.bh_fdr(s.to_numpy()))
A.to_csv(C.TABLE_DIR / "T13_height_clinical_associations.csv", index=False, encoding="utf-8-sig")
# height vs amplitude and height vs group
print("height PD vs control:", pdd.height_cm.mean().round(1), ds[ds.is_pd == 0].height_cm.mean().round(1),
      "Welch p=", stats.ttest_ind(pdd.height_cm.dropna(), ds[ds.is_pd == 0].height_cm.dropna(), equal_var=False).pvalue)
for x in OUT[:2]:
    d = ds[[x, "height_cm"]].dropna(); print("spearman height vs", x, stats.spearmanr(d.height_cm, d[x]))
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.3f}".format)
print(T.to_string(index=False)); print(A.to_string(index=False))
