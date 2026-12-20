"""STEP 2 - Exploratory analysis on the participant-level file (one row per participant).

Questions
  Q1  PD vs control: walkway gait metrics and one-site IMU features (unadjusted + age/sex adjusted)
  Q2  PD only: do gait metrics track MDS-UPDRS III, gait item 3.10 and disease duration?
  Q3  Sanity check: does the IMU stride time / cadence agree with the walkway at all?
All p-values are exploratory; Benjamini-Hochberg FDR is reported within each family of tests.

Needs: pandas numpy scipy matplotlib
Outputs: MyWork/outputs/tables/*.csv  and  MyWork/outputs/figures/*.png
"""
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import common as C

FIG_DPI = 400   # journal figure resolution (dots per inch)

warnings.filterwarnings("ignore")
if not C.DATASET_CSV.exists():
    raise SystemExit(f"Run step1_build_dataset.py first (missing {C.DATASET_CSV})")
ds = pd.read_csv(C.DATASET_CSV)
site = next((c.split("_mean_gyr_p99_sp")[0] for c in ds.columns if c.endswith("_mean_gyr_p99_sp")), "shank")
PD, CO = "PD", "Control"
ds["is_pd"] = (ds["group"] == PD).astype(int)
ds["site_va"] = ds["site"].isin(["WPD", "WHC"]).astype(int)   # VA-Seattle vs Johns Hopkins sites

# ------------------------------------------------------------ outcome lists
WALKWAY = {
    "velocity_cm_s_sp": "Gait speed, self-paced (cm/s)",
    "cadence_spm_sp": "Cadence, self-paced (steps/min)",
    "stride_length_cm_sp": "Stride length, self-paced (cm)",
    "stride_length_norm_sp": "Stride length / height",
    "stride_time_s_sp": "Stride time, self-paced (s)",
    "velocity_cm_s_hp": "Gait speed, hurried (cm/s)",
    "velocity_reserve_pct": "Speed reserve, hurried vs self (%)",
    "mean_egvi_sp": "Mean eGVI, self-paced",
}
WALKWAY = {k: v for k, v in WALKWAY.items() if k in ds.columns}
SENSOR = {
    f"{site}_mean_gyr_p99_sp": f"{site.title()} peak angular velocity, p99 (rad/s)",
    f"{site}_mean_gyr_rms_sp": f"{site.title()} angular velocity RMS (rad/s)",
    f"{site}_mean_stride_time_s_sp": f"{site.title()} stride time, IMU (s)",
    f"{site}_mean_stride_regularity_sp": f"{site.title()} stride regularity (autocorr.)",
    f"{site}_asym_gyr_p99_pct_sp": f"{site.title()} L/R asymmetry, p99 (%)",
}
SENSOR = {k: v for k, v in SENSOR.items() if k in ds.columns}
LABEL = {**WALKWAY, **SENSOR}


def ols_group_effect(d: pd.DataFrame, var: str) -> dict:
    """OLS: var ~ intercept + is_pd + age + sex_male  (numpy only). Returns the PD coefficient."""
    X = np.column_stack([np.ones(len(d)), d["is_pd"], d["age_years"], d["sex_male"]]).astype(float)
    y = d[var].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    tcrit = stats.t.ppf(0.975, dof)
    return {"adj_diff_pd_minus_control": beta[1], "adj_ci_low": beta[1] - tcrit * se[1],
            "adj_ci_high": beta[1] + tcrit * se[1],
            "adj_p": 2 * stats.t.sf(abs(beta[1] / se[1]), dof), "adj_n": len(y)}


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


# ------------------------------------------------------------ Table 1
def table1() -> pd.DataFrame:
    rows = []
    n_pd, n_co = int((ds.group == PD).sum()), int((ds.group == CO).sum())
    rows.append({"variable": "N", "PD": n_pd, "Control": n_co, "p_value": np.nan})
    for v, lab in [("age_years", "Age (years)"), ("height_cm", "Height (cm)"), ("weight_kg", "Weight (kg)"),
                   ("bmi", "BMI"), ("years_since_dx", "Years since PD diagnosis"), ("hoehn_yahr", "Modified Hoehn & Yahr stage"),
                   ("updrs3_total", "MDS-UPDRS III total"), ("updrs3_gait_item_3_10", "MDS-UPDRS item 3.10 (gait)")]:
        if v not in ds.columns:
            continue
        a, b = ds.loc[ds.group == PD, v].dropna(), ds.loc[ds.group == CO, v].dropna()
        p = stats.mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
        f = lambda s: f"{s.mean():.1f} ({s.std():.1f}) [n={len(s)}]" if len(s) else "n=0"
        rows.append({"variable": lab, "PD": f(a), "Control": f(b), "p_value": p})
    if ds["sex_male"].notna().any():
        ct = pd.crosstab(ds["group"], ds["sex_male"])
        p = stats.fisher_exact(ct.values)[1] if ct.shape == (2, 2) else np.nan
        mm = lambda g: f"{int(ds.loc[ds.group == g, 'sex_male'].sum())} male / {int(ds.loc[ds.group == g, 'sex_male'].notna().sum())}"
        rows.append({"variable": "Sex (male)", "PD": mm(PD), "Control": mm(CO), "p_value": p})
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLE_DIR / "T1_participant_characteristics.csv", index=False, encoding="utf-8-sig")
    return t


# ------------------------------------------------------------ Q1 group comparison
def group_comparison() -> pd.DataFrame:
    rows = []
    for var, lab in LABEL.items():
        d = ds[["is_pd", "age_years", "sex_male", var]].dropna()
        a, b = d.loc[d.is_pd == 1, var], d.loc[d.is_pd == 0, var]
        if len(a) < 8 or len(b) < 8:
            continue
        row = {"family": "walkway" if var in WALKWAY else "IMU", "outcome": lab, "variable": var,
               "n_pd": len(a), "n_control": len(b),
               "pd_mean": a.mean(), "pd_sd": a.std(), "control_mean": b.mean(), "control_sd": b.std(),
               "cohens_d_pd_minus_control": cohen_d(a, b),
               "welch_p": stats.ttest_ind(a, b, equal_var=False).pvalue,
               "mannwhitney_p": stats.mannwhitneyu(a, b).pvalue}
        try:
            row.update(ols_group_effect(d, var))
        except Exception:
            pass
        rows.append(row)
    t = pd.DataFrame(rows)
    if len(t):
        t["adj_p_fdr"] = C.bh_fdr(t["adj_p"].to_numpy()) if "adj_p" in t else np.nan
    t.to_csv(C.TABLE_DIR / "T2_group_comparison_PD_vs_control.csv", index=False, encoding="utf-8-sig")
    return t


def fig_group_boxplots(t: pd.DataFrame):
    vars_ = [v for v in t["variable"].tolist()][:9]
    if not vars_:
        return
    ncol = 3
    nrow = int(np.ceil(len(vars_) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow), squeeze=False)
    for ax, v in zip(axes.ravel(), vars_):
        data = [ds.loc[ds.group == g, v].dropna() for g in (CO, PD)]
        ax.boxplot(data, widths=0.5, showfliers=False)
        for i, dvals in enumerate(data, 1):
            ax.scatter(np.random.default_rng(1).normal(i, 0.06, len(dvals)), dvals, s=9, alpha=.45)
        ax.set_xticks([1, 2]); ax.set_xticklabels([f"Control\n(n={len(data[0])})", f"PD\n(n={len(data[1])})"])
        ax.set_title(LABEL[v], fontsize=9)
    for ax in axes.ravel()[len(vars_):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "F1_group_boxplots.png", dpi=FIG_DPI); plt.close(fig)


def fig_forest(t: pd.DataFrame):
    t = t.dropna(subset=["cohens_d_pd_minus_control"]).sort_values("cohens_d_pd_minus_control")
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(t) + 1.5))
    colors = ["tab:blue" if f == "walkway" else "tab:orange" for f in t["family"]]
    ax.barh(t["outcome"], t["cohens_d_pd_minus_control"], color=colors)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("Cohen's d (PD minus control)   blue = walkway, orange = IMU")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "F2_effect_sizes_PD_vs_control.png", dpi=FIG_DPI); plt.close(fig)


# ------------------------------------------------------------ Q2 PD-only associations
def partial_spearman(d: pd.DataFrame, x: str, y: str, covars: list[str]):
    """Spearman partial correlation: rank-transform, regress out covariates, correlate residuals."""
    r = d[[x, y] + covars].dropna().rank()
    if len(r) < 10:
        return np.nan, np.nan
    Z = np.column_stack([np.ones(len(r))] + [r[c] for c in covars])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    rx, ry = res(r[x].to_numpy(float)), res(r[y].to_numpy(float))
    rho = np.corrcoef(rx, ry)[0, 1]
    dof = len(r) - 2 - len(covars)
    t = rho * np.sqrt(dof / max(1e-12, 1 - rho ** 2))
    return rho, 2 * stats.t.sf(abs(t), dof)


def pd_associations() -> pd.DataFrame:
    scores = {"updrs3_total": "MDS-UPDRS III", "updrs3_gait_item_3_10": "Item 3.10 gait",
              "updrs3_gait_posture_sum": "Items 3.10-3.13", "years_since_dx": "Years since diagnosis",
              "hoehn_yahr": "Hoehn & Yahr"}
    pdd = ds[ds.group == PD]
    rows = []
    for var, lab in LABEL.items():
        for sc, scl in scores.items():
            if sc not in pdd.columns:
                continue
            d = pdd[[var, sc]].dropna()
            if len(d) < 10:
                continue
            if len(d) >= 10 and d[var].nunique() > 2 and d[sc].nunique() > 2:
                rho, p = stats.spearmanr(d[var], d[sc])
            else:
                rho, p = np.nan, np.nan
            prho, pp = partial_spearman(pdd, var, sc, ["age_years", "sex_male", "site_va"])
            rows.append({"family": "walkway" if var in WALKWAY else "IMU", "outcome": lab, "variable": var,
                         "clinical_score": scl, "score_var": sc, "n": len(d), "spearman_rho": rho, "p": p,
                         "partial_rho_adj": prho, "partial_p_adj": pp})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_fdr"] = t.groupby("score_var")["p"].transform(lambda s: C.bh_fdr(s.to_numpy()))
        t["partial_p_fdr"] = t.groupby("score_var")["partial_p_adj"].transform(lambda s: C.bh_fdr(s.to_numpy()))
    t.to_csv(C.TABLE_DIR / "T3_PD_clinical_associations.csv", index=False, encoding="utf-8-sig")
    return t


def fig_heatmap(t: pd.DataFrame):
    if t.empty:
        return
    m = t.pivot(index="outcome", columns="clinical_score", values="partial_rho_adj")
    n = t.pivot(index="outcome", columns="clinical_score", values="partial_p_fdr")
    keep = m.notna().any(axis=1)
    m, n = m[keep], n[keep]
    fig, ax = plt.subplots(figsize=(1.0 * m.shape[1] + 4.5, 0.45 * m.shape[0] + 1.8))
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-.7, vmax=.7, aspect="auto")
    ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(m.index, fontsize=10)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v, p = m.values[i, j], n.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}{'*' if p < .05 else ''}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, label="Partial Spearman rho, adjusted for age, sex, site (* FDR < 0.05)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "F3_PD_clinical_correlation_heatmap.png", dpi=FIG_DPI); plt.close(fig)


def fig_severity():
    """Clinical insight: gait speed and IMU amplitude by MDS-UPDRS item 3.10 (gait) severity in PD."""
    pdd = ds[ds.group == PD].copy()
    if "updrs3_gait_item_3_10" not in pdd or pdd["updrs3_gait_item_3_10"].notna().sum() < 10:
        return
    pdd["gait_sev"] = pdd["updrs3_gait_item_3_10"].clip(upper=2).map({0: "0 normal", 1: "1 slight", 2: ">=2 mild+"})
    outs = [v for v in ("velocity_cm_s_sp", f"{site}_mean_gyr_p99_sp") if v in pdd.columns]
    fig, axes = plt.subplots(1, len(outs), figsize=(4.6 * len(outs), 3.8), squeeze=False)
    order = ["0 normal", "1 slight", ">=2 mild+"]
    for ax, v in zip(axes[0], outs):
        data = [pdd.loc[pdd.gait_sev == o, v].dropna() for o in order]
        ax.boxplot(data, showfliers=False, widths=.5)
        for i, d in enumerate(data, 1):
            ax.scatter(np.random.default_rng(2).normal(i, .06, len(d)), d, s=10, alpha=.5)
        ax.set_xticks(range(1, 4)); ax.set_xticklabels([f"{o}\n(n={len(d)})" for o, d in zip(order, data)], fontsize=8)
        ax.set_title(LABEL[v], fontsize=9); ax.set_xlabel("MDS-UPDRS 3.10 gait score")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "F4_PD_gait_severity_strata.png", dpi=FIG_DPI); plt.close(fig)


# ------------------------------------------------------------ Q3 sanity check IMU vs walkway
def imu_vs_walkway():
    pairs = [(f"{site}_mean_stride_time_s_sp", "stride_time_s_sp", "Stride time (s)"),
             (f"{site}_cadence_spm_sp", "cadence_spm_sp", "Cadence (steps/min)")]
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for k, (est, ref, lab) in enumerate(pairs):
        if est not in ds.columns or ref not in ds.columns:
            continue
        d = ds[["group", est, ref]].dropna()
        if len(d) < 8:
            continue
        diff = d[est] - d[ref]
        bias, sd = diff.mean(), diff.std(ddof=1)
        rows.append({"measure": lab, "n": len(d), "bias_imu_minus_walkway": bias,
                     "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
                     "mae": diff.abs().mean(), "pearson_r": stats.pearsonr(d[est], d[ref])[0],
                     "spearman_rho": stats.spearmanr(d[est], d[ref])[0],
                     "mean_imu": d[est].mean(), "mean_walkway": d[ref].mean()})
        ax = axes[k, 0]
        for g, c in ((CO, "tab:blue"), (PD, "tab:red")):
            s = d[d.group == g]; ax.scatter(s[ref], s[est], s=14, alpha=.6, c=c, label=g)
        lim = [min(d[ref].min(), d[est].min()), max(d[ref].max(), d[est].max())]
        ax.plot(lim, lim, "k--", lw=.8); ax.set_xlabel(f"Walkway {lab}"); ax.set_ylabel(f"IMU {lab}"); ax.legend(fontsize=8)
        ax = axes[k, 1]
        ax.scatter((d[est] + d[ref]) / 2, diff, s=14, alpha=.6)
        for y, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
            ax.axhline(y, ls=ls, color="k", lw=.8)
        ax.set_xlabel("Mean of methods"); ax.set_ylabel("IMU - walkway"); ax.set_title(f"Bland-Altman: {lab} (bias {bias:.2f})", fontsize=9)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "F5_IMU_vs_walkway_agreement.png", dpi=FIG_DPI); plt.close(fig)
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLE_DIR / "T4_IMU_vs_walkway_agreement.csv", index=False, encoding="utf-8-sig")
    return t


# ------------------------------------------------------------ sensitivity (IMU outcomes)
def sensitivity() -> pd.DataFrame:
    """Groups are strongly tied to site (e.g. controls = HC/WHC, PD = NLS/WPD).  Check the IMU results
    inside single-site subsets and without DBS participants."""
    dbs = ds["clin_DBS"].astype(str).str.strip().str.lower().str.startswith("y") if "clin_DBS" in ds else pd.Series(False, index=ds.index)
    subsets = {
        "All participants (main)": ds,
        "VA-Seattle only (WPD vs WHC)": ds[ds.site.isin(["WPD", "WHC"])],
        "Johns Hopkins only (NLS vs HC)": ds[ds.site.isin(["NLS", "HC"])],
        "Excluding PD with DBS": ds[~((ds.group == PD) & dbs)],
    }
    rows = []
    for name, sdf in subsets.items():
        for var, lab in SENSOR.items():
            d = sdf[["is_pd", "age_years", "sex_male", var]].dropna()
            n1, n0 = int((d.is_pd == 1).sum()), int((d.is_pd == 0).sum())
            if n1 < 8 or n0 < 8:
                continue
            rows.append({"subset": name, "outcome": lab, "n_pd": n1, "n_control": n0, **ols_group_effect(d, var)})
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLE_DIR / "T5_sensitivity_group_comparison_IMU.csv", index=False, encoding="utf-8-sig")
    print(f"(DBS = yes among PD: {int(dbs.sum())})")
    return t


# ------------------------------------------------------------ run
t1 = table1()
t2 = group_comparison()
fig_group_boxplots(t2); fig_forest(t2)
t3 = pd_associations(); fig_heatmap(t3); fig_severity()
t4 = imu_vs_walkway()
t5 = sensitivity()

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("\n=== Table 1 ===");              print(t1.to_string(index=False))
print("\n=== PD vs control ===");        print(t2[["outcome", "n_pd", "n_control", "cohens_d_pd_minus_control", "adj_diff_pd_minus_control", "adj_p", "adj_p_fdr"]].round(3).to_string(index=False) if len(t2) else "none")
print("\n=== Strongest PD associations ==="); print(t3.sort_values("p").head(10)[["outcome", "clinical_score", "n", "spearman_rho", "p_fdr", "partial_rho_adj", "partial_p_fdr"]].round(3).to_string(index=False) if len(t3) else "none")
print("\n=== Sensitivity: IMU PD vs control ===")
if len(t5):
    print(t5[["subset", "outcome", "n_pd", "n_control", "adj_diff_pd_minus_control", "adj_ci_low", "adj_ci_high", "adj_p"]].round(3).to_string(index=False))
print("\n=== IMU vs walkway ===");        print(t4.round(3).to_string(index=False) if len(t4) else "none")
print(f"\nTables  -> {C.TABLE_DIR}\nFigures -> {C.FIG_DIR}")