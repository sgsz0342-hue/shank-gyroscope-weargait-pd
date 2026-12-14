# Reproducibility guide (version 2)

## 1. Inputs (read only)
- WearGait-PD version 1: PD and control clinical CSVs, `PKMAS Walkway Gait Metrics - HP+SP.csv`, per-participant
  sensor CSVs (shank gyroscope, samples with `GeneralEvent == "walk"`).
- Longitudinal release (RST26IP02.01): `*s1_SelfPace.csv` / `*s2_SelfPace.csv` and its clinical CSV. The reference run
  used `PD - Demographic+Clinical - datasetV2 (Longitudinal) - TEMP.csv`.
- Synapse syn52540892, doi:10.7303/SYN52540892, CC BY 4.0. Raw data are not redistributed.

## 2. One command
`python run_all.py` runs all analysis steps. If a `baseline_v2/` folder is present, or one is given with `--old-tables`, the new summary tables are compared with it. Earlier outputs are renamed, never mixed into a new run. Logs are in `shank_outputs_v2/logs/`.

| Order | Script | Main outputs |
|---|---|---|
| 1 | `step0_audit_data.py` | file inventory, audit report |
| 2 | `step1_build_dataset.py` | participant-level file (185 rows), data dictionary, build log |
| 3 | `step2_exploratory_analysis.py` | T1-T5, F1-F5 |
| 4 | `step3_additional_analyses.py` | T6-T9b, F6-F7 |
| 5 | `step3b_sensitivity_checks.py` | T10, T11 |
| 6 | `step4a_height_adjustment.py` | T12, T13 |
| 7 | `step4b_shank_speed.py` | T14-T16, F8 |
| 8 | `step4c_between_session_reliability.py` | T17, T18, T18b, F9 |
| 9 | `step5_review_round2.py` | T19a-d, T20-T23 |
| 10 | `step7_extra_checks.py` | T30-T33 (exploratory) |
| 11 | `step8_subsample_stride_time.py` | T34 (exploratory) |
| 12 | `check_walkway_pairing.py` | `pairing_check.csv` |
| 13 | `step6_manuscript_checks.py` | T24-T29 |

## 3. Walkway summary file
- Some `Task` labels in the PKMAS summary file end with a space. Labels are stripped, so these rows count as the
  standard `SelfPace` / `HurriedPace` tasks. Read literally they would be dropped, with all VA Seattle walkway data.
- `check_walkway_pairing.py` rebuilds each row from the foot contacts of the raw files (no inertial data). Exact match:
  same stride count, stride time within 0.005 s, walking time within 0.05 s.
- The `NLS165` `SelfPace` row repeats the `NLS166` row and does not match NLS165's own recording. It is excluded
  (`EXCLUDED_WALKWAY_ROWS` in `common.py`).
- Exact-match sensitivity (T24): every self-paced row that is not an exact match is removed, whatever its label.
  In the agreement sample this removes 7 participants (126 to 119): 5 trailing-space rows and 2 others.
- These observations apply to the files as downloaded for this analysis.

## 4. Manuscript tables
The manuscript text is not part of this repository. Every number in it comes from the tables in `outputs/tables`.

Main items: Table 1 (T1, T29), Table 2 (T4, T9, T18), Table 3 (T19a-c), Table 4 (T3), Table 5 (T6, T16),
Table 6 (T2), Figure 1 (F5), Figure 2 (F9), Figure 3 (F3).

Additional file 1, tables added in the extra checks: S24 (T30), S25 (T34), S26 (T32), S27 (T31), S28 (T33).

## 5. Randomness and environment
Seeds: 1 and 2 (plot jitter), 20261020 (steps 3, 3b), 20261115 (steps 4b, 4c, 5 and the speed-model folds),
20261208 (20 000-resample specificity check), 20261213 (step 7 bootstrap). Speed models: 10-fold cross-validation repeated 20 times.
Reference run: Python 3.15.0. Each run writes its package versions to `environment.txt`.

## 6. Verifying a rerun
The summary tables of the reference run (2026-12-08) were kept as `baseline_v2/`, which is not part of this repository. Tables with participant identifiers are not
included. After a rerun against it, `comparison_report.txt` should show no differing tables (numeric tolerance 1e-9). Other
operating systems or package versions may differ slightly in iterative fits (T23).

## 7. Limits
- Rebuilding from raw data requires Synapse access.
- Analyses added after the main results were seen (including step 7 and step 8) are exploratory and uncorrected for multiplicity.
- The abandoned peak-detection approach mentioned in the Methods is not part of this pipeline.
