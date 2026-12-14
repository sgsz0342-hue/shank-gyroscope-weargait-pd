# Shank - WearGait

Code for the manuscript **"Shank-gyroscope gait measurement in Parkinson's disease: agreement, reliability and clinical correlates in a cross-sectional secondary analysis"**.

The analysis uses the open WearGait-PD dataset (100 people with Parkinson's disease, 85 controls): lateral shank gyroscope signals during self-paced walking are compared with a pressure walkway and with MDS-UPDRS gait ratings. Stride time and regularity come from autocorrelation, without gait-event detection. The Longitudinal release is used only for the between-session reliability analysis.

All analyses beyond the primary agreement, group and clinical analyses are exploratory. The findings are cross-sectional and do not support clinical use.

## Data (not included)

- WearGait-PD version 1 and the Longitudinal release (RST26IP02.01), from Synapse (syn52540892 / doi:10.7303/SYN52540892), CC BY 4.0. Registration and acceptance of the terms of use are required.
- Raw data are not redistributed here.

## Setup and one-command run

```
pip install -r requirements.txt
python run_all.py
```

Paths are worked out from the script location (see `common.py`). Outputs go to a `shank_outputs_v2` folder next to the repository folder, in `shank_outputs_v2/outputs/`. `run_all.py --check-only` checks packages and folders without running. If the data are not found automatically, give the folders with `--data-root` and `--long-root`.

## Run

```
python run_all.py --check-only     # checks packages and folders
python run_all.py                  # runs every analysis step and checks the results
```

`run_all.py` runs step0 to step8 and `check_walkway_pairing.py` in order (step7 and step8 are exploratory extra checks added after the main results were seen). It needs both the
version 1 data and the Longitudinal folder. Results of an earlier run are renamed to `shank_outputs_v2_previous_<time>`.
If a `baseline_v2/` folder is present, or one is given with `--old-tables`, the new summary tables are compared with it (`comparison_report.txt`).

See `REPRODUCIBILITY.md` for what each script reads and writes, the fixed random seeds, and known limits.

## Citation

Please cite the dataset (Synapse DOI above) and the manuscript.

## Licence

Code: MIT (see `LICENSE`).
`requirements.txt` lists the packages; the reference run used Python 3.15.0 and each run writes its package versions to `environment.txt`. Data are governed by the WearGait-PD terms of use.

## Results
All numbers, tables and figures of the manuscript are written to `shank_outputs_v2/outputs/tables` and `.../figures` (T1-T34, F1-F9). The manuscript text itself is not part of this repository.
