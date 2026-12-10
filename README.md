# Shank - WearGait

Code for the manuscript **"Shank-worn gyroscopes for stride timing and gait severity in Parkinson's disease: a reproducible secondary analysis of the WearGait-PD dataset"**.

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

Paths are worked out from the script location (see `common.py`), so the folders must be arranged like this:

```
Parkinson Data/
  WearGait_PD_CSV_FILES1/WearGait-PD/   version 1 data from Synapse
  <Longitudinal folder>/                *s1_SelfPace.csv and *s2_SelfPace.csv
  GIT/
    <this repository folder>/           these scripts
    shank_outputs_v2/                   created by the run
```

Outputs go to `GIT/shank_outputs_v2/outputs/`. If your folders are arranged differently, give the locations with `--data-root` and `--long-root`. `run_all.py --check-only` checks packages and folders without running.

## Run

```
python run_all.py --check-only     # checks packages and folders
python run_all.py                  # runs every analysis step and checks the results
```

`run_all.py` runs step0 to step6 and `check_walkway_pairing.py` in order. It needs both the
version 1 data and the Longitudinal folder. Results of an earlier run are renamed to `shank_outputs_v2_previous_<time>`
and the new summary tables are compared with the frozen copy in `baseline_v2/` (`comparison_report.txt`).

See `REPRODUCIBILITY.md` for what each script reads and writes, the fixed random seeds, and known limits.

## Citation

Please cite the dataset (Synapse DOI above) and the manuscript.

## Licence

Code: MIT (see `LICENSE`).
Exact package versions of the reference run are in `requirements-lock.txt` (Python 3.15.0). Data are governed by the WearGait-PD terms of use.

## Results
All numbers, tables and figures of the manuscript are written to `shank_outputs_v2/outputs/tables` and `.../figures` (T1-T29, F1-F9). The manuscript text itself is not part of this repository.
