"""STEP 0 - Data audit (run first, ~1 minute).

Answers: what files do I have, which participants/tasks, what columns, what event labels,
and which participants are version-1 (unique) vs repeat sessions.

Outputs (MyWork/outputs/tables):  audit_report.txt, audit_file_inventory.csv
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

import common as C

args = C.parse_args("WearGait-PD data audit")
ROOT = C.find_data_root(args.data_root)
print(f"Data root : {ROOT}\nWork dir  : {C.WORK_DIR}\n")

lines: list[str] = []
def say(s: str = ""):
    print(s); lines.append(s)

# ---------------------------------------------------------------- file inventory
rows = []
for p in ROOT.rglob("*.csv"):
    if C.WORK_DIR in p.parents:
        continue
    m = re.match(r"^([^_]+(?:_\d+)?)_(.+)$", p.stem)
    rows.append({"file": p.name, "folder": p.parent.name, "path": str(p),
                 "participant_id": C.clean_id(m.group(1)) if m else "", "task": m.group(2) if m else p.stem,
                 "size_MB": round(p.stat().st_size / 1024**2, 2)})
inv = pd.DataFrame(rows)
inv.to_csv(C.TABLE_DIR / "audit_file_inventory.csv", index=False, encoding="utf-8-sig")
say(f"CSV files found: {len(inv)}")
task_files = inv[inv["participant_id"].ne("")]
say("\nFiles per task (top 20):")
say(task_files["task"].value_counts().head(20).to_string())

# ---------------------------------------------------------------- IDs
ids = sorted(set(task_files["participant_id"]))
base_ids = [i for i in ids if C.BASELINE_ID.match(i)]
rep_ids = [i for i in ids if not C.BASELINE_ID.match(i)]
say(f"\nParticipant folders/IDs in sensor files: {len(ids)}")
say(f"  baseline (version-1 style) IDs : {len(base_ids)}")
say(f"  non-baseline IDs (excluded)    : {len(rep_ids)} -> {rep_ids[:15]}")
say("  by site prefix: " + str(dict(Counter(re.match(r'[A-Za-z]+', i).group(0) for i in base_ids if re.match(r'[A-Za-z]+', i)))))

# ---------------------------------------------------------------- clinical + reference tables
pdp = C.find_named_file(ROOT, C.PD_CLINICAL_FILENAME)
cop = C.find_named_file(ROOT, C.CONTROL_CLINICAL_FILENAME)
rfp = C.find_named_file(ROOT, C.REFERENCE_FILENAME)
for name, p in (("PD clinical", pdp), ("Control clinical", cop)):
    raw = pd.read_csv(p, header=None, dtype=str, keep_default_na=False, low_memory=False)
    say(f"\n{name}: {len(raw) - 2} rows x {raw.shape[1]} columns   ({p.name})")
    say("  columns: " + " | ".join(C.make_unique_names(raw.iloc[1].tolist())))
ref = pd.read_csv(rfp, dtype=str, keep_default_na=False, low_memory=False)
say(f"\nPKMAS reference: {len(ref)} rows x {ref.shape[1]} columns")
say("  columns: " + " | ".join(ref.columns))
say("  raw Task values: " + str(ref["Task"].map(repr).value_counts().to_dict()))

pd_c = C.load_clinical_table(pdp, "PD")
co_c = C.load_clinical_table(cop, "Control")
clin = pd.concat([pd_c, co_c], ignore_index=True)
say(f"\nClinical rows PD={len(pd_c)}  Control={len(co_c)}  | non-baseline IDs there: "
    f"{(~clin['participant_id'].str.match(C.BASELINE_ID)).sum()}")
for col in ("Gender", "Sex"):
    for nm, pth in (("PD", pdp), ("Control", cop)):
        raw = pd.read_csv(pth, header=None, dtype=str, keep_default_na=False, low_memory=False)
        hdr = C.make_unique_names(raw.iloc[1].tolist())
        if col in hdr:
            say(f"{nm} '{col}' values: " + str(raw.iloc[2:, hdr.index(col)].value_counts(dropna=False).to_dict()))
say(f"Duplicated participant_id rows in clinical: {clin['participant_id'].duplicated().sum()}")

# ---------------------------------------------------------------- one example recording
ex = task_files[task_files["task"].str.lower().eq("selfpace")].sort_values("path")
if len(ex):
    ex_path = ex.iloc[0]["path"]
    df = pd.read_csv(ex_path, low_memory=False)
    say(f"\nExample recording: {ex_path}\n  shape = {df.shape}")
    groups = Counter()
    for col in df.columns:
        groups[re.sub(r"_(Acc|FreeAcc|Gyr|Mag|VelInc|OriInc|Roll|Pitch|Yaw).*$", r"_\1", col)] += 1
    say("  column groups (prefix: n columns): " + ", ".join(f"{k}:{v}" for k, v in sorted(groups.items())[:80]))
    gyr = [c for c in df.columns if "Gyr" in c]
    say(f"  gyroscope columns ({len(gyr)}): {gyr[:12]} ...")
    ev = Counter()
    for pth in ex["path"].head(30):
        e = pd.read_csv(pth, usecols=["GeneralEvent"], low_memory=False)["GeneralEvent"].astype(str)
        ev.update(e.value_counts().to_dict())
    say("  GeneralEvent labels (30 SelfPace files, samples): " + str(dict(ev.most_common(15))))

(C.TABLE_DIR / "audit_report.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\nSaved: {C.TABLE_DIR / 'audit_report.txt'}")