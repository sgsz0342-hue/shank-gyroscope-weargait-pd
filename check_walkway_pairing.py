"""Which recording does each PKMAS walkway row belong to?

Rebuilds stride count, stride time, cadence and walking time from the walkway foot contacts
stored in each CSV and compares them with the PKMAS summary row. No inertial-sensor data
are used, so this does not look at sensor-versus-walkway agreement. Reads only; writes one CSV.

Run from the folder that holds common.py:   python check_walkway_pairing.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKMAS = "PKMAS Walkway Gait Metrics - HP+SP.csv"
COLS = ["Time", "L Foot Contact", "R Foot Contact", "Walkway_X", "Walkway_Y", "WalkwayFoot"]


def from_contacts(path):
    d = pd.read_csv(path, usecols=lambda c: c in COLS, low_memory=False)
    X = d.Walkway_X.fillna("0").astype(str).values
    Y = d.Walkway_Y.fillna("0").astype(str).values
    F = d.WalkwayFoot.fillna("0").astype(str).values
    falls = []
    for side in "LR":
        c = pd.to_numeric(d[f"{side} Foot Contact"], errors="coerce").fillna(0).values
        edges = np.flatnonzero(np.diff(np.r_[0, c, 0]) != 0)
        for a, b in zip(edges[::2], edges[1::2]):
            xs, ys = [], []
            for k in range(a, b):
                if X[k] in ("0", "nan"):
                    continue
                f, x, y = F[k].split("|"), X[k].split("|"), Y[k].split("|")
                if len(f) != len(x):
                    continue
                xs += [float(v) for v, s in zip(x, f) if s == side]
                ys += [float(v) for v, s in zip(y, f) if s == side]
            if xs and b - a > 15:
                falls.append((a / 100, side, np.mean(xs) * 1.27, np.mean(ys) * 1.27))
    f = pd.DataFrame(falls, columns=["t", "side", "x", "y"]).sort_values("t").reset_index(drop=True)
    if len(f) < 3:
        return None
    ax = "x" if f.x.std() > f.y.std() else "y"
    f["p"] = ((f.t.diff() > 1.5) | (f[ax].diff().abs() > 150)).cumsum()
    amb, steps, strides = 0.0, 0, []
    for _, g in f.groupby("p"):
        if len(g) < 3:
            continue
        amb += g.t.iloc[-1] - g.t.iloc[0]
        steps += len(g) - 1
        for _, h in g.groupby("side"):
            strides += list(np.diff(h.t))
    if not strides:
        return None
    return {"n_strides": len(strides), "stride_time": float(np.mean(strides)),
            "cadence": 60 * steps / amb, "ambulation": float(amb)}


def main():
    adhoc = len(sys.argv) > 1 and not sys.argv[1].startswith("--")
    if adhoc:
        root, out = Path(sys.argv[1]), Path.cwd()
    else:
        sys.path.insert(0, str(HERE))
        import common as C
        args = C.parse_args("Walkway pairing check")
        root, out = Path(args.data_root or C.DATA_BASE), Path(C.TABLE_DIR)
    files = {}
    for p in sorted(root.rglob("*.csv")):
        files.setdefault(p.name.split("-", 1)[-1] if adhoc else p.name, p)
    if PKMAS not in files:
        PK = next(p for p in root.rglob("*.csv") if "PKMAS" in p.name)
    else:
        PK = files[PKMAS]
    P = pd.read_csv(PK)
    col = list(P.columns).index
    rows = []
    for _, r in P.iterrows():
        task = str(r["Task"])
        base = task.strip()
        if base not in ("SelfPace", "HurriedPace"):
            continue
        pid = str(r["Participant ID"]).strip()
        ref = {"n_strides": float(r.iloc[col("Stride Time (sec.)")]),
               "stride_time": float(r.iloc[col("Stride Time (sec.)") + 1]),
               "cadence": float(r["Cadence (steps/min.)"]),
               "ambulation": float(r["Ambulation Time (sec.)"])}
        row = {"participant_id": pid, "task": base, "trailing_space": task != base}
        row.update({f"pkmas_{k}": v for k, v in ref.items()})
        for kind, suffix in (("plain", ""), ("mat", "_mat")):
            p = files.get(f"{pid}_{base}{suffix}.csv")
            got = from_contacts(p) if p else None
            row[f"{kind}_file_found"] = p is not None
            if got:
                row.update({f"{kind}_{k}": round(v, 3) for k, v in got.items()})
                row[f"{kind}_match"] = bool(got["n_strides"] == ref["n_strides"]
                                            and abs(got["stride_time"] - ref["stride_time"]) <= 0.005
                                            and abs(got["ambulation"] - ref["ambulation"]) <= 0.05)
            else:
                row[f"{kind}_match"] = False
        rows.append(row)
        print(f"{len(rows):3d}  {pid:8s} {base:12s} space={task != base!s:5s} "
              f"plain_match={row['plain_match']!s:5s} mat_match={row['mat_match']}")
    t = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "pairing_check.csv", index=False)
    print("\nSUMMARY (number of PKMAS rows)")
    print(t.groupby(["task", "trailing_space"])[["plain_file_found", "plain_match", "mat_match"]].sum()
          .join(t.groupby(["task", "trailing_space"]).size().rename("rows")).to_string())
    print("\nSaved:", out / "pairing_check.csv")


if __name__ == "__main__":
    main()
