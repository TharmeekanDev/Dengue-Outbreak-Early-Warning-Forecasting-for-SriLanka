"""
Flag suspect data in the merged dengue dataset (raw counts are never edited).

Reads  data/processed/dengue_climate_weekly.csv        (output of Build_Dataset.py)
Writes data/processed/dengue_climate_weekly_flagged.csv

Three failure types, each with its own rule and its own masking scope:
  stale        >= 5 large districts (previous week > 20) AND > 50% of them repeat last
               week's count exactly.  Masks only the districts that repeated.
  misallocated Colombo AND Gampaha collapse below 35% of the LOWER neighbouring week
               (both neighbours > 50) while the national total stays smooth.
               Masks all districts (the whole split is suspect).
  spike        Colombo AND Gampaha each exceed 4x the HIGHER neighbouring week (and > 100).
               Masks Colombo and Gampaha only.
Outputs: suspect_cell (this district-week is masked), cases_clean (NaN where masked),
         suspect_week (week-level flag), plus stale_week / misallocated_week / spike_week.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("data/processed/dengue_climate_weekly.csv")
DST = Path("data/processed/dengue_climate_weekly_flagged.csv")
CORE = ["Colombo", "Gampaha"]

# Provisional (read off monthly Colombo share of national cases; check against the
# Epidemiology Unit bulletins). Colombo's share falls to ~2-12% (usual ~15-35%).
LOW_CONF = {"Colombo": ("2021-11-01", "2022-12-31")}

df = pd.read_csv(SRC, parse_dates=["week_start", "week_end"])
w = df.pivot(index="week_end", columns="district", values="cases").sort_index()
nat = w.sum(axis=1)

# 1) stale carry-forward (needs enough large districts to be meaningful)
big = w.shift(1) > 20
rep = (w == w.shift(1)) & big                        # cells repeating last week exactly
n_rep, n_big = rep.sum(axis=1), big.sum(axis=1)
stale = w.index[(n_big >= 5) & (n_rep >= 5) & (n_rep / n_big.replace(0, np.nan) > 0.5)]

# neighbouring weeks of the two core districts
prev, nxt = w[CORE].shift(1), w[CORE].shift(-1)
lo, hi = np.minimum(prev, nxt), np.maximum(prev, nxt)

# 2) misallocated: core collapse vs the lower neighbour, national total smooth
collapse = ((w[CORE] < 0.35 * lo) & (lo > 50)).all(axis=1)
nat_smooth = (nat / ((nat.shift(1) + nat.shift(-1)) / 2) - 1).abs() < 0.35
mis = w.index[collapse & nat_smooth]

# 3) isolated spike: core districts far above BOTH neighbours
spk = w.index[((w[CORE] > 4 * hi) & (w[CORE] > 100)).all(axis=1)]

# ---------------------------------------------------------------- cell-level mask
is_stale = pd.Series(w.index.isin(stale), index=w.index)
mask = rep.astype(int).mul(is_stale.astype(int), axis=0).astype(bool)   # repeated cells in stale weeks
mask.loc[mis, :] = True
mask.loc[spk, CORE] = True

cell = mask.stack().rename("suspect_cell").reset_index()
df = df.merge(cell, on=["week_end", "district"], how="left")
df["suspect_cell"] = df.suspect_cell.fillna(False).astype(bool)
df["stale_week"] = df.week_end.isin(stale)
df["misallocated_week"] = df.week_end.isin(mis)
df["spike_week"] = df.week_end.isin(spk)
df["suspect_week"] = df.stale_week | df.misallocated_week | df.spike_week
df["cases_clean"] = df.cases.where(~df.suspect_cell)   # raw `cases` untouched

# low_confidence: plausible-looking but doubtful counts. Kept separate from cases_clean so
# modelling can run with and without these weeks.
df["low_confidence"] = False
for dist, (a, b) in LOW_CONF.items():
    df.loc[(df.district == dist) & df.week_end.between(a, b), "low_confidence"] = True
print("low_confidence rows:", int(df.low_confidence.sum()))
df.to_csv(DST, index=False)

# ---------------------------------------------------------------- review output
flags = pd.DataFrame({"stale": w.index.isin(stale), "misallocated": w.index.isin(mis),
                      "spike": w.index.isin(spk)}, index=w.index)
flagged = flags[flags.any(axis=1)]
review = w.loc[flagged.index, CORE].assign(national=nat.loc[flagged.index])
review["prev_national"] = nat.shift(1).loc[flagged.index]
review["large_districts"] = n_big.loc[flagged.index]
review["repeated"] = n_rep.loc[flagged.index]
review["cells_masked"] = mask.loc[flagged.index].sum(axis=1)
review["type"] = flagged.apply(lambda r: ",".join(c for c in flagged.columns if r[c]), axis=1)
print(review.to_string())
print(f"\n{len(flagged)} suspect weeks ({len(stale)} stale, {len(mis)} misallocated, "
      f"{len(spk)} spike); {int(mask.values.sum())} district-week cells masked "
      f"of {mask.size} ({mask.values.mean():.2%})")
print("written:", DST)