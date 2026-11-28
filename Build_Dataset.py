"""
PHASE 1 - DATA RETRIEVAL ONLY.  No cleaning, no merging, no parsing of dates.
Everything is saved exactly as the source returned it, so the EDA notebook can
look at the data as it really is.

Cases:   denguedatahub::srilanka_weekly_data (26 RDHS divisions, weekly)
Climate: Open-Meteo historical API (free, no key), daily values per district
           temperature, relative humidity : ERA5-Land (~9 km)
           precipitation                  : ERA5 (~25 km)  [era5_land returns null for it]

Usage:
    pip install pandas pyreadr requests
    python Build_Dataset.py
Outputs (data/raw/):
    srilanka_weekly_data.rda   untouched download (commit this: freezes the data)
    cases_raw.csv              same table as CSV, columns/strings unchanged
    climate_daily.csv          daily climate, one row per district per day
    RETRIEVAL_LOG.txt          what was fetched, when, from where
"""
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyreadr
import requests

# TODO: replace "main" with a commit hash so the case data can never change under you
CASES_URL = "https://github.com/thiyangt/denguedatahub/raw/main/data/srilanka_weekly_data.rda"
METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

# Fixed climate date range (keeps caches valid between runs). Raise END to fetch newer data.
START, END = "2006-12-23", "2026-09-13"

SOURCES = {                      # model -> variables (fetched separately)
    "era5_land": ["temperature_2m_mean", "relative_humidity_2m_mean"],
    "era5": ["precipitation_sum"],
}

# Main town of each RDHS division (a point, not the polygon centroid -> say so in the report).
# Names match denguedatahub spelling exactly.
DISTRICTS = {
    "Ampara": (7.30, 81.67), "Anuradhapura": (8.31, 80.41), "Badulla": (6.99, 81.06),
    "Batticaloa": (7.73, 81.69), "Colombo": (6.93, 79.86), "Galle": (6.05, 80.22),
    "Gampaha": (7.09, 79.99), "Hambanthota": (6.12, 81.12), "Jaffna": (9.66, 80.01),
    "Kalmune": (7.41, 81.83), "Kalutara": (6.58, 79.96), "Kandy": (7.29, 80.63),
    "Kegalle": (7.25, 80.35), "Kilinochchi": (9.39, 80.40), "Kurunegala": (7.49, 80.36),
    "Mannar": (8.98, 79.90), "Matale": (7.47, 80.62), "Matara": (5.95, 80.54),
    "Monaragala": (6.87, 81.35), "Mullaitivu": (9.27, 80.81), "NuwaraEliya": (6.97, 80.78),
    "Polonnaruwa": (7.94, 81.00), "Puttalam": (8.04, 79.83), "Ratnapura": (6.68, 80.40),
    "Trincomalee": (8.59, 81.21), "Vavuniya": (8.75, 80.50),
}

RAW = Path("data/raw")


def get_cases() -> pd.DataFrame:
    r = requests.get(CASES_URL, timeout=60)
    r.raise_for_status()
    rda = RAW / "srilanka_weekly_data.rda"
    rda.write_bytes(r.content)
    df = list(pyreadr.read_r(str(rda)).values())[0]
    # guard: the district names must match our coordinate table, or climate would be wrong
    assert set(DISTRICTS) == set(df.district.unique()), (
        f"district name mismatch: {set(DISTRICTS) ^ set(df.district.unique())}")
    df.to_csv(RAW / "cases_raw.csv", index=False)
    return df


def fetch_daily(model: str, variables: list) -> pd.DataFrame:
    """Daily values for every district from one Open-Meteo model.
    Cached per district (start/end in the filename), paced to the free-tier limit,
    retried on rate limits and dropped connections, and fails loudly on null values."""
    cache = RAW / f"cache_{model}"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, (lat, lon) in DISTRICTS.items():
        f = cache / f"{name}_{START}_{END}.csv"
        if f.exists():
            frames.append(pd.read_csv(f, parse_dates=["date"]))
            print(f"  [{model}] {name}: cached")
            continue
        params = dict(latitude=lat, longitude=lon, start_date=START, end_date=END,
                      daily=",".join(variables), models=model, timezone="Asia/Colombo")
        r = None
        for attempt in range(8):
            try:
                r = requests.get(METEO_URL, params=params, timeout=120)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                wait = min(30 * (attempt + 1), 180)
                print(f"  [{model}] {name}: network error ({type(e).__name__}), "
                      f"retrying in {wait}s (attempt {attempt + 1}/8)")
                time.sleep(wait)
                continue
            if r.status_code != 429:
                break
            wait = int(r.headers.get("Retry-After", 65))
            print(f"  [{model}] {name}: rate-limited, waiting {wait}s (attempt {attempt + 1}/8)")
            time.sleep(wait)
        if r is None or r.status_code == 429:
            raise RuntimeError(f"[{model}] {name}: still failing; rerun later (cache is kept)")
        r.raise_for_status()
        d = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
        d["date"] = pd.to_datetime(d["date"])
        d["district"] = name
        nulls = d[variables].isna().sum()
        assert nulls.sum() == 0, f"[{model}] {name}: null values returned:\n{nulls[nulls > 0]}"
        d.to_csv(f, index=False)
        frames.append(d)
        print(f"  [{model}] {name}: {len(d)} days")
        time.sleep(6 * len(variables))      # stay under the per-minute limit
    return pd.concat(frames, ignore_index=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)

    print("Retrieving cases...")
    cases = get_cases()
    print(f"  {cases.shape[0]} rows x {cases.shape[1]} columns, {cases.district.nunique()} districts")
    print(cases.dtypes.to_string())
    print(cases.head(3).to_string())
    print(cases.tail(3).to_string())

    print("Retrieving climate...")
    clim = None
    for model, variables in SOURCES.items():
        d = fetch_daily(model, variables)
        clim = d if clim is None else clim.merge(d, on=["district", "date"],
                                                 how="outer", validate="one_to_one")
    clim.to_csv(RAW / "climate_daily.csv", index=False)
    print(f"  {len(clim)} daily rows, {clim.district.nunique()} districts, "
          f"{clim.date.min().date()} -> {clim.date.max().date()}")

    (RAW / "RETRIEVAL_LOG.txt").write_text(
        f"retrieved: {datetime.now():%Y-%m-%d %H:%M}\n"
        f"cases: {CASES_URL}\n  rows={len(cases)}\n"
        f"climate: {METEO_URL}\n  range={START}..{END}\n"
        f"  sources={SOURCES}\n  rows={len(clim)}\n")
    print("\nDone. Next: open the EDA notebook.")


if __name__ == "__main__":
    main()