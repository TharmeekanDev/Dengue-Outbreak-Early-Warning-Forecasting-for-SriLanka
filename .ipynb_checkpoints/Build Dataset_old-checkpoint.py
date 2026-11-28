"""
Build the district-week dengue + climate dataset for all Sri Lankan districts.

Cases:   denguedatahub::srilanka_weekly_data (26 RDHS divisions, weekly, Dec 2006 - present)
Climate: ERA5-Land reanalysis via Open-Meteo historical API (free, no key), daily -> weekly

Usage:
    pip install pandas pyreadr requests
    python build_dataset.py
Outputs:
    data/raw/cases_weekly.csv
    data/raw/climate_daily.csv
    data/processed/dengue_climate_weekly.csv
"""
import io
import time
from pathlib import Path

import pandas as pd
import pyreadr
import requests

CASES_URL = "https://github.com/thiyangt/denguedatahub/raw/main/data/srilanka_weekly_data.rda"
METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARS = ["temperature_2m_mean", "precipitation_sum", "relative_humidity_2m_mean"]

# Main town of each RDHS division (point location, not polygon centroid -> state this in the report).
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

RAW, PROC = Path("data/raw"), Path("data/processed")


def load_cases() -> pd.DataFrame:
    r = requests.get(CASES_URL, timeout=60)
    r.raise_for_status()
    tmp = RAW / "srilanka_weekly_data.rda"
    tmp.write_bytes(r.content)
    df = list(pyreadr.read_r(str(tmp)).values())[0]
    df["week_start"] = pd.to_datetime(df["start.date"], format="%m/%d/%Y")
    df["week_end"] = pd.to_datetime(df["end.date"], format="%m/%d/%Y")
    df = df.rename(columns={"year": "epi_year", "week": "epi_week"})
    df = df[["district", "epi_year", "epi_week", "week_start", "week_end", "cases"]]
    df[["epi_year", "epi_week", "cases"]] = df[["epi_year", "epi_week", "cases"]].astype(int)
    return df.sort_values(["district", "week_end"]).reset_index(drop=True)


def fetch_climate(start: str, end: str) -> pd.DataFrame:
    # Open-Meteo's free tier weights requests by size: ~20 years x 3 vars counts as
    # ~150 "calls", and the per-minute cap is 600 -> only ~4 districts/minute.
    # So: cache each district to disk (reruns resume), pace requests, back off on 429.
    cache = RAW / "climate_cache"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, (lat, lon) in DISTRICTS.items():
        f = cache / f"{name}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
            print(f"  {name}: cached")
            continue
        params = dict(latitude=lat, longitude=lon, start_date=start, end_date=end,
                      daily=",".join(DAILY_VARS), models="era5_land", timezone="Asia/Colombo")
        for attempt in range(6):
            r = requests.get(METEO_URL, params=params, timeout=120)
            if r.status_code != 429:
                break
            wait = int(r.headers.get("Retry-After", 65))
            print(f"  {name}: rate-limited, waiting {wait}s (attempt {attempt + 1}/6)")
            time.sleep(wait)
        r.raise_for_status()
        d = pd.DataFrame(r.json()["daily"])
        d["district"] = name
        d.to_csv(f, index=False)
        frames.append(d)
        print(f"  {name}: {len(d)} days")
        time.sleep(20)  # stay under the per-minute limit
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out.pop("time"))
    return out


def daily_to_weekly(cases: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    # Bulletin weeks run Saturday -> Friday; map each day to the bulletin week it falls in.
    weeks = cases[["district", "week_start", "week_end"]].drop_duplicates()
    m = clim.merge(weeks, on="district")
    m = m[(m["date"] >= m["week_start"]) & (m["date"] <= m["week_end"])]
    return (m.groupby(["district", "week_end"])
             .agg(temp_mean=("temperature_2m_mean", "mean"),
                  rain_total=("precipitation_sum", "sum"),
                  rh_mean=("relative_humidity_2m_mean", "mean"),
                  n_days=("date", "size"))
             .reset_index())


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)

    print("Loading cases...")
    cases = load_cases()
    cases.to_csv(RAW / "cases_weekly.csv", index=False)
    print(f"  {len(cases)} rows, {cases.district.nunique()} districts, "
          f"{cases.week_end.min().date()} -> {cases.week_end.max().date()}")

    print("Fetching climate (ERA5-Land)...")
    start = cases.week_start.min().strftime("%Y-%m-%d")
    end = min(cases.week_end.max(), pd.Timestamp.today() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    clim = fetch_climate(start, end)
    clim.to_csv(RAW / "climate_daily.csv", index=False)

    weekly = daily_to_weekly(cases, clim)
    df = cases.merge(weekly, on=["district", "week_end"], how="left")
    df.to_csv(PROC / "dengue_climate_weekly.csv", index=False)

    # Quick sanity checks
    print("\nRows:", len(df))
    print("Weeks missing climate:", df.temp_mean.isna().sum())
    print("Partial climate weeks (n_days < 7):", (df.n_days < 7).sum())
    cg = df[df.district.isin(["Colombo", "Gampaha"])].pivot(index="week_end", columns="district", values="rain_total")
    print("Colombo vs Gampaha rainfall identical weeks:", (cg.Colombo == cg.Gampaha).sum(), "of", len(cg))


if __name__ == "__main__":
    main()