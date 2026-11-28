"""
Build the district-week dengue + climate dataset for all Sri Lankan districts.

Cases:   denguedatahub::srilanka_weekly_data (26 RDHS divisions, weekly, Dec 2006 - present)
Climate: Open-Meteo historical API (free, no key), daily -> weekly
           - temperature, relative humidity: ERA5-Land (~9 km)
           - precipitation: ERA5 (~25 km); era5_land returns null for precipitation

Usage:
    pip install pandas pyreadr requests
    python Build_Dataset.py
Outputs:
    data/raw/cases_weekly.csv
    data/raw/climate_daily.csv
    data/processed/dengue_climate_weekly.csv
"""
import time
from pathlib import Path

import pandas as pd
import pyreadr
import requests

# TODO: pin to a commit hash (replace "main") so the case data is reproducible
CASES_URL = "https://github.com/thiyangt/denguedatahub/raw/main/data/srilanka_weekly_data.rda"
METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

# (model, variables) -> fetched separately because era5_land has no precipitation
SOURCES = {
    "era5_land": ["temperature_2m_mean", "relative_humidity_2m_mean"],
    "era5": ["precipitation_sum"],
}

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


def parse_dates(s: pd.Series) -> pd.Series:
    """Source mixes MM/DD/YYYY (older rows) and YYYY-MM-DD (newer rows).
    Try each format explicitly; fail loudly if anything matches neither."""
    s = s.astype(str).str.strip()
    out = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    out = out.fillna(pd.to_datetime(s, format="%m/%d/%Y", errors="coerce"))
    bad = s[out.isna()].unique()
    assert len(bad) == 0, f"unparseable dates: {bad[:10]}"
    return out


def load_cases() -> pd.DataFrame:
    r = requests.get(CASES_URL, timeout=60)
    r.raise_for_status()
    tmp = RAW / "srilanka_weekly_data.rda"
    tmp.write_bytes(r.content)
    df = list(pyreadr.read_r(str(tmp)).values())[0]
    df["week_start"] = parse_dates(df["start.date"])
    df["week_end"] = parse_dates(df["end.date"])
    df = df.rename(columns={"year": "epi_year", "week": "epi_week"})
    df = df[["district", "epi_year", "epi_week", "week_start", "week_end", "cases"]]
    assert df.cases.notna().all(), "missing case counts in source data"
    df[["epi_year", "epi_week", "cases"]] = df[["epi_year", "epi_week", "cases"]].astype(int)
    assert set(DISTRICTS) == set(df.district.unique()), (
        f"district name mismatch: {set(DISTRICTS) ^ set(df.district.unique())}")
    return df.sort_values(["district", "week_end"]).reset_index(drop=True)


def fetch_daily(model: str, variables: list, start: str, end: str) -> pd.DataFrame:
    """Daily values for every district from one Open-Meteo model.
    Cached per district (date range in filename, so changing it never reuses stale files);
    paces requests and backs off on 429. Fails loudly on null values."""
    cache = RAW / f"cache_{model}"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, (lat, lon) in DISTRICTS.items():
        f = cache / f"{name}_{start}_{end}.csv"
        if f.exists():
            frames.append(pd.read_csv(f, parse_dates=["date"]))
            print(f"  [{model}] {name}: cached")
            continue
        params = dict(latitude=lat, longitude=lon, start_date=start, end_date=end,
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
            raise RuntimeError(f"[{model}] {name}: still failing after retries; "
                               f"rerun later (cached districts are kept)")
        r.raise_for_status()
        d = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
        d["date"] = pd.to_datetime(d["date"])
        d["district"] = name
        nulls = d[variables].isna().sum()
        assert nulls.sum() == 0, f"[{model}] {name}: null values returned:\n{nulls[nulls > 0]}"
        d.to_csv(f, index=False)
        frames.append(d)
        print(f"  [{model}] {name}: {len(d)} days")
        time.sleep(6 * len(variables))  # stay under the free-tier per-minute limit
    return pd.concat(frames, ignore_index=True)


def daily_to_weekly(cases: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    # Map each day to the bulletin week it falls in. merge_asof avoids a huge cross join.
    # Bulletin weeks are mostly Saturday-Friday but a few are 5 or 7 days long, so each
    # row's own start/end dates are used (never assume 7 days).
    weeks = (cases[["district", "week_start", "week_end"]]
             .drop_duplicates().sort_values("week_start"))
    m = pd.merge_asof(clim.sort_values("date"), weeks, left_on="date", right_on="week_start",
                      by="district", direction="backward")
    m = m[m["date"] <= m["week_end"]]
    return (m.groupby(["district", "week_end"])
             .agg(temp_mean=("temperature_2m_mean", "mean"),
                  rain_total=("precipitation_sum", lambda s: s.sum(min_count=1)),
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

    # Climate range: from the earliest bulletin day to a week before today (archive lag)
    start = cases.week_start.min().strftime("%Y-%m-%d")
    end = min(cases.week_end.max(), pd.Timestamp.today().normalize() - pd.Timedelta(days=7)
              ).strftime("%Y-%m-%d")

    # Keep only weeks fully covered by the climate archive (no partial trailing week)
    n_before = len(cases)
    cases = cases[cases.week_end <= pd.Timestamp(end)].reset_index(drop=True)
    print(f"  dropped {n_before - len(cases)} rows ending after {end}; "
          f"using weeks up to {cases.week_end.max().date()}")

    print("Fetching climate...")
    clim = None
    for model, variables in SOURCES.items():
        d = fetch_daily(model, variables, start, end)
        clim = d if clim is None else clim.merge(d, on=["district", "date"],
                                                 how="outer", validate="one_to_one")
    assert clim[sum(SOURCES.values(), [])].notna().all().all(), "gaps in daily climate"
    clim.to_csv(RAW / "climate_daily.csv", index=False)

    weekly = daily_to_weekly(cases, clim)
    df = cases.merge(weekly, on=["district", "week_end"], how="left", validate="one_to_one")
    df["expected_days"] = (df.week_end - df.week_start).dt.days + 1
    df["rain_per_day"] = df.rain_total / df.n_days      # comparable across irregular weeks
    df["irregular_week"] = df.expected_days != 7
    df.to_csv(PROC / "dengue_climate_weekly.csv", index=False)

    # Quick sanity checks (run sanity_checks.py for the full set)
    print("\nRows:", len(df))
    print("Weeks missing climate:", df[["temp_mean", "rain_total", "rh_mean"]].isna().any(axis=1).sum())
    print("Weeks where n_days != expected_days:", (df.n_days != df.expected_days).sum())
    print("Irregular-length bulletin weeks:", int(df.irregular_week.sum()))
    print("Zero-rain weeks: {:.1%}".format((df.rain_total == 0).mean()))
    rain = df.pivot(index="week_end", columns="district", values="rain_total")
    cols = list(rain.columns)
    same = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:] if rain[a].equals(rain[b])]
    print("District pairs with identical weekly rainfall (shared ERA5 grid cell):", same or "none")


if __name__ == "__main__":
    main()