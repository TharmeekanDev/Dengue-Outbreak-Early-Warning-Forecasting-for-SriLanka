# Dengue outbreak early-warning forecasting, Sri Lanka
CS5998 capstone project.

Forecasts weekly dengue cases 1 to 4 weeks ahead for **Colombo, Gampaha and Kandy**, and warns when a district
may cross its outbreak threshold in the next 4 weeks.

| | |
|---|---|
| Problem type | Time series forecasting and binary classification (outbreak warning) |
| Data type | Weekly case counts and daily climate (time series, tabular features) |
| Techniques | Gradient boosting, SARIMA-style model, simple baselines |
| System | Notebook pipeline and an offline HTML dashboard |

## Architecture
```mermaid
flowchart LR
    A[denguedatahub<br>weekly cases] --> C[Build_Dataset.py<br>data/raw]
    B[Open-Meteo<br>daily climate] --> C
    C --> D[02 EDA and validation]
    D --> E[03 Cleaning rules]
    E --> F[04 Features and thresholds<br>model_table.csv]
    F --> G[05 Models and walk-forward evaluation]
    G --> H[06 Improvements and data delay]
    G --> I[dashboard/build_dashboard.py]
    I --> J[dashboard.html]
```

## How to run
```
pip install -r requirements.txt
python Build_Dataset.py          # only if you need to download the data again
```
Then run the notebooks in order from the project root: `02`, `03`, `04`, `05_Modelling_and_Evaluation_Sarima`, `06`.
Build the dashboard with `python dashboard/build_dashboard.py` and open `dashboard/dashboard.html`.

`Build_Dataset.py` downloads the latest case file, so running it again can change the results.

## Data
- **Cases:** `denguedatahub` R package (Thiyanga S. Talagala), compiled from the Weekly Epidemiological Reports of the
  Epidemiology Unit, Ministry of Health, Sri Lanka.
- **Climate:** Open-Meteo historical API. Temperature and humidity from ERA5-Land, rainfall from ERA5,
  taken at one point (main town) per district.

## Evaluation
Walk-forward by year (test years 2017 to 2026). Each year's model is trained only on earlier data.

| Mean absolute error (cases per week) | 1 wk | 2 wk | 3 wk | 4 wk |
|---|---:|---:|---:|---:|
| Same as this week | 40.1 | 52.3 | 68.6 | 83.4 |
| SARIMA-style | 44.5 | 56.8 | 68.7 | 78.7 |
| Gradient boosting, no climate | 41.9 | 50.6 | 63.9 | 76.6 |
| Gradient boosting, with climate | 39.6 | 48.8 | 58.4 | 67.7 |

Source: notebook 05. Notebook 06 gives slightly different values because it scores a slightly different set of rows.

With case and climate data 2 weeks late, the 4-week error is 84.1, against 105.5 for the latest known count (notebook 06).

## Limitations
- Outbreak warnings are weak: at the 90th percentile, the climate model is about level with a simple threshold rule.
- Large peaks are under-forecast.
- Little or no gain over "same as this week" at 1 week ahead.
- The gradient boosting model overfits: its gain is much larger on training data than on unseen years.
- Case counts are extracted automatically from reports and are not verified here, particularly for 2022.
- Three districts only. The system supports, and does not replace, public health judgement.

## Use of AI tools
TODO: edit so that this is accurate and matches your course rules.
Claude was used to help write the dashboard, notebook 06, the `repo_approach` notebooks and a first draft of this documentation.

## Related work
`repo_approach/` applies the method of an earlier University of Peradeniya project to this data, for comparison:
[cepdnaclk/e18-4yp](https://github.com/cepdnaclk/e18-4yp-Dengue-outbreak-prediction-in-Sri-Lanka-using-machine-learning-techniques).
