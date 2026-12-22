# Reproducibility checklist (CS5998 Appendix A)
Tick an item only after you have checked it yourself.

## Code and environment
- [ ] Dependencies listed: `requirements.txt`. Pin the unpinned ones; in a notebook run
      `import pandas, matplotlib, statsmodels, requests, pyreadr; [(m.__name__, m.__version__) for m in (pandas, matplotlib, statsmodels, requests, pyreadr)]`
- [ ] Hardware: CPU ______, RAM ______, GPU not used
- [ ] Random seeds: `random_state=0` for gradient boosting (notebooks 05 and 06)

## Data
- [ ] Availability: both sources are public (see README). The raw files are in `data/raw`
- [ ] Retrieval date: see `data/raw/RETRIEVAL_LOG.txt`
- [ ] Case file version: `Build_Dataset.py` still downloads from `main`. Pin a commit hash (its TODO) and check the file matches yours
- [ ] Splits: walk-forward, one fold per test year 2017-2026, training only on earlier data. No separate validation set in notebook 05;
      notebook 06 picks settings from earlier years (2015 onwards)
- [ ] Preprocessing: cleaning rules in notebook 03; data cut at 2026-08-16; modelling from 2010-01-01; gaps of up to 3 weeks carried forward

## Model and training
- [ ] Gradient boosting: scikit-learn HistGradientBoosting, max_iter=250, learning_rate=0.05, max_depth=3,
      min_samples_leaf=20, l2_regularization=1.0. Batch size and epochs do not apply
- [ ] Target: change in log(1 + cases) from this week
- [ ] SARIMA-style: ARIMA(1,1,1) on log cases with 2 annual sine/cosine pairs
- [ ] Warning: classifier with balanced class weights, cut-off 0.5; thresholds are each district's 90th and 95th percentiles of earlier weeks
- [ ] Features: case lags 0-3 weeks, rolling means, climate lags 0-8 weeks, season terms (notebook 04)
