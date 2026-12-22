# Report notes (check every number against your own run before submitting)

## Results to report (3 districts, 2017-2026, errors in cases per week)
- 4 weeks ahead: MAE 69.3 (gradient boosting) vs 83.8 (same as this week), about 17% better.
- 1 week ahead: no meaningful gain over "same as this week".
- Extra neighbour features, training on all areas, other settings and blending with SARIMA changed MAE very little.
- Warnings (90th percentile): choosing method and cut-off from earlier years raised recall from 0.58 to 0.75,
  but precision fell from 0.33 to 0.29. F1 did not improve (0.42; the simple rule scores 0.43).
- Exploratory only: training the warning model on all areas gave PR-AUC 0.46 vs 0.36. It was noticed after
  seeing the test years, so it is not an unbiased result.
- Data 2 weeks late: model MAE at 4 weeks ahead 84.0 vs 105.5 for the latest known value.

## Limitations (draft text)
Modelling covers Colombo, Gampaha and Kandy only. Case counts come from the denguedatahub R package, compiled
from the Epidemiology Unit's Weekly Epidemiological Reports by automated extraction, and may contain errors,
particularly in 2022. Climate variables are Open-Meteo ERA5 reanalysis estimates. Peak weeks are substantially
under-forecast. Outbreak warnings produce many false alarms and should support, not replace, expert judgement.

## Check before submitting
- [ ] 2022 national total in your data is 31,674. Compare with the Epidemiology Unit's figure.
- [ ] Week ending 16 September 2022 shows 53 cases (neighbouring weeks: 537 and 629). Check that report.
- [ ] One week each in January and June 2022 against the official report, for the three districts.
- [ ] Neighbouring districts listed in notebook 06 (entered by hand) against a map.
- [ ] If you change any data, re-run notebooks 03 to 06 and the dashboard, then update the numbers above.
