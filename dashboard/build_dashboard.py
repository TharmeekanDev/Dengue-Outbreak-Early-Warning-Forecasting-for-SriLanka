"""Build dashboard/dashboard.html from your own modelling notebook.

Run from anywhere:  python dashboard/build_dashboard.py
It runs the model cells of 05_Modelling_and_Evaluation_Sarima.ipynb, so the
dashboard matches the notebook. It also forecasts the 4 weeks after the last
week of data.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(ROOT)

nb = json.loads((ROOT / "05_Modelling_and_Evaluation_Sarima.ipynb").read_text(encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
ns = {}
for marker in ["# ---- settings", 'model_table.csv", parse_dates', "def build_frame", "def fourier", "def future_label"]:
    print("running:", marker)
    exec(next(s for s in code if marker in s), ns)

np, pd = ns["np"], ns["pd"]
T, R, C, THR = ns["T"], ns["R"], ns["C"], ns["THR"]
CORE3, H, Q, PARAMS = ns["CORE3"], ns["HORIZONS"], ns["QUANTILES"], ns["GBM_PARAMS"]
Reg, Cls = ns["HistGradientBoostingRegressor"], ns["HistGradientBoostingClassifier"]
METHODS = ns["METHODS"]


def num(x, d=1):
    return None if pd.isna(x) else round(float(x), d)


def day(x):
    return x.strftime("%Y-%m-%d")


print("forecasting beyond the last week of data")
last = {d: T[T.district == d].index[-1] for d in CORE3}
future = {d: {"origin": day(T.week_end[i]), "last_cases": num(T.y_filled[i]), "f": {m: [] for m in METHODS},
              "warn": {}} for d, i in last.items()}
for h in H:
    D = ns["build_frame"](h)
    tr = D[D.ok]
    level = Reg(**PARAMS).fit(tr[ns["FEATS_NOCL"]], np.log1p(tr.target))
    change = {n: (f, Reg(**PARAMS).fit(tr[f], np.log1p(tr.target) - np.log1p(tr.naive)))
              for n, f in ns["VARIANTS"].items()}
    for d, i in last.items():
        row, out = D.loc[[i]], future[d]["f"]
        ready = bool(row[ns["FEATS_ALL"]].notna().all(axis=1).iloc[0]) and not pd.isna(row.naive.iloc[0])
        for m in ["naive", "avg4", "seasonal"]:
            out[m].append(num(row[m].iloc[0]))
        out["gbm_level"].append(num(max(np.expm1(level.predict(row[ns["FEATS_NOCL"]]))[0], 0)) if ready else None)
        for n, (f, m) in change.items():
            out[n].append(num(max(np.expm1(np.log1p(row.naive.iloc[0]) + m.predict(row[f])[0]), 0)) if ready else None)

for d in CORE3:
    D = T[(T.district == d) & T.in_scope]
    y, X = np.log1p(D.cases_clean.to_numpy()), ns["fourier"](D.week_end)
    fit = ns["SARIMAX"](y, exog=X, order=ns["ARIMA_ORDER"], trend="c" if ns["ARIMA_ORDER"][1] == 0 else "n"
                        ).fit(disp=False, maxiter=200)
    ahead = pd.Series(pd.date_range(D.week_end.iloc[-1], periods=5, freq="7D")[1:])
    future[d]["f"]["sarima"] = [num(v) for v in np.expm1(fit.forecast(4, exog=ns["fourier"](ahead))).clip(0)]

# warnings for the latest week, using thresholds from all the data
for q in Q:
    thr_d = {d: ns["ylab"][T.district == d].dropna().quantile(q) for d in CORE3}
    thr = T.district.map(thr_d).to_numpy()
    lab = ns["future_label"](ns["ylab"], T.district, thr)
    X = T.copy()
    for c in ns["REL"]:
        X["rel_" + c] = X[c] - np.log1p(thr)
    tr = ns["feat_ok"] & ~np.isnan(lab) & (T.y_filled.to_numpy() < thr)
    ytr = lab[tr].astype(int)
    w = np.where(ytr == 1, len(ytr) / (2 * ytr.sum()), len(ytr) / (2 * (len(ytr) - ytr.sum())))
    probs = {}
    for n, f in ns["VARIANTS"].items():
        cols = f + ["rel_" + c for c in ns["REL"]]
        m = Cls(**PARAMS).fit(X.loc[tr, cols], ytr, sample_weight=w)
        probs[n] = {d: m.predict_proba(X.loc[[i], cols])[0, 1] for d, i in last.items()}
    for d, i in last.items():
        sar = [v for v in future[d]["f"]["sarima"] if v is not None]
        future[d]["warn"][str(int(q * 100))] = {
            "thr": num(thr_d[d]), "already": bool(T.y_filled[i] >= thr_d[d]),
            "gbm_all": num(probs["gbm_all"][d], 3), "gbm_nocl": num(probs["gbm_nocl"][d], 3),
            "rule": num(T.y_filled[i] / thr_d[d], 3), "sarima": num(max(sar) / thr_d[d], 3)}

data = {"districts": CORE3, "years": sorted(int(y) for y in R.fold.unique()), "actual": {}, "rows": {}, "cls": {},
        "thr": {f"{int(q * 100)}|{y}|{d}": num(v) for (q, y, d), v in THR.items()}, "future": future}
for d in CORE3:
    a = T[(T.district == d) & (T.week_end >= f"{min(data['years'])}-01-01")]
    data["actual"][d] = [[day(w), num(c)] for w, c in zip(a.week_end, a.cases_clean)]
    for h in H:
        r = R[(R.district == d) & (R.h == h)].sort_values("target_week")
        data["rows"][f"{d}|{h}"] = [
            [day(x.week_end), day(x.target_week), num(x.target), int(x.low_conf), int(x.fold)]
            + [num(getattr(x, m)) for m in METHODS] for x in r.itertuples()]
    for q in Q:
        c = C[(C.district == d) & (C.q == q)].sort_values("week_end")
        data["cls"][f"{d}|{int(q * 100)}"] = [
            [day(x.week_end), int(x.label), num(x.p_gbm_all, 3), num(x.p_gbm_nocl, 3), num(x.s_rule, 3),
             num(x.s_sarima, 3), int(x.fold)] for x in c.itertuples()]
data["methods"] = METHODS

page = (HERE / "template.html").read_text(encoding="utf-8")
(HERE / "dashboard.html").write_text(page.replace("/*DATA*/null", json.dumps(data, allow_nan=False)), encoding="utf-8")
print("wrote", HERE / "dashboard.html")
