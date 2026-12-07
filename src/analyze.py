"""Wind turbine performance analysis from 10-minute SCADA data (one 3.6 MW turbine, Turkey, 2018).

Steps
1. Learn the turbine's real "normal" power curve with the IEC-style method of bins (0.5 m/s bins),
   removing stops and outliers iteratively (median and MAD per bin).
2. Train an ML model of normal power (wind speed + wind direction) on Jan-Sep and test it on Oct-Dec,
   compared with the bin curve and the manufacturer's theoretical curve.
3. Label every 10-minute record: below cut-in, stopped, curtailed/derated, underperforming or normal.
4. Estimate energy lost per category against the manufacturer's curve, by month.
Outputs go to results/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RATED_KW = 3600.0
CUT_IN = 3.5          # m/s: manufacturer curve gives ~50 kW at 3.5 m/s
RATED_WS = 13.0       # m/s: manufacturer curve reaches ~3600 kW at 13 m/s
STOP_KW = 10.0
H = 10 / 60           # hours per record


def load():
    d = pd.read_csv(ROOT / "data_raw" / "T1.csv", encoding="utf-8-sig")
    d.columns = ["time", "power", "wind", "theory", "direction"]
    d["time"] = pd.to_datetime(d.time, format="%d %m %Y %H:%M")
    d["month"] = d.time.dt.month
    return d


def bin_curve(d, width=0.5, rounds=3, k=3.0):
    """Median power per wind-speed bin, iteratively dropping points far below the bin median."""
    keep = (d.wind >= CUT_IN) & (d.power > STOP_KW)
    bins = np.arange(0, 26, width)
    for _ in range(rounds):
        g = d[keep].groupby(pd.cut(d[keep].wind, bins), observed=True).power
        med, mad = g.median(), g.apply(lambda s: np.median(np.abs(s - s.median())))
        b = pd.cut(d.wind, bins)
        lo = b.map(med - k * 1.4826 * mad).astype(float)
        keep = keep & (d.power >= lo.fillna(-np.inf))
    centers = np.array([iv.mid for iv in med.index])
    return centers, med.values, keep


def features(d):
    rad = np.deg2rad(d.direction)
    return pd.DataFrame({"wind": d.wind, "dir_sin": np.sin(rad), "dir_cos": np.cos(rad)})


def main():
    d = load()
    RES.mkdir(exist_ok=True)
    expected_rows = int((d.time.max() - d.time.min()).total_seconds() / 600) + 1

    centers, med, normal = bin_curve(d)
    d["bin_curve_kw"] = np.interp(d.wind, centers, med, left=0, right=med[-1])
    d.loc[d.wind < CUT_IN, "bin_curve_kw"] = 0

    # ML model of normal power, trained on Jan-Sep, tested on Oct-Dec (time split, no shuffling)
    train = d[normal & (d.month <= 9)]
    test = d[normal & (d.month >= 10)]
    model = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=0)
    model.fit(features(train), train.power)
    d["ml_expected_kw"] = np.clip(model.predict(features(d)), 0, RATED_KW)
    d.loc[d.wind < CUT_IN, "ml_expected_kw"] = 0
    comp = []
    for name, col in [("Manufacturer curve", "theory"), ("Bin curve (Jan-Sep data)", None), ("XGBoost (wind + direction)", "ml_expected_kw")]:
        if col is None:
            c2, m2, _ = bin_curve(d[d.month <= 9])
            pred = np.interp(test.wind, c2, m2, left=0, right=m2[-1])
        else:
            pred = d.loc[test.index, col]
        comp.append({"model": name, "rmse_kw": np.sqrt(mean_squared_error(test.power, pred)),
                     "mae_kw": mean_absolute_error(test.power, pred)})
    comp = pd.DataFrame(comp).round(1)
    comp.to_csv(RES / "model_comparison.csv", index=False)

    # Underperformance threshold from training residuals (robust 3-sigma)
    resid = train.power - d.loc[train.index, "ml_expected_kw"]
    thr = 3 * 1.4826 * np.median(np.abs(resid - np.median(resid)))

    status = np.full(len(d), "Normal", dtype=object)
    status[d.wind < CUT_IN] = "Below cut-in"
    running = d.wind >= CUT_IN
    status[running & (d.power <= STOP_KW)] = "Stopped / downtime"
    curtailed = running & (d.wind >= RATED_WS) & (d.power > STOP_KW) & (d.power < 0.9 * RATED_KW)
    status[curtailed] = "Curtailed / derated"
    under = running & (d.wind < RATED_WS) & (d.power > STOP_KW) & (d.power < d.ml_expected_kw - thr)
    status[under] = "Underperforming"
    d["status"] = status

    d["lost_kwh"] = np.clip(d.theory - d.power, 0, None) * H
    d.loc[d.status.isin(["Below cut-in", "Normal"]), "lost_kwh"] = 0
    lost = d.groupby("status").agg(records=("power", "size"), share=("power", lambda s: len(s) / len(d)),
                                   lost_mwh=("lost_kwh", lambda s: s.sum() / 1000))
    lost.round(3).to_csv(RES / "status_summary.csv")
    monthly = d.pivot_table(index="month", columns="status", values="lost_kwh", aggfunc="sum", fill_value=0) / 1000
    monthly.round(1).to_csv(RES / "monthly_lost_mwh.csv")

    energy_mwh = d.power.clip(lower=0).sum() * H / 1000
    theory_mwh = d.theory.sum() * H / 1000
    hours = expected_rows * H
    kpi = {
        "records": len(d), "expected_records": expected_rows, "data_availability_pct": 100 * len(d) / expected_rows,
        "energy_mwh": energy_mwh, "manufacturer_curve_energy_mwh": theory_mwh,
        "performance_ratio_pct": 100 * energy_mwh / theory_mwh,
        "capacity_factor_pct": 100 * energy_mwh / (RATED_KW / 1000 * hours),
        "capacity_factor_recorded_hours_pct": 100 * energy_mwh / (RATED_KW / 1000 * len(d) * H),
        "turbine_availability_pct": 100 * (1 - (d.status == "Stopped / downtime").sum() / running.sum()),
        "underperformance_threshold_kw": thr,
        "total_lost_mwh": d.lost_kwh.sum() / 1000,
    }
    pd.Series(kpi).round(2).to_csv(RES / "kpis.csv", header=["value"])
    pd.DataFrame({"wind_bin_center_ms": centers, "normal_power_kw": med}).round(1).to_csv(RES / "power_curve_bins.csv", index=False)
    d.to_csv(RES / "records_labelled.csv.gz", index=False, compression="gzip")

    print(pd.Series(kpi).round(2).to_string(), "\n")
    print("Normal-power model, tested on Oct-Dec (kW):\n", comp.to_string(index=False), "\n")
    print(lost.round(3).to_string())


if __name__ == "__main__":
    main()
