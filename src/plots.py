"""Static charts for the README (docs/): power curve by status, and lost energy per month."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
COLORS = {"Normal": "#9ecae1", "Underperforming": "#e6550d", "Stopped / downtime": "#d62728",
          "Curtailed / derated": "#9467bd", "Below cut-in": "#bdbdbd"}
LOSSES = ["Stopped / downtime", "Underperforming", "Curtailed / derated"]


def main():
    d = pd.read_csv(RES / "records_labelled.csv.gz")
    bins = pd.read_csv(RES / "power_curve_bins.csv")
    monthly = pd.read_csv(RES / "monthly_lost_mwh.csv", index_col=0)
    s = d.sample(n=12000, random_state=0)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    for st, c in COLORS.items():
        g = s[s.status == st]
        a1.scatter(g.wind, g.power, s=3, color=c, alpha=0.6, label=st, rasterized=True)
    th = d.assign(w=d.wind.round(1)).groupby("w").theory.mean()
    a1.plot(th.index, th.values, color="black", ls="--", lw=1.4, label="Manufacturer curve")
    a1.plot(bins.wind_bin_center_ms, bins.normal_power_kw, color="#08519c", lw=2.5, label="Learned curve (method of bins)")
    a1.set_xlabel("Wind speed (m/s)")
    a1.set_ylabel("Active power (kW)")
    a1.set_title("Every 10-minute record, coloured by status (12,000-point sample)", fontsize=10)
    a1.legend(fontsize=8, markerscale=4, loc="lower right")
    a1.grid(alpha=0.25)

    bottom = None
    for st in [c for c in LOSSES if c in monthly.columns]:
        a2.bar(monthly.index, monthly[st], bottom=bottom, color=COLORS[st], label=st)
        bottom = monthly[st] if bottom is None else bottom + monthly[st]
    a2.set_xticks(monthly.index)
    a2.set_xlabel("Month (2018)")
    a2.set_ylabel("Lost energy (MWh)")
    a2.set_title("Energy lost per month vs manufacturer curve", fontsize=10)
    a2.legend(fontsize=8)
    a2.grid(alpha=0.25, axis="y")

    fig.suptitle("3.6 MW wind turbine: where the energy was lost (one year of SCADA data)", fontsize=11)
    fig.tight_layout()
    out = ROOT / "docs" / "overview.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
