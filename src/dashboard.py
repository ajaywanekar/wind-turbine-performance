"""Build results/dashboard.html: KPIs, power-curve scatter by status, monthly lost energy, model comparison."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
COLORS = {"Normal": "#9ecae1", "Underperforming": "#e6550d", "Stopped / downtime": "#d62728",
          "Curtailed / derated": "#9467bd", "Below cut-in": "#bdbdbd"}


def main():
    d = pd.read_csv(RES / "records_labelled.csv.gz")
    k = pd.read_csv(RES / "kpis.csv", index_col=0)["value"]
    bins = pd.read_csv(RES / "power_curve_bins.csv")
    comp = pd.read_csv(RES / "model_comparison.csv")
    status = pd.read_csv(RES / "status_summary.csv")
    monthly = pd.read_csv(RES / "monthly_lost_mwh.csv", index_col=0)

    s = d.sample(n=12000, random_state=0)
    f1 = go.Figure()
    for st, c in COLORS.items():
        g = s[s.status == st]
        f1.add_trace(go.Scattergl(x=g.wind, y=g.power, mode="markers", name=st, marker=dict(size=3, color=c, opacity=0.6)))
    th = d[["wind", "theory"]].assign(w=d.wind.round(1)).groupby("w").theory.mean()
    f1.add_trace(go.Scatter(x=th.index, y=th.values, name="Manufacturer curve", line=dict(color="black", dash="dash")))
    f1.add_trace(go.Scatter(x=bins.wind_bin_center_ms, y=bins.normal_power_kw, name="Learned normal curve (bins)",
                            line=dict(color="#08519c", width=3)))
    f1.update_layout(title="Power curve: every 10-minute record, coloured by status (12,000-point sample)",
                     xaxis_title="Wind speed (m/s)", yaxis_title="Active power (kW)", template="plotly_white", height=520,
                     legend=dict(orientation="h", y=-0.18))

    f2 = go.Figure()
    for st in [c for c in ["Stopped / downtime", "Underperforming", "Curtailed / derated"] if c in monthly.columns]:
        f2.add_trace(go.Bar(x=monthly.index, y=monthly[st], name=st, marker_color=COLORS[st]))
    f2.update_layout(barmode="stack", title="Energy lost per month vs manufacturer curve (MWh)", template="plotly_white",
                     xaxis=dict(title="Month (2018)", dtick=1), yaxis_title="MWh", height=400, legend=dict(orientation="h", y=-0.2))

    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wind Turbine Performance</title><script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>body{{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1100px;margin:0 auto;padding:16px;color:#222;background:#fff}}
.kpis{{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}} .k{{border:1px solid #ddd;border-radius:10px;padding:12px 16px;min-width:170px}}
.k b{{font-size:1.5em;display:block}} table{{border-collapse:collapse;margin:8px 0 24px;font-size:14px}}
td,th{{border:1px solid #ddd;padding:6px 10px;text-align:right}} th:first-child,td:first-child{{text-align:left}} .note{{color:#555;font-size:14px}}</style>
</head><body><h1>Wind Turbine Performance Analysis</h1>
<p class="note">One 3.6 MW turbine, 10-minute SCADA data for 2018 ({int(k.records):,} records). Rated power 3,600 kW, cut-in about 3.5 m/s, rated wind about 13 m/s.</p>
<div class="kpis"><div class="k"><b>{k.energy_mwh:,.0f} MWh</b>energy produced</div>
<div class="k"><b>{k.capacity_factor_pct:.1f}%</b>capacity factor</div>
<div class="k"><b>{k.turbine_availability_pct:.1f}%</b>availability when wind ≥ cut-in</div>
<div class="k"><b>{k.total_lost_mwh:,.0f} MWh</b>lost to stops, underperformance and curtailment</div>
<div class="k"><b>{k.data_availability_pct:.1f}%</b>SCADA data completeness</div></div>
<div id="f1"></div>{f1.to_html(full_html=False, include_plotlyjs=False)}
<h2>Where the energy was lost</h2>{status.to_html(index=False)}
{f2.to_html(full_html=False, include_plotlyjs=False)}
<h2>Expected-power model (trained Jan–Sep, tested Oct–Dec on normal operation)</h2>{comp.to_html(index=False)}
<p class="note">Underperformance = power more than {k.underperformance_threshold_kw:.0f} kW (robust 3σ of training residuals) below the
XGBoost expected power, below rated wind. Lost energy is measured against the manufacturer curve. Code: github.com/ajaywanekar/wind-turbine-performance</p>
</body></html>"""
    (RES / "dashboard.html").write_text(html, encoding="utf-8")
    print("wrote", RES / "dashboard.html")


if __name__ == "__main__":
    main()
