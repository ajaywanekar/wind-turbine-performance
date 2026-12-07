# Wind Turbine Performance Analysis from SCADA Data

Finds where a wind turbine loses energy, using one year of 10-minute SCADA data (wind speed, wind direction and active power) from a **3.6 MW turbine** (2018, 50,530 records). It does four things:

1. Learns the turbine's real power curve.
2. Builds an expected-power model.
3. Labels every record as normal, underperforming, stopped or curtailed.
4. Estimates the energy lost in each case.

**Live dashboard:** https://ajaywanekar.github.io/wind-turbine-performance/results/dashboard.html

![Power curve coloured by status, and lost energy per month](docs/overview.png)

## Results

| KPI | Value |
|---|---|
| Energy produced | **11,013 MWh** |
| Capacity factor | **34.9%** (36.3% counting only the hours with data) |
| Availability (when wind ≥ cut-in) | **94.3%** |
| Energy lost to stops, underperformance and curtailment | **806 MWh**: stops 461, underperformance 293, curtailment 52 |
| SCADA data completeness | 96.1%, with 2,030 of 52,560 records missing |

**Expected-power model** (trained Jan–Sep, tested Oct–Dec on normal operation; a time split, not a random one):

| Model | RMSE (kW) | MAE (kW) |
|---|---|---|
| Manufacturer curve | 195.5 | 136.1 |
| Bin curve learned from data | 134.2 | 90.5 |
| **XGBoost (wind speed + direction)** | **119.2** | **81.7** |

## Observations

- **The turbine's real curve sits slightly right of the manufacturer curve,** so it delivers less than spec at the same wind speed even in normal operation. Over the year, output was 87.6% of what the manufacturer curve predicts.
- **Most stop-related losses happened in January, February and December.** Winter stops in high wind can come from icing, storms or planned maintenance. Confirming the cause needs the turbine's alarm and O&M logs, which are not in this dataset.
- **Adding wind direction cuts the expected-power error by about 11%** compared with the learned curve alone (119 vs 134 kW RMSE). Direction matters through terrain and wake effects.

## Method

1. **Learned power curve:** the IEC 61400-12-1 style method of bins (0.5 m/s). It uses the median power per bin and repeatedly drops points more than 3 robust standard deviations (MAD) below the bin median, so stops and faults don't drag the curve down.
2. **Expected-power model:** XGBoost on wind speed plus the sine and cosine of wind direction, trained only on normal operation.
3. **Labels for each 10-minute record:**
   - **Below cut-in:** wind under 3.5 m/s.
   - **Stopped / downtime:** wind at or above cut-in, but power at or below 10 kW.
   - **Curtailed / derated:** wind at or above rated (13 m/s), but power under 90% of rated.
   - **Underperforming:** below rated wind, with power more than 183 kW below expected. The 183 kW threshold is a robust 3σ of the training residuals.
4. **Lost energy:** the manufacturer-curve power minus actual power, summed over the non-normal records.

## Limitations

- **One turbine, one year, no alarm logs.** The labels are based on the data and need checking against O&M records.
- **No air-density or turbulence correction.** IEC power-curve testing also normalises for air density.
- **The headline capacity factor counts the hours with missing data as zero output.** Counting only the recorded hours gives 36.3%; the true value lies between the two.

## Data and run

Data: the public "Wind Turbine SCADA Dataset" (Kaggle, berkerisen; columns: Date/Time, LV ActivePower (kW), Wind Speed (m/s), Theoretical_Power_Curve (KWh), Wind Direction). Put `T1.csv` in `data_raw/`. It is not stored in this repo.

```
pip install -r requirements.txt
python src/analyze.py      # -> results/*.csv
python src/dashboard.py    # -> results/dashboard.html
python src/plots.py        # -> docs/overview.png
pip install pytest && pytest -q   # unit tests (no data needed)
```

Tests run automatically on GitHub Actions for every push.

Author: Ajay Devidas Wanekar (M.Tech Energy Science and Technology, IIT Hyderabad; B.E. Electrical Engineering). Licence: MIT.
