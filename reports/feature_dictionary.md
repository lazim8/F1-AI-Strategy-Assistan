# Feature Dictionary: F1-AI Race Strategy ML Dataset

This document provides complete technical specifications for all raw and engineered features present in the processed machine-learning dataset (`data/processed/f1_ml_dataset.parquet`).

---

## 📊 Dataset Schema Overview

Target Target Column: `LapTimeSeconds` (Continuous Float - Predicted Next Lap Time)

| Feature Name | Data Type | Source | Feature Group | Description & Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `Season` | `int64` | Raw FastF1 | Session | Championship season year (e.g. 2022, 2023, 2024). |
| `RoundNumber` | `int64` | Raw FastF1 | Session | Official FIA round number in the championship calendar. |
| `EventName` | `string` | Raw FastF1 | Session | Name of the Grand Prix (e.g., 'Bahrain Grand Prix'). |
| `Driver` | `string` | Raw FastF1 | Driver | 3-letter driver code (e.g., 'VER', 'HAM', 'LEC'). |
| `DriverNumber` | `string` | Raw FastF1 | Driver | Official car number assigned to driver. |
| `Team` | `string` | Raw FastF1 | Driver | Constructor/team name (e.g., 'Red Bull Racing', 'Ferrari'). |
| `LapNumber` | `int64` | Raw FastF1 | Timing | Current lap completed by driver in the race. |
| `LapTimeSeconds` | `float64` | Raw FastF1 | **Target** | Total lap duration in seconds. Primary target for ML models. |
| `Sector1TimeSeconds` | `float64` | Raw FastF1 | Sector | Time taken to complete Sector 1 (seconds). |
| `Sector2TimeSeconds` | `float64` | Raw FastF1 | Sector | Time taken to complete Sector 2 (seconds). |
| `Sector3TimeSeconds` | `float64` | Raw FastF1 | Sector | Time taken to complete Sector 3 (seconds). |
| `StintNumber` | `int64` | FastF1 / Eng | Tyre | Current tyre stint index (1 for starting stint, 2 for post-pit 1, etc.). |
| `Compound` | `string` | Raw FastF1 | Tyre | Nominal tyre compound name ('SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET'). |
| `CompoundHardness` | `int64` | Engineered | Tyre | Numeric hardness scale: `WET=1`, `INTERMEDIATE=2`, `SOFT=3`, `MEDIUM=4`, `HARD=5`. |
| `TyreAge` | `float64` | FastF1 / Eng | Tyre | Number of laps driven on current tyre set (`TyreLife`). Key predictor for thermal degradation. |
| `FreshTyre_Flag` | `int64` | FastF1 / Eng | Tyre | Binary indicator (1 if new tyre set fitted, 0 if scrubbed/used set). |
| `Position` | `float64` | Raw FastF1 | Strategy | Driver's track position at the end of the lap. |
| `TrackStatus` | `string` | Raw FastF1 | Session | FIA track status flag ('1' = Green Flag, '4' = SC, '6' = VSC). Cleaned dataset filters non-green flag laps. |
| `IsPitLap` | `boolean` | FastF1 / Eng | Pit | True if lap contains pit entrance (`PitInTime`) or pit exit (`PitOutTime`). |
| `FuelWeightProxy` | `float64` | Engineered | Vehicle | Linear proxy for remaining fuel load (`1.0 - (LapNumber / RaceMaxLaps)`). Captures car mass reduction (~0.3s/lap pace gain). |
| `RaceProgressRatio` | `float64` | Engineered | Strategy | Fraction of race completed (`LapNumber / RaceMaxLaps`). |
| `RollingAvgLapTime_3` | `float64` | Engineered | Pace | 3-lap moving average of lap times within current stint. Measures baseline driver pace. |
| `RollingStdLapTime_3` | `float64` | Engineered | Pace | 3-lap rolling standard deviation of lap times. Measures pace consistency and traffic disruption. |
| `PaceDeltaToSessionMedian`| `float64` | Engineered | Relative Pace| Difference between driver lap time and median grid lap time on that lap. Captures relative competitiveness. |
| `PaceDeltaToDriverBest` | `float64` | Engineered | Relative Pace| Difference between current lap time and driver's personal best lap time in session. Measures tyre cliff / pace drop. |
| `AirTemp` | `float64` | Weather | Environment| Ambient air temperature in Celsius. |
| `TrackTemp` | `float64` | Weather | Environment| Track surface temperature in Celsius. Direct influence on tyre degradation. |
| `TrackTempDelta` | `float64` | Engineered | Environment| Temperature gradient (`TrackTemp - AirTemp`). |
| `Humidity` | `float64` | Weather | Environment| Relative air humidity percentage. |
| `Pressure` | `float64` | Weather | Environment| Atmospheric pressure (mbar). |
| `WindSpeed` | `float64` | Weather | Environment| Wind velocity (m/s). |
| `Compound_SOFT` | `int64` | Engineered | One-Hot | 1 if compound is SOFT, 0 otherwise. |
| `Compound_MEDIUM` | `int64` | Engineered | One-Hot | 1 if compound is MEDIUM, 0 otherwise. |
| `Compound_HARD` | `int64` | Engineered | One-Hot | 1 if compound is HARD, 0 otherwise. |
| `Compound_INTERMEDIATE`| `int64` | Engineered | One-Hot | 1 if compound is INTERMEDIATE, 0 otherwise. |
| `Compound_WET` | `int64` | Engineered | One-Hot | 1 if compound is WET, 0 otherwise. |

---

## 🧼 Cleaning Rules Applied

1. **Pit Lap Exclusion**: In-laps and out-laps (where `IsPitLap == True`) are excluded from training datasets to prevent artificial ~22s pit stop time inflation when predicting racing pace.
2. **Safety Car Filtering**: All laps run under Safety Car, Virtual Safety Car, or Red Flag (`TrackStatus != '1'`) are filtered out.
3. **Pace Outlier Removal**: Laps exceeding 1.4x the session median lap time are removed as traffic/error anomalies.
4. **Missing Value Imputation**: Missing weather and sector speed measurements are imputed via session/driver group medians.
