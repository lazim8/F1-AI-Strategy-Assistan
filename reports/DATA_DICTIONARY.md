# Data Dictionary: Machine Learning Dataset (77 Columns)

## Telemetry & Core Identifiers

| Column Name | Data Type | Units / Format | Description & Range |
| :--- | :--- | :--- | :--- |
| `Season` | Integer | Year (`YYYY`) | Championship season (e.g. 2022, 2023, 2024). |
| `RoundNumber` | Integer | Count ($1-24$) | Grand Prix calendar round index. |
| `EventName` | String | Name | Official Grand Prix event title (e.g. 'Bahrain Grand Prix'). |
| `Driver` | String | 3-Letter Code | Driver abbreviation (e.g. 'VER', 'HAM', 'LEC'). |
| `LapNumber` | Integer | Count ($1-78$) | Current lap index in race session. |
| `Position` | Float/Int | Rank ($1-20$) | Driver's track position at lap completion. |
| `LapTimeSeconds` | Float | Seconds ($s$) | Target variable: lap duration in seconds. |

---

## Machine Learning Predictor Features (37 Primary Predictors)

| Feature Name | Data Type | Description |
| :--- | :--- | :--- |
| `TyreAge` | Float | Total laps driven on active tyre set ($1-45$). |
| `StintNumber` | Integer | Active stint index in race ($1-4$). |
| `CompoundHardness` | Integer | Numerical hardness mapping ($1=\text{Wet}, 2=\text{Inter}, 3=\text{Soft}, 4=\text{Medium}, 5=\text{Hard}$). |
| `FreshTyre_Flag` | Integer | Binary flag ($1$ for new unused set, $0$ for scrubbed set). |
| `FuelWeightProxy` | Float | Estimated remaining fuel mass ratio ($1.0 \to 0.0$). |
| `RaceProgressRatio` | Float | Race completion ratio ($\text{LapNumber} / \text{RaceMaxLaps}$). |
| `RollingAvgLapTime_3` | Float | Short-term 3-lap moving average pace (seconds). |
| `RollingAvgLapTime_5` | Float | Medium-term 5-lap moving average pace (seconds). |
| `LapTimeDelta` | Float | Lap-over-lap pace delta ($t_i - t_{i-1}$ in seconds). |
| `PaceDegradation` | Float | Stint pace degradation rate ($t_i - \bar{t}_{\text{stint}}$ in seconds). |
| `StintLength` | Integer | Total laps completed in current tyre stint. |
| `RemainingTyreLifeEstimate`| Float | Estimated optimal laps remaining ($L_{\text{optimal}} - \text{TyreAge}$). |
| `AveragePacePerStint` | Float | Mean driver pace over active stint (seconds). |
| `GapToCarAhead` | Float | Time gap in seconds to competitor directly ahead ($0-30s$). |
| `GapToCarBehind` | Float | Time gap in seconds to competitor directly behind ($0-30s$). |
| `PositionChangePrevLap` | Float | Track position delta from previous lap ($\text{Pos}_{i-1} - \text{Pos}_i$). |
| `SafetyCarIndicator` | Integer | Binary flag ($1$ if track status is Safety Car '4', $0$ otherwise). |
| `VirtualSafetyCarIndicator`| Integer | Binary flag ($1$ if track status is VSC '6', $0$ otherwise). |
| `PitWindowIndicator` | Integer | Binary flag ($1$ when remaining tyre life $\le 3$ and race laps $\ge 5$). |
| `IsOutLap` | Integer | Binary flag ($1$ for pit out-lap, $0$ otherwise). |
| `IsInLap` | Integer | Binary flag ($1$ for pit in-lap, $0$ otherwise). |
| `TrackEvolutionProxy` | Float | Circuit rubbering-in ratio ($\text{LapNumber} / \text{RaceMaxLaps}$). |
| `RollingAvgS1_3` | Float | Rolling 3-lap moving average for Sector 1 time. |
| `RollingAvgS2_3` | Float | Rolling 3-lap moving average for Sector 2 time. |
| `RollingAvgS3_3` | Float | Rolling 3-lap moving average for Sector 3 time. |
| `DriverConsistencyScore` | Float | Pace metronomic stability score ($\frac{1}{1 + \text{RollingStdLapTime\_5}}$). |
| `PaceDeltaToSessionMedian` | Float | Pace relative to session field median (seconds). |
| `PaceDeltaToDriverBest` | Float | Pace relative to driver personal best lap (seconds). |
| `TrackTempDelta` | Float | Temperature differential ($\text{TrackTemp} - \text{AirTemp}$ in °C). |
| `AirTemp` | Float | Ambient air temperature (°C). |
| `TrackTemp` | Float | Asphalt track surface temperature (°C). |
| `Humidity` | Float | Relative air humidity percentage ($0-100\%$). |
| `Compound_SOFT` | Integer | One-hot binary flag for Soft compound. |
| `Compound_MEDIUM` | Integer | One-hot binary flag for Medium compound. |
| `Compound_HARD` | Integer | One-hot binary flag for Hard compound. |
| `Compound_INTERMEDIATE` | Integer | One-hot binary flag for Intermediate compound. |
| `Compound_WET` | Integer | One-hot binary flag for Full Wet compound. |
