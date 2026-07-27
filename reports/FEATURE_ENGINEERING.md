# Advanced Feature Engineering Documentation

**Project Title:** AI-Based Formula 1 Race Strategy Assistant  
**Dataset Specification:** Machine-Learning-Ready Race Dataset (`f1_ml_dataset.parquet`)  

---

## 🧮 Mathematical Formulations & Feature Specifications

This document provides rigorous mathematical definitions, equations, input dependencies, data types, and theoretical strategy rationale for all engineered features.

---

### 1. Rolling Pace & Consistency Metrics

#### 1.1 Rolling Average Lap Time (3 Laps) (`RollingAvgLapTime_3`)
- **Formula:**
  $$\text{RollingAvgLapTime\_3}_i = \frac{1}{K} \sum_{k=0}^{K-1} t_{i-k}, \quad K = \min(3, i)$$
- **Data Type:** `float64` (seconds)
- **Rationale:** Filters single-lap anomalies (e.g. slight lock-ups) to compute short-term driver racing pace.

#### 1.2 Rolling Average Lap Time (5 Laps) (`RollingAvgLapTime_5`)
- **Formula:**
  $$\text{RollingAvgLapTime\_5}_i = \frac{1}{K} \sum_{k=0}^{K-1} t_{i-k}, \quad K = \min(5, i)$$
- **Data Type:** `float64` (seconds)
- **Rationale:** Captures medium-term stint pace trends across 5 consecutive laps.

#### 1.3 Lap Time Delta (`LapTimeDelta`)
- **Formula:**
  $$\Delta t_i = t_i - t_{i-1}$$
- **Data Type:** `float64` (seconds)
- **Rationale:** Measures immediate lap-over-lap pace acceleration or degradation.

#### 1.4 Driver Consistency Score (`DriverConsistencyScore`)
- **Formula:**
  $$\text{ConsistencyScore}_i = \frac{1}{1 + \sigma_{5, i}}, \quad \sigma_{5, i} = \sqrt{\frac{1}{K-1} \sum_{k=0}^{K-1} (t_{i-k} - \bar{t}_{5, i})^2}$$
- **Data Type:** `float64` (range $0.0$ to $1.0$)
- **Rationale:** High scores near $1.0$ signify extreme lap pace consistency (metronomic pace); lower scores highlight traffic management or mistakes.

---

### 2. Tyre Degradation & Stint Dynamics

#### 2.1 Stint Length (`StintLength`)
- **Formula:**
  $$\text{StintLength}_s = \sum \mathbf{1}_{\text{stint} = s}$$
- **Data Type:** `int64` (laps)
- **Rationale:** Total lap count planned or executed on current tyre set.

#### 2.2 Remaining Tyre Life Estimate (`RemainingTyreLifeEstimate`)
- **Formula:**
  $$\text{RemainingTyreLife}_i = \max\left(0, L_{\text{optimal}}(\text{Compound}) - \text{TyreAge}_i\right)$$
  Where $L_{\text{optimal}}(\text{SOFT}) = 18$, $L_{\text{optimal}}(\text{MEDIUM}) = 28$, $L_{\text{optimal}}(\text{HARD}) = 38$.
- **Data Type:** `float64` (laps)
- **Rationale:** Predicts remaining laps before encountering thermal compound breakdown ("tyre cliff").

#### 2.3 Average Pace Per Stint (`AveragePacePerStint`)
- **Formula:**
  $$\bar{t}_{\text{stint}, s} = \frac{1}{N_s} \sum_{j \in S_s} t_j$$
- **Data Type:** `float64` (seconds)
- **Rationale:** Mean stint performance used to evaluate tyre compound suitability.

#### 2.4 Pace Degradation Rate (`PaceDegradation`)
- **Formula:**
  $$\text{PaceDegradation}_i = \max\left(0, t_i - \bar{t}_{\text{stint}, s}\right)$$
- **Data Type:** `float64` (seconds)
- **Rationale:** Measures cumulative lap time loss directly attributable to compound wear.

---

### 3. Track Evolution & Atmospheric Proxies

#### 3.1 Fuel Weight Proxy (`FuelWeightProxy`)
- **Formula:**
  $$\text{FuelWeightProxy}_i = 1.0 - \frac{\text{LapNumber}_i}{L_{\text{max}}}$$
- **Data Type:** `float64` (range $0.0$ to $1.0$)
- **Rationale:** Linear proxy for vehicle mass reduction as fuel burns (~1.8 kg/lap burn rate = ~0.035s/lap natural pace gain).

#### 3.2 Track Evolution Proxy (`TrackEvolutionProxy`)
- **Formula:**
  $$\text{TrackEvolutionProxy}_i = \frac{\text{LapNumber}_i}{L_{\text{max}}}$$
- **Data Type:** `float64` (range $0.0$ to $1.0$)
- **Rationale:** Proxy for circuit rubbering-in and grip evolution over the race distance.

#### 3.3 Track Temperature Delta (`TrackTempDelta`)
- **Formula:**
  $$\Delta T_{\text{track}} = T_{\text{track}} - T_{\text{air}}$$
- **Data Type:** `float64` (°C)
- **Rationale:** Atmospheric temperature gradient influencing thermal tyre wear.

---

### 4. Field Position, Gaps & Track Indicators

#### 4.1 Gap To Car Ahead (`GapToCarAhead`)
- **Formula:**
  $$\text{GapAhead}_i = |t_{i, p} - t_{i, p-1}|$$
- **Data Type:** `float64` (seconds)
- **Rationale:** Gap to immediate predecessor. Gaps $< 1.0\text{s}$ indicate DRS range; gaps $< 1.5\text{s}$ induce dirty air downforce loss.

#### 4.2 Gap To Car Behind (`GapToCarBehind`)
- **Formula:**
  $$\text{GapBehind}_i = |t_{i, p} - t_{i, p+1}|$$
- **Data Type:** `float64` (seconds)
- **Rationale:** Gap to immediate follower. Crucial for calculating post-pit stop track position.

#### 4.3 Position Change From Previous Lap (`PositionChangePrevLap`)
- **Formula:**
  $$\Delta P_i = P_{i-1} - P_i$$
- **Data Type:** `float64` (positive = position gained, negative = position lost)
- **Rationale:** Track overtakes or pit stop position drops.

#### 4.4 Pit Window Indicator (`PitWindowIndicator`)
- **Formula:**
  $$\text{PitWindow}_i = \begin{cases} 1 & \text{if } \text{RemainingTyreLife}_i \le 3 \text{ and } (L_{\text{max}} - i) \ge 5 \\ 0 & \text{otherwise} \end{cases}$$
- **Data Type:** `int64` (binary 0 or 1)
- **Rationale:** Strategic trigger indicating active pit stop window.

#### 4.5 Safety Car (`SafetyCarIndicator`) & Virtual Safety Car (`VirtualSafetyCarIndicator`)
- **Formulas:**
  $$\text{SC}_i = \mathbf{1}_{\text{TrackStatus } 4 \in \text{Status}}, \quad \text{VSC}_i = \mathbf{1}_{\text{TrackStatus } 6 \in \text{Status}}$$
- **Data Type:** `int64` (binary 0 or 1)
- **Rationale:** Flags neutralised racing conditions. Pit stops under SC/VSC reduce pit loss delta by ~55% (from 22s to ~10s).

#### 4.6 In-Lap (`IsInLap`) & Out-Lap (`IsOutLap`)
- **Formulas:**
  $$\text{IsInLap}_i = \mathbf{1}_{\text{PitInTime}_i \ne \text{Null}}, \quad \text{IsOutLap}_i = \mathbf{1}_{\text{PitOutTime}_i \ne \text{Null}}$$
- **Data Type:** `int64` (binary 0 or 1)
- **Rationale:** Tag in-laps and out-laps containing pit lane traversing time loss (~22s delta).

#### 4.7 Previous Sector Averages (`RollingAvgS1_3`, `RollingAvgS2_3`, `RollingAvgS3_3`)
- **Formula:**
  $$\text{RollingAvgS}s\_3 = \frac{1}{K} \sum_{k=0}^{K-1} S_{s, i-k}, \quad s \in \{1, 2, 3\}$$
- **Data Type:** `float64` (seconds)
- **Rationale:** Sector-specific pace breakdown identifying aerodynamic vs. traction wear across circuit sectors.
