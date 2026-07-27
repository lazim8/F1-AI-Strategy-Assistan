# System Limitations & Domain Boundary Constraints

## Overview
While the **F1-AI Race Strategy Assistant** delivers sub-17ms lap prediction accuracy and explainable pit recommendations, several technical and domain-specific limitations exist within historical telemetry data and live race environments.

---

## Technical & Telemetry Limitations

### 1. Telemetry Sampling Frequency Constraints
- FastF1 timing data provides lap-by-lap summaries and 1Hz weather observations.
- High-frequency 100Hz car sensor telemetry (telemetry channels like brake pressure, throttle position, and engine RPM) is not modeled in lap-level regression to maintain real-time execution speeds.

### 2. Sudden Mechanical & Reliability Failures
- The model assumes continuous vehicle operation. Sudden mechanical failures (e.g. engine MGU-K failure, gearbox seizure, puncture) cannot be predicted prior to physical telemetry anomalies.

### 3. Pit Stop Human Execution Variance
- Standard pit stop duration is modeled at 2.5 seconds stationary. Human error during pit stops (e.g. cross-threaded wheel nut resulting in a 10.0s stop) introduces stochastic noise into post-pit track position predictions.

---

## Domain & Environmental Boundaries

### 1. Unmodeled Driver Psychological Factors
- Driver fatigue, mental stress under pressure, or wheel-to-wheel defensive positioning against rivals are difficult to quantify numerically beyond the `DriverConsistencyScore` proxy.

### 2. Rapid Weather Deluges
- Microclimate micro-bursts (e.g. rain falling on sector 3 while sector 1 remains completely dry) rely on weather sensor proximity and may lag sudden track wetness changes by 1-2 laps.
