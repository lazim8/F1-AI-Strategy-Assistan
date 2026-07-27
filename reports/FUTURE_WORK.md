# Future Work & Advanced Research Roadmap

## Overview
This document outlines future M.Tech research directions, advanced deep learning architectures, and real-time operational enhancements for the **F1-AI Race Strategy Assistant**.

---

## Key Research Directions

### 1. Deep Learning Sequence Modeling (LSTM / Transformer / Temporal Fusion Transformers)
- **Multi-Lap Horizon Forecasts**: Implement Recurrent Neural Networks (LSTM/GRU) or Temporal Fusion Transformers (TFT) to simultaneously predict multi-lap pace trajectories ($t_{i+1}, t_{i+2}, \dots, t_{i+10}$) rather than single next-lap predictions.
- **Attention Mechanisms**: Use self-attention mechanisms to weigh historical stints across similar ambient weather conditions.

### 2. Reinforcement Learning Pit Strategy Optimization (PPO / Deep Q-Networks)
- **Markov Decision Process (MDP)**: Formulate Grand Prix racing as an MDP where state space includes tyre age, track position, gap vectors, and weather forecasts.
- **Proximal Policy Optimization (PPO)**: Train a PPO strategy agent against simulated multi-car race environments to learn optimal pit window policy without relying on heuristic threshold rules.

### 3. Real-Time MQTT Telemetry Streaming & Edge Inference
- **Live Stream Protocols**: Connect FastF1 live timing web sockets to an MQTT broker for real-time streaming telemetry ingestion.
- **ONNX Model Serialization**: Convert trained Scikit-Learn/XGBoost models to Open Neural Network Exchange (ONNX) format for sub-millisecond C++ edge deployment on pit wall hardware.

### 4. Monte Carlo Race Simulation Engine
- **Stochastic Traffic Simulation**: Run 10,000 parallel Monte Carlo race simulations factoring in Safety Car probability distributions, driver overtake difficulty, and pit stop duration variance to output probabilistic finishing position distributions ($P(\text{Podium}), P(\text{Win})$).
