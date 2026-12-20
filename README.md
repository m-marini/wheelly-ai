# Wheelly AI (`wheelly-ai`)

Gymnasium simulation environment and PyTorch Reinforcement Learning (RL) training pipeline for the **Wheelly** robot. 

Trained policy models are exported to **ONNX** format for seamless inference in Java using **ND4J / Deeplearning4j** (`nd4j-onnxruntime`).

---

## Features

- **Gymnasium-compatible Simulator (`WheellyEnv`)**: Fast, headless-ready 2D kinematics and obstacle simulation.
- **Multimodal Sensor Suite**:
  - Local 2D occupancy grid
  - Simulated Lidar raycasting
  - Robot internal telemetry (velocity, heading, relative target)
- **Transformer-based Policy Architecture**: Multimodal PyTorch encoder combining CNNs and Self-Attention across spatial and sensory tokens.
- **Cloud-Ready Training**: Designed to run seamlessly on local CPU/GPU, Google Colab, or cloud VMs.
- **Java / ND4J Integration**: Automated ONNX export with parity verification against PyTorch outputs.

---

## Project Structure

```text
wheelly-ai/
├── configs/                # Environment and RL training hyperparameters (YAML)
├── src/
│   └── wheelly_sim_rl/
│       ├── env/            # Gymnasium environment, physics, and sensors
│       ├── models/         # PyTorch Multimodal Transformer & Actor-Critic networks
│       ├── agents/         # RL algorithms (PPO / Actor-Critic) and rollout buffers
│       └── export/         # ONNX model exporter and validation utilities
├── scripts/                # Entry points for training, evaluation, rendering, and export
├── tests/                  # Unit tests and PyTorch-vs-ONNX parity checks
├── pyproject.toml          # Project dependencies and package configuration
└── README.md
```

---

## Setup & Installation (WSL / Linux)

1. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install PyTorch** (choose CPU or CUDA depending on your hardware):
   ```bash
   # CPU-only
   pip install torch torchvision --index-url https://pytorch.org

   # OR NVIDIA GPU (CUDA 12.4)
   pip install torch torchvision --index-url https://pytorch.org
   ```

3. **Install the project in editable mode** (with dev & rendering tools):
   ```bash
   pip install -e ".[dev]"
   ```

---

## Quick Start

- **Run unit tests**:
  ```bash
  pytest
  ```

- **Train the RL agent** (headless mode, compatible with local & cloud):
  ```bash
  python scripts/train.py --device cuda --num-envs 8
  ```

- **Visualize the robot in simulation** (local WSLg / desktop):
  ```bash
  python scripts/render_demo.py
  ```

- **Export the trained Actor policy to ONNX for Java (ND4J)**:
  ```bash
  python scripts/export_onnx.py --checkpoint checkpoints/latest.pt --output exports/wheelly_actor.onnx
  ```
