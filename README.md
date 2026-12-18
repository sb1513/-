# Cross-Embodiment Policy Transfer — Digital Twin Simulation & Verification Platform

> 跨本体策略迁移数字孪生验证平台

A lightweight reinforcement-learning research platform that studies **cross-embodiment policy transfer** in embodied AI. It trains a DQN policy in a 2D grid-world digital-twin environment and transfers it across three heterogeneous robot embodiments, quantitatively analyzing how embodiment differences affect policy generalization.

## Background

Embodied intelligence agents deployed on one robot body often need to operate on a different body — different kinematics, different action semantics, different hidden physics. This platform provides a controlled, reproducible sandbox to study that transfer problem: a single policy network trained on one embodiment is evaluated (zero-shot), fine-tuned, and compared against from-scratch training on two other embodiments.

## Three Heterogeneous Embodiments

| Embodiment | Kinematics | Steering | Hidden Physics | Special Constraint |
|------------|-----------|----------|---------------|-------------------|
| 🚗 **wheeled** (4-wheel differential) | differential | rotate in place | 8% slip | none |
| 🚲 **bike** (2-wheel balancing) | balancing | rotate in place | 5% slip + 5% observation noise | lean accumulation > 0.9 → fall |
| 🕷️ **quadruped** (6-leg omnidirectional) | holonomic | no steering | 10% observation noise | none |

All three share a **unified 29-dim observation space** (5×5 occupancy grid + goal relative offset + normalized distance + normalized lean) and a **5-dim action space** (forward / backward / left / right / wait), but their dynamics differ entirely — an ideal testbed for cross-embodiment transfer.

## Experiment Results

| Transfer Scheme | wheeled | bike | quadruped |
|----------------|---------|------|-----------|
| **Source policy (zero-shot)** | 94% | 39% | 100% |
| Fine-tune transfer | 13% / 45.5% / 55% | 45.5% | 100% |
| From-scratch training (25k steps) | 100% | 89.5% | 100% |

**Key findings:**
- Zero-shot transfer success rate correlates strongly negatively with the embodiment-difference metric.
- Fine-tune transfer reaches 100% on quadruped in only ~8% of from-scratch steps — significant sample efficiency gain.
- Embodiment difference metric: wheeled-bike = 80.75%, wheeled-quadruped = 43.6%, bike-quadruped = 80.75%.

## Quick Start

### Requirements

```
Python >= 3.10
PyTorch (CPU build is sufficient)
Flask
numpy
```

### Install

```bash
pip install torch flask numpy
```

### Run Training

```bash
cd embodied-twin
python train.py
```

Training takes ~5 minutes on CPU. Results are saved to `results/`:
- `metrics.json` — full experiment data
- `source.pt` / `finetune_*.pt` / `scratch_*.pt` — policy weights

### Launch Visualization Platform

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser:
- 🎛️ **Left panel**: select policy, embodiment, physics parameters, run a trajectory
- 🖥️ **Center**: Three.js real-time 3D visualization — robot animation + trail rendering
- 📊 **Right**: transfer success-rate heatmap, embodiment-difference matrix, key metric cards
- ⇄ **Three-embodiment comparison view**: one-click compare of the same policy across all three embodiments

## Project Structure

```
embodied-twin/
├── env.py          # Simulation env: 3 heterogeneous embodiments + 2D grid world
├── model.py        # DQN policy network & trainer
├── train.py        # Transfer experiment script (train + transfer + evaluate)
├── app.py          # Flask backend API
├── web/
│   └── index.html  # Three.js 3D frontend visualization
├── results/        # Training results (weights + metrics.json)
│   └── backup/     # Pre-improvement policy weight backups
├── results_backup_before_fix/  # Pre-fix results backup (for comparison)
├── compare_before_after.py     # Before/after comparison evaluation script
└── test_api.py     # API endpoint tests
```

## Tech Stack

- **Reinforcement Learning**: DQN (Deep Q-Network) + Experience Replay + Target Network
- **Backend**: Python + Flask
- **Frontend**: Three.js (3D WebGL rendering) + vanilla JavaScript
- **Simulation**: Pure-Python 2D grid world — no external physics engine required

## Core Innovations

1. **Embodiment-agnostic unified observation space** — three heterogeneous embodiments share one 29-dim observation space, enabling a single policy network to deploy across bodies.
2. **Formal cross-embodiment transfer analysis framework** — systematic comparison of zero-shot / fine-tune / from-scratch schemes.
3. **Quantitative embodiment-difference metric** — "action-dynamics disagreement rate" that predicts transfer difficulty.
4. **Hidden-physics robustness testing** — controllable physical disturbance via `slip_scale`.
5. **Interactive policy improvement with guard mechanism** — on failure, fine-tune from current weights; a guard rejects improvements that would degrade already-mastered embodiments.
6. **3D digital-twin visualization** — Three.js real-time rendering of robot models, trail animation, and transfer comparison.

## License

MIT
