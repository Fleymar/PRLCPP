# PRLCPP — Rocket League RL Bot (C++)

Rocket League bot trained with [GigaLearnCPP](https://github.com/ZealanL/GigaLearnCPP) — a C++ PPO framework running on RocketSim. Inference is served via a Python RLBot v5 bot that loads the TorchScript checkpoints.

## Project structure

```text
src/
  ExampleMain.cpp   — training config: env setup, rewards, network
rlbot/
  bot.py            — RLBot v5 inference bot (TorchScript loader)
  bot.toml          — Bot configuration
CMakeLists.txt      — Build definition
```

## Architecture

### Observation — AdvancedObs (GigaLearnCPP default)

Ball (pos, vel, ang vel), previous action, boost pads (34), self and opponent (pos, forward, up, vel, ang vel, local ball pos/vel, boost, ground/flip/demo flags).

### Action space — DefaultAction (continuous)

8-dimensional continuous actions: throttle, steer, pitch, yaw, roll, jump, boost, handbrake.

### Reward

Exact C++ port of the Python v2 reward system, all delta-based to prevent reward farming:

| Reward | Weight |
| --- | --- |
| DeltaPlayerQuality (Liu + Align) — ZeroSum | 1.0 |
| VelocityBallToGoal — ZeroSum | 1.0 |
| TouchHeight (cbrt + wall factor) | 3.0 |
| TouchAccel | 0.5 |
| FlipReset | 10.0 |
| BoostGain (sqrt-scaled) | 1.5 |
| BoostLossPenalty (ground only) | 0.8 |
| AngularVelocity | 0.005 |
| TouchGrassPenalty | 0.005 |
| Demo — ZeroSum | 8.0 |
| Goal | 10.0 |

### Network

Shared head `256×256` + policy `256×256×256` + critic `256×256×256`, with LayerNorm and ReLU, trained with Adam.

### Training config

192 parallel games, 100k steps/iteration, 25k minibatch, 2 PPO epochs, CUDA.

## Prerequisites

- Windows with Rocket League installed (Steam)
- MSVC 2022 (C++20)
- CMake 3.8+
- CUDA-capable GPU
- Python 3.11+ with RLBot v5 (for inference bot only)

## Setup

Clone the external dependencies next to this repo:

```bash
git clone https://github.com/ZealanL/GigaLearnCPP
git clone https://github.com/ZealanL/RLBotCPP
```

Then build with CMake:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

## Training

```bash
build/Release/GigaLearnBot.exe
```

Checkpoints are saved to `checkpoints/` at the root of the repository.

## Running the bot

Update `rlbot/bot.toml` with the correct path to your Python executable, then add `rlbot/bot.toml` in the RLBot GUI. The bot automatically loads the latest checkpoint from `checkpoints/`.
