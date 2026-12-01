# Mundus 0.1

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Mundus--0.1-yellow)](https://huggingface.co/Tahary/mundus-0.1-world-model)

Two-stage VQ-VAE and causal transformer world model (85M / 230M / 3B presets) trained to simulate interactive retro game environments in latent space, bundled with four NumPy simulators and a live browser/desktop player.

<p align="center">
  <img src="docs/assets/demo.gif" alt="Mundus 0.1 Neural Console Walkthrough across Doom 3D, Platformer, Dungeon, and Grand Prix Racer" width="760" />
</p>

<details>
<summary>Desktop &amp; Mobile Console Captures</summary>

| Desktop (`1440x900`) | Mobile (`390x844`) |
| --- | --- |
| <img src="docs/assets/desktop.png" alt="Mundus 0.1 Desktop Console" width="540" /> | <img src="docs/assets/mobile.png" alt="Mundus 0.1 Mobile Console" width="240" /> |

</details>

## Supported Game Environments

Mundus includes 4 self-contained retro game simulators written in native NumPy (zero external ROM dependencies):

1. **Doom 3D (`doom_env.py`) — First-Person Raycaster**:
   - DDA 3D perspective projection with directional face lighting & atmospheric fog.
   - Procedural wall shaders: Gothic brick, Tech steel with hazard stripes, Demonic rune pillars.
   - 3D billboard demons with horns, glowing eyes, teeth, and death collapse animations.
   - First-person double-barrel shotgun with wood stock, hands, brass bead, and recoil muzzle blast.
   - Classic Doom status bar HUD with Doomguy face, health, and ammo counters.
   - **Controls**: `W` (Fwd), `S` (Back), `A` (Turn Left), `D` (Turn Right), `Space` (Fire Shotgun), `R` (Reset).

2. **Mundus Platformer (`platformer_env.py`) — 2D Super Mario Physics**:
   - Continuous Newtonian jumping arcs, momentum, gravity ($g = 0.45$), and camera scrolling.
   - Terracotta bricks, glowing '?' mystery blocks, floating coins, and stomping Goombas.
   - **Controls**: `A` / `D` or `Left` / `Right` (Run), `Space` / `W` / `Up` (Jump), `S` (Crouch), `R` (Reset).

3. **Mundus Dungeon (`dungeon_env.py`) — Top-Down Zelda Action RPG**:
   - Dynamic radial torchlight illumination cone with dark dungeon corners.
   - Skeletons and slimes, golden treasure chests with ruby gems.
   - Adventurer hero with tunic, shield, and silver sword attack sweeps.
   - **Controls**: `W` / `S` / `A` / `D` (Move Cardinal), `Space` (Sword Attack), `R` (Reset).

4. **Mundus Grand Prix (`racer_env.py`) — Top-Down High-Speed Circuit Racer**:
   - Continuous vehicle kinematics: acceleration, steering, tire drift friction, and grass runoff.
   - Asphalt oval track with red & white apex kerbs, checkered finish line, and AI rival cars.
   - **Controls**: `W` / `Up` (Gas), `S` / `Down` (Brake), `A` / `D` (Steer), `Space` (Turbo Boost), `R` (Reset).

## Model Specifications

| Specification | Mundus-85M (Fast) | Mundus-230M (High-Capacity) | Mundus-3B (Cloud / Colab) |
| :--- | :--- | :--- | :--- |
| **Parameters** | **88.2 Million** | **232.1 Million** | **3.18 Billion** |
| **Layers** | 12 SwiGLU Blocks | 18 SwiGLU Blocks | 28 SwiGLU Blocks |
| **Hidden Dim ($d_{\text{model}}$)** | 768 | 1,024 | 3,072 |
| **Attention Heads** | 12 ($d_{\text{head}} = 64$) | 16 ($d_{\text{head}} = 64$) | 24 ($d_{\text{head}} = 128$) |
| **FeedForward Dim ($d_{\text{ff}}$)** | 2,048 (SwiGLU) | 2,752 (SwiGLU) | 8,192 (SwiGLU) |
| **Positional Encoding** | RoPE (Rotary) | RoPE (Rotary) | RoPE (Rotary) |
| **VQ-VAE Codebook** | 2,048 Visual Codes | 2,048 Visual Codes | 2,048 Visual Codes |
| **Training Footprint** | 1.68 GB VRAM (GTX 1050) | 3.52 GB VRAM / RAM | ~13.5 GB (Colab T4 w/ 8-bit Adam) |

## Quickstart

### 1. Installation

```bash
git clone https://github.com/tahaenasraoui-debug/mundus-0.1-85-230M.git
cd mundus-0.1-85-230M
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Play with the Live Web Player (Browser)

Launch the browser engine (pass `--mode ground_truth` to inspect simulator physics directly without trained weights):

```bash
python3 web_player.py --port 8080 --env doom
```

Open **`http://localhost:8080`** in your browser.
* Switch between **Doom 3D**, **Mundus Platformer**, **Mundus Dungeon**, and **Mundus Grand Prix** using the environment selector at the top.
* Press **`M`** or click **Mode: Neural / Ground Truth** anytime to toggle between autoregressive neural rollouts and direct NumPy physics.

### 3. Training on Google Colab (3B Model)

To train the 3.18B model on Google Colab GPUs (T4 16GB, L4 24GB, or A100 40GB), open [`train_colab.ipynb`](train_colab.ipynb) or run:

```bash
python3 train.py \
    --model 3b \
    --env doom \
    --episodes 100 \
    --steps 50000 \
    --batch_size 1 \
    --grad_accum 8 \
    --lr 2e-4 \
    --amp \
    --adam8bit \
    --device cuda
```

## Project Structure

```
mundus-0.1-85-230M/
├── .github/workflows/
│   └── ci.yml             # Ruff lint and CPU pytest CI workflow
├── docs/assets/
│   ├── demo.gif           # Multi-game web console walkthrough recording
│   ├── desktop.png        # Redesigned desktop console screenshot (1440x900)
│   └── mobile.png         # Responsive mobile console screenshot (390x844)
├── tests/                 # Unit tests for presets, envs, tokenizer, dataset, and web player
├── doom_env.py            # Self-contained 3D First-Person Raycaster (Doom-style)
├── dungeon_env.py         # Top-down action RPG dungeon crawler simulator
├── platformer_env.py      # 2D side-scrolling physics platformer simulator
├── racer_env.py           # Top-down circuit racer simulator
├── games.py               # Unified multi-game environment registry and data collectors
├── dataset.py             # Trajectory dataset loader
├── config.py              # Architecture presets (85M, 130M, 230M, 3B)
├── tokenizer.py           # VQ-VAE visual compression model
├── world_model.py         # Causal Transformer with RoPE, SwiGLU & KV-cache
├── train.py               # Dynamics training loop supporting multi-game training
├── train_tokenizer.py     # Standalone visual codebook trainer
├── imagine.py             # Autoregressive rollout GIF generator
├── web_player.py          # HTTP/JSON engine server and KV-cache rollout state
├── web_ui.py              # Neural arcade telemetry HTML/CSS/JS console renderer
├── desktop_player.py      # Native desktop Pygame interface (CPU)
├── upload_to_hf.py        # Hugging Face Hub checkpoint uploader
├── verify.py              # Automated 5-stage 230M verification script
├── pyproject.toml         # Project metadata, Ruff, and pytest configuration
├── requirements.txt       # Python package dependencies
├── LICENSE                # MIT License
└── README.md
```

## Contributing

Contributions, bug reports, and feature suggestions are welcome. For larger changes or new features, please open an issue first to discuss the approach before writing code.

1. Fork the repository and create a branch from `main` (e.g., `git checkout -b fix/short-description` or `feat/short-description`).
2. Keep pull requests focused on a single change and follow the existing code style.
3. Run the local checks before opening a PR:

   ```bash
   python -m py_compile *.py tests/*.py
   ruff check .
   CUDA_VISIBLE_DEVICES="" pytest
   ```

4. Open a Pull Request describing what changed and why (link any related issue).

Do not commit large model checkpoints, training datasets, or weight binaries.

When reporting bugs, please include steps to reproduce, expected vs. actual behavior, and your environment details (OS, Python/PyTorch version, and GPU/CPU setup).

## License

MIT License. Free for research, personal, and commercial experimentation.
