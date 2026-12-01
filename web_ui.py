"""
HTML/CSS/JS console template and renderer for Mundus Web Player.
"""

from __future__ import annotations

import base64
import io
from html import escape
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from web_player import NeuralEngineState

BLANK_FRAME_DATA_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='64' height='64'%3E"
    "%3Crect width='64' height='64' fill='%2304060a'/%3E%3C/svg%3E"
)


def _encode_initial_frame(engine: NeuralEngineState | None) -> str:
    if engine is None or getattr(engine, "current_frame", None) is None:
        return BLANK_FRAME_DATA_URI
    img_np = (np.clip(engine.current_frame, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(img_np).resize((384, 384), Image.NEAREST)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")


GAME_CHOICES: tuple[tuple[str, str], ...] = (
    ("doom", "Doom 3D (First-Person Raycaster)"),
    ("platformer", "Mundus Platformer (2D Physics)"),
    ("dungeon", "Mundus Dungeon (Action RPG)"),
    ("racer", "Mundus Grand Prix (Circuit Racer)"),
)


def _render_env_options(active_env: str) -> str:
    options: list[str] = []
    for env_id, label in GAME_CHOICES:
        selected = " selected" if env_id == active_env else ""
        options.append(f'<option value="{escape(env_id)}"{selected}>{escape(label)}</option>')
    return "\n        ".join(options)


def render_html_ui(engine: NeuralEngineState | None, initial_mode: str = "neural") -> str:
    """Render the interactive web console populated with active model and environment state."""
    if engine is not None:
        model_name = engine.wm_config.model_name
        total_params = engine.world_model.count_parameters()["total"]
        scale_str = f"{total_params / 1e9:.2f}B" if total_params >= 1e9 else f"{total_params / 1e6:.1f}M"
        active_env = engine.env_name
    else:
        model_name = "Mundus-0.1"
        scale_str = "0.0M"
        active_env = "doom"

    safe_mode = "ground_truth" if initial_mode == "ground_truth" else "neural"
    initial_src = _encode_initial_frame(engine)

    return (
        HTML_UI.replace("__MODEL_NAME__", escape(model_name))
        .replace("__PARAMS_M__", escape(scale_str))
        .replace("__ACTIVE_ENV__", escape(active_env))
        .replace("__ENV_OPTIONS__", _render_env_options(active_env))
        .replace("__INITIAL_MODE__", safe_mode)
        .replace("__INITIAL_SRC__", initial_src)
    )


HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>__MODEL_NAME__ | Neural Game Engine</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link
    href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap"
    rel="stylesheet"
  >
  <link
    href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap"
    rel="stylesheet"
  >
  <style>
    :root {
      --bg: #080b12;
      --surface: #101520;
      --surface-elevated: #161d2c;
      --border: #25324a;
      --border-strong: #36496b;
      --ink: #f1f5f9;
      --ink-muted: #94a3b8;
      --cyan: #22d3ee;
      --cyan-ink: #041319;
      --emerald: #34d399;
      --amber: #f59e0b;
      --rose: #fb7185;
      --violet: #a78bfa;
      --sans: "IBM Plex Sans", ui-sans-serif, system-ui, sans-serif;
      --mono: "JetBrains Mono", ui-monospace, monospace;
      --radius: 10px;
      --radius-sm: 6px;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    ::selection {
      background: rgba(34, 211, 238, 0.28);
      color: var(--ink);
    }

    body {
      background: var(--bg);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 16px;
      line-height: 1.5;
      min-height: 100dvh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 28px 20px 36px;
      scrollbar-color: var(--border-strong) var(--bg);
    }

    :focus-visible {
      outline: 2px solid var(--cyan);
      outline-offset: 2px;
    }

    .shell {
      width: 100%;
      max-width: 820px;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }

    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px 20px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }

    .brand {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .title-row {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .brand-mark {
      width: 28px;
      height: 28px;
      border-radius: var(--radius-sm);
      background: var(--surface-elevated);
      border: 1px solid var(--border-strong);
      color: var(--cyan);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }

    h1 {
      font-family: var(--mono);
      font-size: clamp(20px, 2.8vw, 24px);
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--ink);
    }

    .subtitle {
      font-size: 14px;
      color: var(--ink-muted);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    .spec-pill {
      display: inline-flex;
      align-items: center;
      padding: 2px 8px;
      border-radius: 4px;
      background: rgba(34, 211, 238, 0.12);
      border: 1px solid rgba(34, 211, 238, 0.35);
      color: var(--cyan);
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 600;
    }

    .env-picker {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .env-picker label {
      font-size: 13px;
      font-weight: 600;
      color: var(--ink-muted);
    }

    .env-select {
      min-height: 40px;
      background: var(--surface-elevated);
      color: var(--ink);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      padding: 8px 12px;
      font-family: var(--sans);
      font-size: 14px;
      font-weight: 500;
      cursor: pointer;
      transition: border-color 150ms ease-out;
    }

    @media (hover: hover) and (pointer: fine) {
      .env-select:hover {
        border-color: var(--cyan);
      }
    }

    .dashboard {
      display: grid;
      grid-template-columns: minmax(280px, 384px) 1fr;
      gap: 20px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
      box-shadow: 0 16px 36px rgba(0, 0, 0, 0.45);
    }

    .viewport-col {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .screen-frame {
      width: 100%;
      aspect-ratio: 1 / 1;
      border-radius: 8px;
      border: 1px solid var(--border-strong);
      background: #04060a;
      overflow: hidden;
      position: relative;
    }

    #screen {
      width: 100%;
      height: 100%;
      display: block;
      image-rendering: pixelated;
    }

    #episode-banner {
      display: none;
      width: 100%;
      padding: 10px 12px;
      border-radius: var(--radius-sm);
      background: rgba(251, 113, 133, 0.14);
      border: 1px solid rgba(251, 113, 133, 0.45);
      color: #fecdd3;
      font-size: 13px;
      font-weight: 600;
      text-align: center;
    }

    .telemetry {
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      align-content: start;
    }

    .stat-card {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
    }

    .stat-label {
      font-size: 12px;
      font-weight: 600;
      color: var(--ink-muted);
      letter-spacing: 0.02em;
    }

    .stat-value {
      font-family: var(--mono);
      font-size: 18px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      color: var(--ink);
    }

    .stat-value.is-neural {
      color: var(--cyan);
    }

    .stat-value.is-gt {
      color: var(--emerald);
    }

    .control-deck {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .controls-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }

    .btn {
      min-height: 44px;
      padding: 10px 16px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--surface-elevated);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 14px;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      cursor: pointer;
      transition:
        transform 120ms cubic-bezier(0.22, 1, 0.36, 1),
        background-color 150ms ease-out,
        border-color 150ms ease-out;
    }

    .btn-primary {
      background: var(--cyan);
      border-color: var(--cyan);
      color: var(--cyan-ink);
    }

    .btn-danger {
      background: rgba(251, 113, 133, 0.16);
      border-color: rgba(251, 113, 133, 0.48);
      color: #fecdd3;
    }

    .btn-mode {
      background: rgba(167, 139, 250, 0.16);
      border-color: rgba(167, 139, 250, 0.48);
      color: #ede9fe;
    }

    .btn-amber {
      background: rgba(245, 158, 11, 0.18);
      border-color: rgba(245, 158, 11, 0.5);
      color: #fef3c7;
    }

    .btn-emerald {
      background: rgba(52, 211, 153, 0.16);
      border-color: rgba(52, 211, 153, 0.48);
      color: #d1fae5;
    }

    @media (hover: hover) and (pointer: fine) {
      .btn:hover {
        border-color: var(--cyan);
        transform: translateY(-1px);
      }

      .btn-primary:hover {
        background: #38e0fa;
      }

      .btn-danger:hover {
        border-color: var(--rose);
        background: rgba(251, 113, 133, 0.24);
      }

      .btn-mode:hover {
        border-color: var(--violet);
        background: rgba(167, 139, 250, 0.24);
      }
    }

    .btn:active {
      transform: translateY(0);
    }

    .kbd {
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 600;
      padding: 2px 6px;
      border-radius: 4px;
      border: 1px solid rgba(255, 255, 255, 0.18);
      background: rgba(0, 0, 0, 0.25);
      color: inherit;
    }

    .instructions {
      font-size: 13px;
      color: var(--ink-muted);
      line-height: 1.6;
      border-top: 1px solid var(--border);
      padding-top: 12px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px 16px;
    }

    .instructions strong {
      color: var(--ink);
      font-weight: 600;
    }

    @media (max-width: 720px) {
      body {
        padding: 16px 14px 28px;
      }

      .dashboard {
        grid-template-columns: 1fr;
        padding: 14px;
      }

      .telemetry {
        grid-template-columns: 1fr 1fr;
      }

      .telemetry .stat-card {
        flex-direction: column;
        align-items: flex-start;
        gap: 4px;
      }

      .telemetry .stat-card:first-child {
        grid-column: 1 / -1;
        flex-direction: row;
        align-items: center;
      }

      .control-deck {
        padding: 14px;
      }

      .btn {
        flex: 1 1 auto;
        justify-content: center;
      }
    }

    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
      }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="title-row">
          <span class="brand-mark" aria-hidden="true">
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
            >
              <polygon points="12 2 22 8.5 22 15.5 12 22 2 15.5 2 8.5 12 2"/>
              <line x1="12" y1="22" x2="12" y2="15.5"/>
              <polyline points="22 8.5 12 15.5 2 8.5"/>
            </svg>
          </span>
          <h1>__MODEL_NAME__</h1>
        </div>
        <div class="subtitle">
          <span>Autoregressive World Model Simulator</span>
          <span class="spec-pill">__PARAMS_M__ Transformer + VQ-VAE</span>
        </div>
      </div>

      <div class="env-picker">
        <label for="env-select">Environment</label>
        <select id="env-select" class="env-select">
          __ENV_OPTIONS__
        </select>
      </div>
    </header>

    <section class="dashboard" aria-label="Simulation viewport and telemetry">
      <div class="viewport-col">
        <div class="screen-frame">
          <img
            id="screen"
            src="__INITIAL_SRC__"
            alt="Live simulated 64x64 game frame"
            width="384"
            height="384"
          />
        </div>
        <div id="episode-banner" role="status">Episode finished. Press R or Reset to start a new run.</div>
      </div>

      <div class="telemetry" aria-label="Step telemetry">
        <div class="stat-card">
          <span class="stat-label">Engine Mode</span>
          <span class="stat-value is-neural" id="mode-val">100% Neural</span>
        </div>
        <div class="stat-card">
          <span class="stat-label">Step</span>
          <span class="stat-value" id="step-val">0</span>
        </div>
        <div class="stat-card">
          <span class="stat-label" id="reward-label">Predicted Reward</span>
          <span class="stat-value" id="reward-val">+0.00</span>
        </div>
        <div class="stat-card">
          <span class="stat-label" id="score-label">Predicted Score</span>
          <span class="stat-value" id="score-val">0.0</span>
        </div>
        <div class="stat-card">
          <span class="stat-label" id="done-label">Done Probability</span>
          <span class="stat-value" id="done-val">0.00</span>
        </div>
        <div class="stat-card">
          <span class="stat-label">Step Latency</span>
          <span class="stat-value" id="latency-val">0.0 ms</span>
        </div>
      </div>
    </section>

    <section class="control-deck" aria-label="Game controls">
      <div class="controls-row" id="game-controls"></div>
      <div class="instructions">
        <span id="controls-summary"></span>
        <span id="mode-summary"></span>
      </div>
    </section>
  </main>

  <script>
    let isBusy = false;
    let currentMode = "__INITIAL_MODE__";
    let activeEnv = "__ACTIVE_ENV__";

    const GAME_META = {
      doom: {
        summary: "W/S move, A/D turn, Space fire, R reset. DDA 3D raycaster with billboard demons.",
        buttons: [
          { act: 1, label: "Turn Left", key: "A", variant: "" },
          { act: 3, label: "Forward", key: "W", variant: "btn-primary" },
          { act: 4, label: "Back", key: "S", variant: "" },
          { act: 2, label: "Turn Right", key: "D", variant: "" },
          { act: 5, label: "Fire", key: "Space", variant: "btn-danger" }
        ]
      },
      platformer: {
        summary: "A/D run, W or Space jump, S crouch, R reset. Parabolic jump physics and mystery blocks.",
        buttons: [
          { act: 1, label: "Run Left", key: "A", variant: "" },
          { act: 0, label: "Idle", key: "0", variant: "" },
          { act: 2, label: "Run Right", key: "D", variant: "btn-primary" },
          { act: 3, label: "Jump", key: "Space", variant: "btn-emerald" },
          { act: 4, label: "Crouch", key: "S", variant: "" }
        ]
      },
      dungeon: {
        summary: "W/A/S/D move, Space sword attack, R reset. Dynamic torchlight dungeon crawler.",
        buttons: [
          { act: 1, label: "Up", key: "W", variant: "" },
          { act: 2, label: "Down", key: "S", variant: "" },
          { act: 3, label: "Left", key: "A", variant: "" },
          { act: 4, label: "Right", key: "D", variant: "" },
          { act: 5, label: "Attack", key: "Space", variant: "btn-amber" }
        ]
      },
      racer: {
        summary: "W gas, S brake, A/D steer, Space boost, R reset. Continuous circuit kinematics.",
        buttons: [
          { act: 1, label: "Steer Left", key: "A", variant: "" },
          { act: 3, label: "Gas", key: "W", variant: "btn-primary" },
          { act: 4, label: "Brake", key: "S", variant: "btn-danger" },
          { act: 2, label: "Steer Right", key: "D", variant: "" },
          { act: 5, label: "Boost", key: "Space", variant: "btn-amber" }
        ]
      }
    };

    function updateModeTelemetryLabels() {
      const modeBtn = document.getElementById("mode-btn");
      const modeBtnLabel = modeBtn ? modeBtn.querySelector(".btn-label") : null;
      const modeVal = document.getElementById("mode-val");
      const rewardLabel = document.getElementById("reward-label");
      const scoreLabel = document.getElementById("score-label");
      const doneLabel = document.getElementById("done-label");

      if (currentMode === "neural") {
        if (modeBtnLabel) modeBtnLabel.textContent = "Mode: Neural";
        modeVal.textContent = "100% Neural";
        modeVal.className = "stat-value is-neural";
        rewardLabel.textContent = "Predicted Reward";
        scoreLabel.textContent = "Predicted Score";
        doneLabel.textContent = "Done Probability";
      } else {
        if (modeBtnLabel) modeBtnLabel.textContent = "Mode: Ground Truth";
        modeVal.textContent = "Ground Truth";
        modeVal.className = "stat-value is-gt";
        rewardLabel.textContent = "Ground Truth Reward";
        scoreLabel.textContent = "Ground Truth Score";
        doneLabel.textContent = "Episode Status";
      }
    }

    function updateInstructions() {
      const meta = GAME_META[activeEnv] || GAME_META.doom;
      document.getElementById("controls-summary").textContent = meta.summary;
      document.getElementById("mode-summary").textContent =
        currentMode === "neural"
          ? "Autoregressive rollout via __MODEL_NAME__."
          : "Direct NumPy simulator ground truth.";
    }

    function buildButton(label, keyHint, variant, onClick) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = variant ? `btn ${variant}` : "btn";
      const labelSpan = document.createElement("span");
      labelSpan.className = "btn-label";
      labelSpan.textContent = label;
      btn.appendChild(labelSpan);
      if (keyHint) {
        const kbd = document.createElement("kbd");
        kbd.className = "kbd";
        kbd.textContent = keyHint;
        btn.appendChild(kbd);
      }
      btn.addEventListener("click", onClick);
      return btn;
    }

    function updateControlButtons() {
      const controlsDiv = document.getElementById("game-controls");
      const meta = GAME_META[activeEnv] || GAME_META.doom;
      controlsDiv.replaceChildren();

      for (const item of meta.buttons) {
        controlsDiv.appendChild(
          buildButton(item.label, item.key, item.variant, () => sendAction(item.act))
        );
      }

      const modeLabel = currentMode === "neural" ? "Mode: Neural" : "Mode: Ground Truth";
      const modeBtn = buildButton(modeLabel, "M", "btn-mode", toggleMode);
      modeBtn.id = "mode-btn";
      controlsDiv.appendChild(modeBtn);

      controlsDiv.appendChild(buildButton("Reset", "R", "btn-danger", resetEngine));

      updateModeTelemetryLabels();
      updateInstructions();
    }

    function toggleMode() {
      currentMode = currentMode === "neural" ? "ground_truth" : "neural";
      updateModeTelemetryLabels();
      updateInstructions();
      sendAction(0);
    }

    async function sendAction(action) {
      if (isBusy) return;
      isBusy = true;
      try {
        const res = await fetch(`/step?action=${action}&mode=${currentMode}`);
        if (!res.ok) {
          const err = await res.json();
          console.error("Step error:", err);
          return;
        }
        const data = await res.json();
        document.getElementById("screen").src = "data:image/jpeg;base64," + data.image;
        document.getElementById("step-val").textContent = String(data.step);

        if (currentMode === "neural") {
          document.getElementById("reward-val").textContent =
            (data.predicted_reward >= 0 ? "+" : "") + data.predicted_reward;
          document.getElementById("score-val").textContent = String(data.total_score);
          document.getElementById("done-val").textContent = String(data.done_prob);
        } else {
          document.getElementById("reward-val").textContent =
            (data.gt_reward >= 0 ? "+" : "") + data.gt_reward;
          document.getElementById("score-val").textContent = String(data.gt_score);
          document.getElementById("done-val").textContent = data.gt_done ? "Ended" : "Active";
        }
        document.getElementById("latency-val").textContent = `${data.latency_ms} ms`;

        const banner = document.getElementById("episode-banner");
        banner.style.display = data.gt_done ? "block" : "none";
      } catch (err) {
        console.error(err);
      } finally {
        isBusy = false;
      }
    }

    async function changeEnv(envChoice) {
      activeEnv = envChoice;
      document.getElementById("env-select").value = envChoice;
      updateControlButtons();
      await fetch(`/set_env?env=${encodeURIComponent(envChoice)}`);
      document.getElementById("episode-banner").style.display = "none";
      sendAction(0);
    }

    async function resetEngine() {
      await fetch("/reset");
      document.getElementById("episode-banner").style.display = "none";
      sendAction(0);
    }

    document.getElementById("env-select").addEventListener("change", (event) => {
      changeEnv(event.target.value);
      event.target.blur();
    });

    window.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "SELECT" || e.target.tagName === "INPUT")) return;

      if (e.key === "r" || e.key === "R") {
        resetEngine();
        return;
      }
      if (e.key === "m" || e.key === "M") {
        toggleMode();
        return;
      }

      if (activeEnv === "doom") {
        if (e.key === "w" || e.key === "W" || e.key === "ArrowUp") sendAction(3);
        else if (e.key === "s" || e.key === "S" || e.key === "ArrowDown") sendAction(4);
        else if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") sendAction(1);
        else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") sendAction(2);
        else if (e.key === " " || e.code === "Space") { e.preventDefault(); sendAction(5); }
      } else if (activeEnv === "platformer") {
        if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") sendAction(1);
        else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") sendAction(2);
        else if (e.key === "w" || e.key === "W" || e.key === "ArrowUp" || e.key === " " || e.code === "Space") {
          e.preventDefault();
          sendAction(3);
        } else if (e.key === "s" || e.key === "S" || e.key === "ArrowDown") {
          sendAction(4);
        }
      } else if (activeEnv === "dungeon") {
        if (e.key === "w" || e.key === "W" || e.key === "ArrowUp") sendAction(1);
        else if (e.key === "s" || e.key === "S" || e.key === "ArrowDown") sendAction(2);
        else if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") sendAction(3);
        else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") sendAction(4);
        else if (e.key === " " || e.code === "Space") { e.preventDefault(); sendAction(5); }
      } else if (activeEnv === "racer") {
        if (e.key === "w" || e.key === "W" || e.key === "ArrowUp") sendAction(3);
        else if (e.key === "s" || e.key === "S" || e.key === "ArrowDown") sendAction(4);
        else if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") sendAction(1);
        else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") sendAction(2);
        else if (e.key === " " || e.code === "Space") { e.preventDefault(); sendAction(5); }
      }
    });

    updateControlButtons();
    sendAction(0);
  </script>
</body>
</html>
"""
