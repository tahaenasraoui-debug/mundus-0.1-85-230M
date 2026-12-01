"""
Mundus 0.1 - Live Neural Game Engine Simulator.
Zero-dependency browser game engine streaming to an HTML5 canvas via standard HTTP/JSON.
Supports:
  - 100% Neural Mode (world model autoregressive imagination from past KVs)
  - Ground Truth Mode (direct physics simulation)
  - Multi-game suite: Doom 3D, Platformer, Dungeon RPG, Grand Prix Racer
"""

import argparse
import base64
import gc
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image

from config import (
    DEFAULT_TOKENIZER_PATH,
    TokenizerConfig,
    get_config,
    get_config_85m,
)
from games import GAME_REGISTRY, get_game_env, list_games
from tokenizer import VQVAE
from web_ui import render_html_ui
from world_model import WorldModel

VALID_MODES = ("neural", "ground_truth")


def get_safe_device(requested: str = "auto") -> str:
    """Safely determines if CUDA is actually usable without kernel mismatch crashes."""
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda") + 1.0
            return "cuda"
        except Exception:
            print("[NeuralEngine] CUDA detected, but current PyTorch build lacks compatible kernels. Falling back to CPU.")
            return "cpu"
    return "cpu"


class NeuralEngineState:
    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        model_type: str = "auto",
        device: str = "auto",
        env_name: str = "doom",
        tokenizer_path: str | Path | None = None,
    ):
        self.device = get_safe_device(device)
        print(f"[NeuralEngine] Running on device: {self.device.upper()}")
        if self.device == "cpu":
            torch.set_num_threads(8)

        print("[NeuralEngine] Initializing Mundus Engine and VQ-VAE Tokenizer...")
        self.tok_config = TokenizerConfig()
        self.tokenizer = VQVAE(self.tok_config).to(self.device)

        tok_file = Path(tokenizer_path) if tokenizer_path is not None else DEFAULT_TOKENIZER_PATH
        tok_loaded = False
        if tok_file.exists():
            print(f"[NeuralEngine] Loading permanent visual codebook from {tok_file}...")
            self.tokenizer.load_state_dict(torch.load(tok_file, map_location=self.device, weights_only=False))
            tok_loaded = True

        ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
        if ckpt_file is not None and ckpt_file.exists():
            print(f"[NeuralEngine] Loading weights from {ckpt_file}...")
            ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            if "config" in ckpt:
                self.wm_config = ckpt["config"]
                print(
                    f"[NeuralEngine] Detected model config: {self.wm_config.model_name} "
                    f"(Layers: {self.wm_config.n_layers}, Dim: {self.wm_config.d_model})"
                )
            else:
                self.wm_config = get_config(model_type) if model_type != "auto" else get_config_85m()

            infer_dtype = (
                (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
                if self.device == "cuda"
                else torch.float32
            )

            # Instantiate directly on target device & half-precision to avoid CPU RAM OOM on 12GB T4 VMs
            prev_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(infer_dtype)
                with torch.device(self.device):
                    self.world_model = WorldModel(self.wm_config)
            finally:
                torch.set_default_dtype(prev_dtype)

            if "world_model" in ckpt:
                self.world_model.load_state_dict(ckpt["world_model"])
            if "tokenizer" in ckpt and not tok_loaded:
                self.tokenizer.load_state_dict(ckpt["tokenizer"])
            del ckpt
            gc.collect()

            self.world_model = self.world_model.to(device=self.device, dtype=infer_dtype)
            print(f"[NeuralEngine] Loaded checkpoint in {infer_dtype} on {self.device.upper()}!")
        else:
            self.wm_config = get_config(model_type) if model_type != "auto" else get_config_85m()
            self.world_model = WorldModel(self.wm_config).to(self.device)
            print(f"[NeuralEngine] Running in live zero-shot mode ({self.wm_config.model_name}).")

        self.world_model.eval()
        self.tokenizer.eval()

        self.env_name = env_name if env_name in GAME_REGISTRY else "doom"
        self.env = get_game_env(self.env_name)
        self._kv_synced = False
        self.reset()

    def valid_actions(self) -> range:
        """Returns the valid discrete action range for the active environment."""
        actions = GAME_REGISTRY[self.env_name]["actions"]
        max_action_id = max(int(item["id"]) for item in actions)
        upper = min(max_action_id + 1, self.world_model.config.num_actions)
        return range(0, upper)

    def validate_action(self, action: int) -> int:
        if isinstance(action, bool) or not isinstance(action, int):
            raise ValueError(f"Action must be an integer, got {type(action).__name__}")
        valid = self.valid_actions()
        if action not in valid:
            raise ValueError(
                f"Invalid action {action} for environment '{self.env_name}'. "
                f"Expected an integer in [{valid.start}, {valid.stop - 1}]."
            )
        return action

    def validate_mode(self, mode: str) -> str:
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Expected one of: {', '.join(VALID_MODES)}.")
        return mode

    def set_env(self, env_name: str):
        if env_name not in GAME_REGISTRY:
            raise ValueError(f"Unknown game '{env_name}'. Choose from: {list(GAME_REGISTRY.keys())}")
        self.env_name = env_name
        self.env = get_game_env(env_name)
        self.reset()

    def _prime_kv_cache(self, frame: np.ndarray):
        """Primes the world model KV-cache from the provided RGB frame."""
        frame_t = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            prompt_tokens = self.tokenizer.encode(frame_t)
            out = self.world_model(prompt_tokens, use_cache=True)
            self.past_kvs = out["new_kvs"]
            self._kv_synced = True

    def reset(self):
        self.current_frame = self.env.reset()
        self.past_kvs = None
        self.step_count = 0
        self.predicted_score = 0.0
        self.gt_score = 0.0
        self.done = False
        self._kv_synced = False
        self._prime_kv_cache(self.current_frame)

    def step(self, action: int, mode: str = "neural") -> dict:
        action = self.validate_action(action)
        mode = self.validate_mode(mode)

        episode_reset = False
        if self.done:
            self.reset()
            episode_reset = True

        self.step_count += 1
        t0 = torch.cuda.Event(enable_timing=True) if self.device == "cuda" else None
        t1 = torch.cuda.Event(enable_timing=True) if self.device == "cuda" else None

        if t0 is not None:
            t0.record()
            wall_t0 = 0.0
        else:
            wall_t0 = time.perf_counter()

        gt_frame, gt_reward, gt_done = self.env.step(action)
        self.gt_score += float(gt_reward)
        self.done = bool(gt_done)

        if mode == "ground_truth":
            pred_reward = 0.0
            done_prob_val = 1.0 if gt_done else 0.0
            display_frame = gt_frame
            self.current_frame = gt_frame
            self._kv_synced = False
        else:
            tokens_needed = self.world_model.config.tokens_per_frame + 1
            if (
                not self._kv_synced
                or self.past_kvs is None
                or self.past_kvs[0][0].shape[2] + tokens_needed > self.world_model.config.max_seq_len
            ):
                self._prime_kv_cache(self.current_frame)

            with torch.no_grad():
                act_token = torch.tensor([[action + self.world_model.config.vocab_size]], device=self.device)
                next_tok, rew, done_prob, self.past_kvs = self.world_model.imagine_step(
                    act_token, past_kvs=self.past_kvs, temperature=0.8, top_k=50
                )

                frame_tokens = [next_tok]
                curr_tok = next_tok
                tokens_per_frame = self.world_model.config.tokens_per_frame
                for _ in range(tokens_per_frame - 1):
                    curr_tok, _, _, self.past_kvs = self.world_model.imagine_step(
                        curr_tok, past_kvs=self.past_kvs, temperature=0.8, top_k=50
                    )
                    frame_tokens.append(curr_tok)

                all_frame_tokens = torch.cat(frame_tokens, dim=1)
                neural_frame = self.tokenizer.decode_tokens(all_frame_tokens).squeeze(0).permute(1, 2, 0).cpu().numpy()

            pred_reward = float(rew.item())
            done_prob_val = float(done_prob.item())
            self.predicted_score += pred_reward
            display_frame = neural_frame
            self.current_frame = neural_frame

        if t1 is not None and t0 is not None:
            t1.record()
            torch.cuda.synchronize()
            latency_ms = t0.elapsed_time(t1)
        else:
            latency_ms = (time.perf_counter() - wall_t0) * 1000.0

        img_np = (np.clip(display_frame, 0.0, 1.0) * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(img_np).resize((384, 384), Image.NEAREST)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return {
            "image": img_b64,
            "step": self.step_count,
            "env": self.env_name,
            "env_name": self.env_name,
            "mode": mode,
            "predicted_reward": round(pred_reward, 3),
            "total_score": round(self.predicted_score, 2),
            "done_prob": round(done_prob_val, 3),
            "latency_ms": round(latency_ms, 1),
            "gt_reward": round(float(gt_reward), 3),
            "gt_score": round(self.gt_score, 2),
            "gt_done": bool(gt_done),
            "episode_reset": episode_reset,
        }


ENGINE: NeuralEngineState | None = None
DEFAULT_INITIAL_MODE: str = "neural"


class NeuralEngineHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            params = parse_qs(parsed.query)
            req_mode = params.get("mode", [DEFAULT_INITIAL_MODE])[0]
            initial_mode = req_mode if req_mode in VALID_MODES else DEFAULT_INITIAL_MODE
            body = render_html_ui(ENGINE, initial_mode=initial_mode).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path in ("/state", "/step", "/reset", "/set_env") and ENGINE is None:
            self._send_json(503, {"error": "Engine is not initialized."})

        elif parsed.path == "/state":
            assert ENGINE is not None
            self._send_json(
                200,
                {
                    "env": ENGINE.env_name,
                    "model_name": ENGINE.wm_config.model_name,
                    "valid_actions": list(ENGINE.valid_actions()),
                    "done": ENGINE.done,
                    "step": ENGINE.step_count,
                },
            )

        elif parsed.path == "/step":
            assert ENGINE is not None
            params = parse_qs(parsed.query, keep_blank_values=True)
            try:
                action = int(params.get("action", ["0"])[0])
            except (ValueError, TypeError):
                self._send_json(400, {"error": "Invalid action parameter; must be an integer."})
                return

            mode = params.get("mode", ["neural"])[0]
            try:
                result = ENGINE.step(action, mode=mode)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            self._send_json(200, result)

        elif parsed.path == "/reset":
            assert ENGINE is not None
            ENGINE.reset()
            self._send_json(200, {"status": "reset_complete", "env": ENGINE.env_name})

        elif parsed.path == "/set_env":
            assert ENGINE is not None
            params = parse_qs(parsed.query)
            env_choice = params.get("env", ["doom"])[0]
            try:
                ENGINE.set_env(env_choice)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, {"status": "env_changed", "env": ENGINE.env_name})

        else:
            self._send_json(404, {"error": f"Unknown endpoint '{parsed.path}'."})

    def log_message(self, format, *args):
        return


def main():
    parser = argparse.ArgumentParser(description="Mundus Live Neural Game Engine")
    parser.add_argument("--port", type=int, default=8080, help="Web server port")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to world model checkpoint")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=str(DEFAULT_TOKENIZER_PATH),
        help="Path to standalone VQ-VAE tokenizer checkpoint",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        choices=["auto", "85m", "130m", "230m", "3b"],
        help="Model preset",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device ('auto', 'cpu', 'cuda')",
    )
    playable = [g for g in list_games() if g != "all"]
    parser.add_argument(
        "--env",
        type=str,
        default="doom",
        choices=playable,
        help=f"Default game environment ({playable})",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="neural",
        choices=list(VALID_MODES),
        help="Initial web UI simulation mode",
    )
    args = parser.parse_args()

    global ENGINE, DEFAULT_INITIAL_MODE
    DEFAULT_INITIAL_MODE = args.mode
    ENGINE = NeuralEngineState(
        checkpoint_path=args.checkpoint,
        model_type=args.model,
        device=args.device,
        env_name=args.env,
        tokenizer_path=args.tokenizer,
    )

    server = HTTPServer(("0.0.0.0", args.port), NeuralEngineHandler)
    print("\n=======================================================")
    print("Mundus 0.1 Live Neural Engine running!")
    print(f"Open in your browser: http://localhost:{args.port}")
    print(f"Games available: {', '.join(playable)}")
    print("=======================================================\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down engine.")


if __name__ == "__main__":
    main()
