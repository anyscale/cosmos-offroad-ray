"""What to ask Cosmos for, and how to start it."""
from __future__ import annotations

import os
from pathlib import Path

from offroad_ray.ids import request_id
from offroad_ray.storage import read_json

CODE_VERSION = "gen-v1"


def build_request(cfg, video: dict, ns_dir: str) -> dict:
    """The request for one video: a prepared clip in one condition, seed and control weight."""
    g = cfg.generation
    prompt = next(c.prompt for c in g.conditions if c.name == video["condition"])
    seed, weight = int(video["seed"]), float(video["control_weight"])
    return {
        "request_id": request_id(
            clip_checksum=video["clip_sha256"], prep_hash=video["prep_hash"], model=g.model,
            cosmos_commit=g.cosmos_commit, checkpoint_revision=g.checkpoint_revision,
            prompt=prompt, seed=seed, control_weight=weight, num_steps=g.num_steps,
            resolution=g.resolution, guardrails=g.guardrails, code_version=CODE_VERSION),
        "ns_dir": ns_dir,
        "sample": {
            "prompt": prompt, "video_path": video["clip_path"], "seed": seed,
            "num_steps": g.num_steps, "resolution": g.resolution,
            "max_frames": cfg.clips.num_frames, "num_video_frames_per_chunk": cfg.clips.num_frames,
            "keep_input_resolution": g.keep_input_resolution,
            "edge": {"control_path": video["control_path"], "control_weight": weight,
                     "preset_edge_threshold": cfg.control.preset_edge_threshold},
        },
        "expect": {"frames": int(video["model_input_frames"]), "width": int(video["model_input_width"]),
                   "height": int(video["model_input_height"]), "fps": float(video["model_input_fps"])},
    }


def engine_settings(cfg, ns_dir: str, *, hf_offline: bool) -> dict:
    """Where Cosmos is installed and how to start it."""
    cosmos_root = Path(os.environ.get("COSMOS_ENV_ROOT", cfg.paths.root))   # built by scripts/build_cosmos_env.sh
    env_dir = cosmos_root / "envs" / os.environ.get(
        "OFFROAD_COSMOS_ENV_ID", "ct25-v1.5.4-45c6f0fb-cu130-py3.13")
    ready = env_dir / "READY.json"
    if not ready.exists():
        raise RuntimeError(f"Cosmos environment not READY: {ready}")
    meta = read_json(ready)
    if meta["cosmos_commit"] != cfg.generation.cosmos_commit:
        raise RuntimeError(f"env commit {meta['cosmos_commit']} != config {cfg.generation.cosmos_commit}")
    return {
        "cosmos_python": str(env_dir / "venv" / "bin" / "python"),
        "cosmos_src": str(cosmos_root / "src" / f"cosmos-transfer2.5-{meta['cosmos_commit'][:12]}"),
        "hf_home": str(cfg.paths.hf_home), "hf_offline": hf_offline,
        "scratch": cfg.paths.scratch, "log_dir": str(Path(ns_dir) / "logs"),
        "model": cfg.generation.model, "guardrails": cfg.generation.guardrails,
        "init_timeout_s": cfg.serve.init_timeout_s, "request_timeout_s": cfg.serve.request_timeout_s,
        "env_id": meta["env_id"],
        # Every video of a clip is guided by the same edge map, so each GPU keeps the encoded map for the next one.
        "engine_options": {"encode_cache": True},
    }
