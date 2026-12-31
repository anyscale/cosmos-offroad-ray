"""Augment driving clips with one streaming Ray Data pipeline that calls Ray Serve.

    read -> prepare (CPU) -> generate (GPU, on Ray Serve) -> score (CPU) -> write

One row is one video to generate. Each row is sent to Ray Serve as soon as its clip is
prepared, and never waits for another video. Ray Data checkpoints finished videos, so
rerunning the same command resumes, and a changed prompt or setting generates new videos.
Ray Serve owns the GPUs: it scales between 1 and ``max_gpus`` replicas, so the job keeps
going when GPUs are taken away and grows when they return.
"""
import json
import shutil
import time
from contextlib import suppress
from itertools import product
from pathlib import Path

import pandas as pd
import ray
from ray import serve
from ray.data.checkpoint import CheckpointConfig
from ray.exceptions import RayActorError

from offroad_ray.dataset.clips import spread_across_runs
from offroad_ray.ids import stable_hash
from offroad_ray.inference.requests import CODE_VERSION, build_request, engine_settings
from offroad_ray.preprocessing import compute_prep_hash, plan_clips, prepare_clip, run_rows
from offroad_ray.quality.metrics import compute_output_metrics
from offroad_ray.serve.generator import CosmosGenerator

APP = "cosmos"
# Videos waiting on Ray Serve at once. Keep it well above the number of GPUs, so that every GPU always
# has a next video and Serve sees enough demand to scale up. Higher adds no speed, only idle threads.
MAX_WAITING = 500
# Tries per video when its GPU node is lost, e.g. preempted by a higher-priority workload.
MAX_ATTEMPTS = 5
# Quality measures kept for every video; see quality/metrics.py.
QUALITY = ["edge_f1", "frozen_frames", "blank_frames", "delta_luma", "delta_contrast", "delta_saturation"]


def plan_videos(cfg, clips: list[dict]) -> list[dict]:
    """One row per video: clip x condition x seed x control weight (metadata only).

    Ray Data skips a ``video_id`` that is already finished. The ID therefore ends in a hash of the
    prompt and of every setting that shapes the video, so that changing one generates the video again.
    """
    g = cfg.generation
    settings = [g.model_dump(exclude={"conditions", "seeds", "control_weights"}), compute_prep_hash(cfg), CODE_VERSION]
    videos = []
    for clip, c, seed, weight in product(clips, g.conditions, g.seeds, g.control_weights):
        settings_hash = stable_hash([c.prompt, settings], 8)
        videos.append({**clip, "video_id": f"{clip['clip_id']}__{c.name}__s{seed}__w{weight}__{settings_hash}",
                       "condition": c.name, "prompt": c.prompt, "seed": seed, "control_weight": weight})
    return videos


def prepare(videos: pd.DataFrame) -> pd.DataFrame:
    """Prepare each source clip once, however many videos are generated from it."""
    clips = []
    for _, rows in videos.groupby("clip_id"):
        clip = prepare_clip(rows.to_dict("records")[0])
        if clip["status"] != "ok":
            raise RuntimeError(f"{clip['clip_id']}: {clip['error']}")
        clips.append(clip)
    return videos[["video_id", "clip_id", "condition", "prompt", "seed", "control_weight"]].merge(
        pd.DataFrame(clips), on="clip_id")


class GenerateOnServe:
    """Sends one video to Ray Serve and waits for it. Uses no GPU."""

    def __init__(self, cfg, out_dir: str):
        self.cfg, self.out_dir = cfg, out_dir
        self.cosmos = serve.get_app_handle(APP)

    async def __call__(self, video: dict) -> dict:
        request = build_request(self.cfg, video, self.out_dir)
        cosmos = self.cosmos.options(multiplexed_model_id=video["clip_id"])  # prefer a GPU that has this clip
        sent = time.time()
        for _ in range(MAX_ATTEMPTS):
            try:
                result = await cosmos.generate.remote(request)
            except RayActorError:
                continue  # the replica was lost, e.g. its node was preempted: try another one
            if result["status"] == "generation_failure":
                raise RuntimeError(f"{video['video_id']}: {result['error']}")  # not checkpointed, so a rerun retries it
            return {**video, "generation_status": result["status"], "output_path": result.get("output_path") or "",
                    "wait_seconds": result["t_start"] - sent,  # for a free GPU, including any lost attempts
                    "generate_seconds": result["child_seconds"], "stage_times": json.dumps(result["stage_times"]),
                    "gpu_host": result["host"], "gpu_uuid": result["gpu_uuid"], "peak_mem_gb": result["peak_mem_gb"]}
        raise RuntimeError(f"{video['video_id']}: lost {MAX_ATTEMPTS} replicas in a row")


def score(video: dict) -> dict:
    """Measure the output against its source clip, and keep how long each step took and on which GPU."""
    metrics = compute_output_metrics({"request_id": video["video_id"], "status": video["generation_status"],
                                      "output_path": video["output_path"], "clip_path": video["clip_path"]})
    return {"video_id": video["video_id"], "clip_id": video["clip_id"], "condition": video["condition"],
            "prompt": video["prompt"], "seed": video["seed"],
            "status": video["generation_status"], "output_path": video["output_path"],
            **{name: float(metrics.get(name, "nan")) for name in QUALITY},
            "quality_flags": metrics.get("auto_flags", ""), "metrics_error": metrics.get("metrics_error", ""),
            "prepare_seconds": video["prep_seconds"], "score_seconds": metrics["metrics_seconds"],
            **{name: video[name] for name in ("wait_seconds", "generate_seconds", "stage_times",
                                              "gpu_host", "gpu_uuid", "peak_mem_gb")}}


def run_pipeline(cfg, out_dir: str, max_gpus: int) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    clips = [c for run in run_rows(cfg) for c in plan_clips(run) if c["clip_index"] >= 0]
    clips = spread_across_runs(clips, cfg.max_clips or len(clips))
    videos = plan_videos(cfg, clips)
    videos_per_clip = len(videos) // len(clips)
    pd.DataFrame(videos).to_parquet(out / "videos.parquet")

    ctx = ray.data.DataContext.get_current()
    ctx.checkpoint_config = CheckpointConfig(
        id_column="video_id", checkpoint_path=str(out / "checkpoint"), delete_checkpoint_on_success=False)
    ctx.max_errored_blocks = len(clips) // 10  # skip a few bad clips or videos; the next run retries them

    this_node = {"ray.io/node-id": ray.get_runtime_context().get_node_id()}

    if APP in serve.status().applications:  # left over from a run that was killed
        with suppress(TimeoutError):
            serve.delete(APP)

    try:
        serve.run(
            CosmosGenerator.options(
                ray_actor_options={"num_gpus": 1, "num_cpus": cfg.serve.cpus_per_replica},
                autoscaling_config={"min_replicas": 1, "max_replicas": max_gpus, "target_ongoing_requests": 1},
            ).bind(engine_settings(cfg, out_dir, hf_offline=True)),
            name=APP, route_prefix=None)

        (ray.data.read_parquet(str(out / "videos.parquet"))
            .repartition(target_num_rows_per_block=videos_per_clip, strict=True)  # prepare each clip once
            .map_batches(prepare, batch_size=None, batch_format="pandas", num_cpus=2, concurrency=16)
            .repartition(target_num_rows_per_block=1)  # one block per video, so no video waits for another
            .map(GenerateOnServe, fn_constructor_args=(cfg, out_dir),
                 # One lightweight Ray Data actor (no GPU) that simply dispatches requests to Ray Serve.
                 # By default an actor handles one video at a time, which would keep only one GPU busy.
                 # max_concurrent_calls_per_actor lets it have many videos waiting on Serve at once.
                 compute=ray.data.ActorPoolStrategy(size=1, max_concurrent_calls_per_actor=MAX_WAITING),
                 num_cpus=0, label_selector=this_node)  # not on a GPU node that may be preempted
            .map(score, num_cpus=2)
            .write_parquet(str(out / "results")))
    finally:
        with suppress(TimeoutError):  # a replica that is still loading takes longer to stop
            serve.delete(APP)  # release the GPUs
        shutil.rmtree(out / ".attempts", ignore_errors=True)  # unfinished videos

    finished = set(pd.read_parquet(out / "results", columns=["video_id"])["video_id"])  # also from earlier settings
    done = sum(video["video_id"] in finished for video in videos)
    print(f"{done} of {len(videos)} videos finished -> {out / 'results'}")
