"""The streaming pipeline on real Ray Data, with Serve, Cosmos and video work faked.

Starts a private local Ray, so it only runs on request:
    OFFROAD_LOCAL_CLUSTER=1 pytest tests/test_pipeline.py
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

if os.environ.get("OFFROAD_LOCAL_CLUSTER") != "1":
    pytest.skip("set OFFROAD_LOCAL_CLUSTER=1 to start a private local Ray", allow_module_level=True)

import ray  # noqa: E402
from ray.exceptions import ActorDiedError  # noqa: E402

try:
    from ray import serve  # noqa: E402, F401
except ImportError:
    sys.modules["ray.serve"] = MagicMock()   # Serve is faked below anyway

from offroad_ray import pipeline  # noqa: E402
from offroad_ray.config import ExperimentConfig  # noqa: E402


class FakeServe:
    """Stands in for ``ray.serve`` and for the deployment handle."""

    def __init__(self, log: Path, lose: int, slow: float, fail: str | None, outage: float):
        self.log, self.lose, self.slow, self.fail = log, lose, slow, fail
        self.outage, self.made, self.back_at = outage, 0, 0.0

    def run(self, *args, **kwargs): self.note("deploy")
    def delete(self, name): self.note("delete")
    def status(self): return MagicMock(applications={})
    def get_app_handle(self, name): return self

    def options(self, multiplexed_model_id):   # the clip that Serve routes by
        return SimpleNamespace(generate=SimpleNamespace(remote=lambda req: self.remote(req, multiplexed_model_id)))

    def note(self, what):
        with open(self.log, "a") as f:
            f.write(f"{time.time()} {what}\n")

    async def remote(self, req, clip_id):
        clip, condition = req["sample"]["video_path"], req["sample"]["prompt"]
        assert clip == clip_id
        await asyncio.sleep(max(0, self.back_at - time.time()))   # no GPUs: Serve holds the request
        self.note(f"generate {clip} {condition}")
        await asyncio.sleep(self.slow if condition == "snowy" else 0.1)
        if self.outage and self.made == 10:                       # every GPU goes away after 10 videos
            self.note("outage")
            self.back_at, self.outage = time.time() + self.outage, 0
        if time.time() < self.back_at:
            raise ActorDiedError()
        self.made += 1
        self.note(f"generated {clip} {condition}")
        if self.lose:
            self.lose -= 1
            raise ActorDiedError()
        if clip == self.fail and condition == "foggy" and req["sample"]["seed"] == 1:
            return {"status": "generation_failure", "error": "out of memory"}
        return {"status": "generated_unreviewed", "output_path": "/out.mp4", "t_start": time.time(),
                "child_seconds": 40.0, "stage_times": {"fine_vae_encode": 4.0}, "host": "node", "gpu_uuid": "gpu-1",
                "peak_mem_gb": 60.0}


@pytest.fixture(scope="module", autouse=True)
def local_ray():
    os.environ["PYTHONPATH"] = str(Path(pipeline.__file__).parents[1])
    ray.init(num_cpus=6, include_dashboard=False, log_to_driver=False)
    # ship the patched module itself, so tasks see the fakes
    ray.cloudpickle.register_pickle_by_value(pipeline)
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    yield
    ray.shutdown()


@pytest.fixture
def run(tmp_path, monkeypatch):
    log = tmp_path / "log"
    def go(lose=0, prompt="foggy", bad_clip=None, slow_clip=None, slow_snow=0.1, fail=None, outage=0):
        log.write_text("")
        cfg = ExperimentConfig.model_validate({
            "name": "t", "paths": {"root": str(tmp_path)}, "dataset": {"runs": ["a", "b"]}, "generation": {
                "conditions": [{"name": "fog", "prompt": prompt}, {"name": "snow", "prompt": "snowy"}], "seeds": [1, 2]}})
        fake = FakeServe(log, lose, slow_snow, fail, outage)

        def prepare_clip(row):
            time.sleep(5 if row["clip_id"] == slow_clip else 0)
            fake.note(f"prepared {row['clip_id']}")
            bad = row["clip_id"] == bad_clip
            return {"clip_id": row["clip_id"], "status": "error" if bad else "ok", "error": "bad frame" if bad else "",
                    "clip_sha256": row["clip_id"], "prep_hash": "p", "prep_seconds": 3.0, "clip_path": row["clip_id"], "control_path": "/e",
                    "model_input_frames": 93, "model_input_width": 4, "model_input_height": 4, "model_input_fps": 16.0}

        def score_output(rec):
            fake.note(f"scored {rec['request_id']}")
            return {"edge_f1": 0.5, "auto_flags": "frozen_frames", "metrics_seconds": 2.0}

        def plan_clips(r):
            return [{"run_id": r["run_id"], "clip_index": i, "clip_id": f"{r['run_id']}{i}"} for i in range(5)]

        for name, value in {"serve": fake, "prepare_clip": prepare_clip, "plan_clips": plan_clips,
                            "engine_settings": lambda *a, **k: {},
                            "compute_output_metrics": score_output}.items():
            monkeypatch.setattr(pipeline, name, value)
        pipeline.run_pipeline(cfg, str(tmp_path / "out"), max_gpus=4)
        return [line.split(" ", 1) for line in log.read_text().splitlines()]

    go.results = lambda: pd.read_parquet(tmp_path / "out" / "results")
    return go


def generated(log): return [what.split()[1] for _, what in log if what.startswith("generate ")]


def test_streams_every_video_and_survives_lost_gpus(run):
    log = run(lose=3, slow_clip="b4")
    df = run.results()
    assert len(df) == df.video_id.nunique() == 40             # 10 clips x 2 conditions x 2 seeds
    assert (df.edge_f1 == 0.5).all()
    assert (df[["prepare_seconds", "generate_seconds", "score_seconds"]] == [3.0, 40.0, 2.0]).all(axis=None)
    assert (df.wait_seconds >= 0).all() and set(df.gpu_uuid) == {"gpu-1"} and set(df.quality_flags) == {"frozen_frames"}
    assert json.loads(df.stage_times.iloc[0]) == {"fine_vae_encode": 4.0}
    assert len(generated(log)) == 40 + 3                      # 3 resent
    events = [what for _, what in log]
    assert sum(e.startswith("prepared") for e in events) == 10  # each clip is prepared once
    assert events.index("generate a0 foggy") < events.index("prepared b4")  # did not wait for the slowest clip
    assert events[0] == "deploy" and events[-1] == "delete"


def test_same_run_continues_after_losing_every_gpu(run):
    log = run(outage=5, slow_snow=1)
    events = [what for _, what in log]
    assert events.count("outage") == 1
    assert len(generated(log)) > 40                           # the videos in progress were sent again
    assert len(run.results()) == run.results().video_id.nunique() == 40
    assert events.count("deploy") == 1                        # no restart


def test_every_video_is_sent_at_once_and_none_waits_for_another(run):
    log = run(slow_snow=8)                                    # half of every clip's videos are slow
    sent = [i for i, (_, what) in enumerate(log) if what.startswith("generate ")]
    done = [i for i, (_, what) in enumerate(log) if what.startswith("generated") and "snowy" in what]
    assert len(sent) == 40 and max(sent) < min(done)          # all 40 were on Serve before any slow one finished
    scored = [i for i, (_, what) in enumerate(log) if what.startswith("scored") and "fog" in what]
    assert len(scored) == 20 and max(scored) < min(done)      # fast videos were scored without their slow siblings


def test_rerun_only_does_what_is_missing(run):
    run(bad_clip="a1")                                        # skipped, so not checkpointed
    assert len(run.results()) == 36
    assert generated(run()) == ["a1"] * 4                     # only the failed clip runs again
    assert len(run.results()) == 40
    assert generated(run()) == []


def test_changed_prompt_generates_only_its_videos_again(run, capfd):
    run()
    log = [what for _, what in run(prompt="thick fog") if what.startswith("generate ")]
    assert len(log) == 20 and all(what.endswith("thick fog") for what in log)  # the snow videos are kept
    df = run.results()
    assert len(df) == df.video_id.nunique() == 60             # the old fog videos stay, with their prompt
    assert df.prompt.value_counts().to_dict() == {"foggy": 20, "snowy": 20, "thick fog": 20}
    assert "40 of 40 videos finished" in capfd.readouterr().out.splitlines()[-1]
    assert generated(run(prompt="thick fog")) == []


@pytest.mark.parametrize("change", [
    {"generation": {"resolution": "480"}}, {"generation": {"guardrails": False}},
    {"generation": {"keep_input_resolution": False}}, {"generation": {"checkpoint_revision": "new"}},
    {"control": {"preset_edge_threshold": "high"}}, {"clips": {"crf": 20}}])
def test_changed_setting_gives_new_ids_and_an_added_seed_does_not(change):
    def ids(**sections):
        base = {"name": "t", "dataset": {"runs": ["a"]}, "generation": {"conditions": [{"name": "fog", "prompt": "foggy"}]}}
        merged = {**base, **{k: {**base.get(k, {}), **v} for k, v in sections.items()}}
        return {v["video_id"] for v in pipeline.plan_videos(ExperimentConfig.model_validate(merged), [{"clip_id": "a0"}])}
    assert ids() == ids() and not ids() & ids(**change)
    assert ids() < ids(generation={"seeds": [1, 2]})


def test_failed_video_is_retried_by_the_next_run(run):
    run(fail="a1")                                            # one of its four videos fails
    assert len(run.results()) == 39
    assert generated(run()) == ["a1"]                         # only that video runs again
    assert len(run.results()) == 40


def test_losing_every_replica_fails_and_releases_gpus(run):
    with pytest.raises(Exception, match="lost 5 replicas"):
        run(lose=10_000)
