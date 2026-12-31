"""Maintainers only: write the three notebooks from the cell sources below.

  python scripts/build_notebooks.py && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parents[1]

SETUP = '''# Setup
USE_GPUS = False   # False: stored results on CPU. True: generate live on GPUs (template image + weights).

import os, sys
sys.path.insert(0, os.getcwd())
import pandas as pd
import notebook_helpers as nh

pd.set_option("display.max_colwidth", 80)
nh.check_setup(USE_GPUS)'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    return n


NB01 = [
'''md:# 01: Prepare clips and generate weather variations

This notebook covers the batch side of the workflow:

1. **Ray Data and Ray Serve**: what each one does here.
2. **Preparation**: turning raw TartanDrive 2.0 camera frames into model-ready clips and edge controls.
3. **Generation**: a Ray Data pipeline that calls NVIDIA Cosmos Transfer 2.5 on Ray Serve.

With `USE_GPUS = False` (the default) every cell runs on CPU with sample videos and stored results. Set `USE_GPUS = True` to generate live.''',
SETUP,
'''md:## 1. Ray Data and Ray Serve in brief

**Ray Data** streams clips through a chain of steps on the cluster's CPUs. **Ray Serve** keeps Cosmos loaded on each GPU and answers its requests, because loading the model takes one to three minutes and should happen once per GPU, not once per clip.''',
'''import ray
from offroad_ray.ray_env import init_ray

init_ray()
print({k: v for k, v in ray.cluster_resources().items() if k in ("CPU", "GPU", "memory")})''',
'''md:## 2. Prepare clips with Ray Data

TartanDrive 2.0 records the ATV's front camera at 10 Hz. Cosmos Transfer 2.5 expects 93 frames at 16 fps, plus a control video: here, the Canny edge map of every frame. The preparation pipeline decodes frames, checks timestamps, resamples by repeating the nearest frame, encodes the model input, verifies it by decoding it back and computes the edge control. Ray Data spreads this across CPUs with one clip per block.

```python
ds = (ray.data.from_items(runs)
      .flat_map(plan_clips)                          # choose clip windows per drive
      .repartition(target_num_rows_per_block=1)      # one clip per block
      .map(prepare_clip, num_cpus=2,                 # decode, resample, edges, verify
           compute=ray.data.TaskPoolStrategy(size=concurrency)))
ds.write_parquet(catalog_dir)
```

The cell below runs this preparation step live when the raw footage is present (`python scripts/setup_data.py --with-raw`, about 1.5 GB). Otherwise it shows the stored statistics from the original 27-clip run.''',
'''from offroad_ray.config import load_config

cfg = load_config("configs/quickstart.yaml")
if (cfg.paths.raw_dir / cfg.dataset.runs[0]).exists():
    from offroad_ray.preprocessing import run_prepare
    stats = run_prepare(cfg, concurrency=4)
else:
    print("Raw footage not downloaded: showing the stored preparation run.")
    stats = nh.read_json(nh.RESULTS / "prepare_main.json")
{k: stats[k] for k in ("ok", "rows", "wall_s", "cache_hits") if k in stats}''',
'''from IPython.display import Image
Image(str(nh.RESULTS / "contact_sheet.jpg"), width=900)''',
'''md:## 3. Generate: Ray Data calls Ray Serve

One Ray Data pipeline runs the whole batch job:

```python
(ray.data.read_parquet("videos.parquet")        # one row per video to generate
    .repartition(target_num_rows_per_block=videos_per_clip, strict=True)   # prepare each clip once
    .map_batches(prepare, num_cpus=2, ...)
    .repartition(target_num_rows_per_block=1)   # one block per video, so no video waits for another
    .map(GenerateOnServe, ...)                  # sends each video to Ray Serve, uses no GPU
    .map(score, num_cpus=2)
    .write_parquet("results"))
```

* **No waiting in Ray Data.** Up to 500 videos wait on Ray Serve at once, and Serve hands the next one to a free GPU.
* **Less repeated work.** Every video of a clip is guided by the same edge map, so each GPU keeps the encoded map in memory. The pipeline passes the clip ID as Serve's multiplexed model ID, so Serve prefers a GPU that already has the map. If that GPU is busy, another one takes the video.
* **Fewer or more GPUs.** Serve scales between 1 replica and `max_gpus`. If a GPU is taken away, the pipeline sends the lost request to another replica.
* **Resume.** Ray Data checkpoints finished videos, so running the pipeline again only does what is missing. A changed prompt or setting generates new videos next to the old ones.

The full code is in [offroad_ray/pipeline.py](offroad_ray/pipeline.py). With `USE_GPUS = True`, the next cell prepares 1 clip, generates 2 conditions and scores them. It needs the raw footage (`python scripts/setup_data.py --with-raw`).''',
'''if USE_GPUS:
    from offroad_ray.pipeline import run_pipeline
    out_dir = cfg.paths.runs_dir / cfg.name / "pipeline"
    run_pipeline(cfg, str(out_dir), max_gpus=cfg.serve.max_gpus)
    display(pd.read_parquet(out_dir / "results")[["condition", "prompt", "seed", "edge_f1", "quality_flags", "generate_seconds", "gpu_host", "output_path"]])''',
'''md:### Results''',
'''md:One generated frame per condition, from the same real clip and edge map:''',
'''nh.show_conditions("5d20270fcc", ["golden_hour_glare", "night_rain", "autumn", "blue_hour_dusk", "blizzard_whiteout"])''',
'''md:Across the clip, the generated video follows the real vehicle motion frame by frame:''',
'''sid = "5d20270fcc"
nh.show_strip([nh.MEDIA / sid / "src.mp4", nh.MEDIA / sid / "autumn.mp4", nh.MEDIA / sid / "night_rain.mp4"],
              ["real", "autumn", "night rain"])''',
'''md:## Next

* [02_quality_and_review.ipynb](02_quality_and_review.ipynb) scores the outputs with a Ray Data pass on CPU.
* [03_serve.ipynb](03_serve.ipynb) puts the same model behind an interactive Ray Serve application.''',
]

NB02 = [
'''md:# 02: Score outputs with Ray Data

Generated video needs checking at scale. This notebook runs the quality pass live on CPU over 90 sample outputs.

* **Edge F1** compares the edges of each output with those of the source clip within 2 pixels and measures how much of the original structure is preserved.
* **Temporal checks** look for blank frames, frozen frames and sudden jumps.
* **Color** compares brightness and chroma with the source.''',
SETUP,
'''import logging, ray
from offroad_ray.ray_env import init_ray
init_ray()
ray.data.DataContext.get_current().enable_progress_bars = False
logging.getLogger("ray.data").setLevel(logging.WARNING)

rows = []
for sid, s in nh.scenes().items():
    for cond in s["conditions"]:
        rows.append({"request_id": f"{sid}-{cond}", "scene": s["label"], "condition": cond,
                     "status": "generated_unreviewed",
                     "output_path": str(nh.MEDIA / sid / f"{cond}.mp4"), "clip_path": str(nh.MEDIA / sid / "src.mp4")})
print(len(rows), "outputs to score")''',
'''md:The same function the batch pipeline uses, mapped over every output with Ray Data. Each worker decodes its own videos, so only paths travel through the pipeline:''',
'''from offroad_ray.quality.metrics import compute_output_metrics

ds = ray.data.from_items(rows, override_num_blocks=len(rows))
metrics = ds.map(compute_output_metrics, num_cpus=1).to_pandas()
scored = pd.DataFrame(rows).merge(metrics, on="request_id")
scored.groupby("condition")[["edge_f1", "frozen_frames", "blank_frames"]].mean().round(3).sort_values("edge_f1")''',
'''md:## Measuring color on dark frames

HSV saturation is normalized by brightness, so it rises sharply on dark night frames even when the frame holds no more color. CIELAB chroma does not depend on brightness. On this drive, the night version measures far higher in HSV saturation while its CIELAB chroma stays close to the real clip; golden hour adds real color and rises in both:''',
'''import cv2, numpy as np

def color_stats(path):
    cap, hsv_s, chroma = cv2.VideoCapture(str(path)), [], []
    for i in range(0, 93, 8):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        hsv_s.append(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean())
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma.append(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128).mean())
    return {"HSV saturation": round(float(np.mean(hsv_s)), 1), "CIELAB chroma": round(float(np.mean(chroma)), 2)}

sid = "5d20270fcc"
pd.DataFrame({c: color_stats(nh.MEDIA / sid / f"{c}.mp4") for c in ("src", "night", "golden_hour_glare")}).T''',
'''md:Over the full run (24 source clips and 96 outputs, every 8th frame), the same comparison:''',
'''sat = nh.read_json(nh.RESULTS / "saturation_check.json")["by_condition"]
pd.DataFrame(sat).T.rename(columns={"hsv_s": "HSV saturation", "lab_chroma": "CIELAB chroma",
                                    "v_mean": "brightness"})[["brightness", "HSV saturation", "CIELAB chroma"]]''',
'''md:## A failure case

Automatic scores do not replace a human look. In this wildfire smoke output, the sun disc dissolves and smoke appears and vanishes between frames.''',
'''sid = "833f53f9d2"
nh.show_strip([nh.MEDIA / sid / "src.mp4", nh.MEDIA / sid / "wildfire_smoke.mp4"], ["real", "wildfire smoke"])''',
]

NB03 = [
'''md:# 03: Serve the generator with Ray Serve

This notebook deploys the interactive application: pick a real drive, choose a condition, and Cosmos Transfer 2.5 generates it on a GPU.

* **`CosmosGenerator`**: 1 GPU per replica, `max_ongoing_requests=1`. The batch pipeline uses the same class. The model loads once per replica.
* **`PaintAPI`**: a FastAPI front end on CPU. It serves the page and a job API: `POST /api/paint` returns job IDs at once and the browser polls for progress.
* **Clip affinity**: clip IDs are passed as multiplexed model IDs, so Serve prefers a replica that already has the clip's encoded edge map in memory. The batch pipeline does the same. There is one model, and it is never reloaded.

With `USE_GPUS = False` the application runs in **replay mode**: a CPU `ReplayGenerator` returns stored guardrails-on outputs for the preset conditions, so you can try the whole application, including routing and the UI, without GPUs.

With `USE_GPUS = True` it shows every clip prepared from `configs/main.yaml`, so run `fetch` and `prepare` with that config first (13.4 GB of footage), and set `PAINT_REPLICAS` to the number of GPUs you have (default 8).''',
SETUP,
'''md:```python
@serve.deployment(max_ongoing_requests=1, ray_actor_options={"num_gpus": 1, "num_cpus": 4})
class CosmosGenerator:                                # the batch pipeline uses it too
    def __init__(self, settings):
        self.engine = CosmosEngine(os.getpid(), settings)

    @serve.multiplexed(max_num_models_per_replica=CLIPS_TRACKED_PER_GPU)   # recent clip IDs, not models
    async def _register_clip(self, clip_id):
        pass                                          # loads nothing: tells Serve this replica has the clip

    async def generate(self, request):
        await self._register_clip(serve.get_multiplexed_model_id())
        return await asyncio.to_thread(self.engine.generate, request)

# In PaintAPI, and in the batch pipeline: prefer a replica that already has this clip's edge map
handle.options(multiplexed_model_id=clip_id).generate.remote(request)
```''',
'''import logging
from ray import serve
from offroad_ray.ray_env import init_ray
from offroad_ray.serve.app import build_app

logging.getLogger("ray.serve").setLevel(logging.WARNING)

ROUTE = os.environ.get("PAINT_ROUTE", "/")
APP_NAME = os.environ.get("PAINT_APP", "paint")
init_ray(log_to_driver=False)   # keep replica request logs out of the notebook
serve.run(build_app(use_gpus=USE_GPUS, replicas=int(os.environ.get("PAINT_REPLICAS", "8"))), name=APP_NAME, route_prefix=ROUTE)
print(serve.status().applications[APP_NAME].status)''',
'''md:## Call the API

Send one preset condition to three drives, then poll the jobs until they finish. In GPU mode each clip takes about 80 seconds on an A100, one per GPU at a time; in replay mode they return after a few seconds.''',
'''import time, requests

BASE = "http://localhost:8000" + ROUTE.rstrip("/")
info = requests.get(f"{BASE}/api/scenes").json()
print("mode:", info["mode"], "| replicas:", info["replicas"], "| scenes:", len(info["scenes"]))
preset = next(p for p in info["presets"] if p[0].lower().startswith("golden"))
scene_ids = [s["scene_id"] for s in info["scenes"][:3]]

jobs = requests.post(f"{BASE}/api/paint", json={"prompt": preset[2], "scenes": scene_ids}).json()["jobs"]
t0 = time.time()
while True:
    states = [requests.get(f"{BASE}/api/jobs/{j['job_id']}").json() for j in jobs]
    if all(s["status"] in ("done", "failed") for s in states):
        break
    time.sleep(2)
print(f"finished in {time.time() - t0:.1f} s")
pd.DataFrame(states)[["scene_id", "status", "cached", "seconds", "error"]]''',
'''md:The same request again returns at once: outputs are stored by a hash of the drive, prompt and seed.''',
'''again = requests.post(f"{BASE}/api/paint", json={"prompt": preset[2], "scenes": scene_ids}).json()["jobs"]
pd.DataFrame(again)[["scene_id", "status", "cached"]]''',
'''md:## Open the page

In a Workspace, open the Workspace URL with `?port=8000` added. If your browser reports an invalid referer, paste the URL into a new tab instead of clicking a link to it.

The page walks a first-time visitor through three steps (pick a drive, pick a condition, generate), shows each GPU's progress and lays out the results with a slider that compares the real and generated clips.

![The live application](docs/images/app.gif)''',
'''md:## Share it as an Anyscale Service

```bash
anyscale service deploy -f jobs/service.yaml     # prints a URL to share
anyscale service terminate -n cosmos-video-augmentation
```

The Service runs on its own cluster with 8 A100 GPUs, and needs the same prepared clips and weights in shared storage. It keeps its GPUs until you terminate it. Anyone with the URL can submit generation requests, so keep the guardrails on and share the URL only with your audience.''',
'''md:## Clean up''',
'''serve.delete(APP_NAME)
print("application deleted")''',
]

for name, cells in (("01_prepare_and_generate.ipynb", NB01), ("02_quality_and_review.ipynb", NB02),
                    ("03_serve.ipynb", NB03)):
    nbf.write(nb(cells), HERE / name)
    print("wrote", name)
