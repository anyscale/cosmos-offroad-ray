# Generate weather variations of real driving video with Ray and NVIDIA Cosmos Transfer 2.5

⏱️ Time to complete: 30 min without GPUs, 2 h with

**No GPU needed to start.** All 3 notebooks run on CPU with sample videos and stored results. GPUs are only needed to generate new clips: set `USE_GPUS = True` when you are ready.

Off-road perception models need examples of night rain, snow and smoke, yet these conditions are scarce in recorded driving data. This template takes real ATV footage from TartanDrive 2.0 [1] and uses NVIDIA Cosmos Transfer 2.5 [2] to generate new weather, lighting and seasons for each clip, while the terrain, vehicle motion and camera path stay true to the recording.

![One real drive in six conditions](docs/images/hero.gif)

*A real 5.8-second recording followed by Cosmos Transfer 2.5 outputs for golden hour, night rain, autumn, blue hour, blizzard and rain, all generated from the same clip and its edge map.*

* **Data:** 27 clips from 9 TartanDrive 2.0 drives (CC BY 4.0), 93 frames each at 1024×544.
* **Model:** Cosmos Transfer 2.5, distilled edge control, 4 denoising steps, guardrails on.
* **Ray [6]:** one Ray Data pipeline that calls Ray Serve for generation, plus an interactive Ray Serve application.

Interactive demo of the results: [paint-the-trail.pages.dev/replay](https://paint-the-trail.pages.dev/replay/)

## Start here

1. **Download the sample videos** (about 350 MB, 1 to 2 minutes): 9 real drives, each generated in 10 conditions.

   ```bash
   python scripts/setup_data.py
   ```

2. **Open a notebook.** Each one stands alone:

   | Notebook | Ray library | What you do | Without GPUs (default) | With GPUs (`USE_GPUS = True`) |
   |---|---|---|---|---|
   | [01_prepare_and_generate.ipynb](01_prepare_and_generate.ipynb) | Ray Data, Ray Serve | Clip preparation, then a streaming pipeline that generates on Ray Serve | Sample videos and stored results | Prepares 1 clip and generates 2 conditions on up to 2 GPUs |
   | [02_quality_and_review.ipynb](02_quality_and_review.ipynb) | Ray Data | Scores outputs for structure, temporal stability and color; a failure case | Runs live on CPU over the sample videos | Same |
   | [03_serve.ipynb](03_serve.ipynb) | Ray Serve | Deploys the interactive application and calls its API | Replay mode: the full application on CPU, preset conditions | Live generation on `PAINT_REPLICAS` GPUs |

3. **To generate live**, create a workspace from `Dockerfile` and `compute_config.yaml` (commands are at the top of that file), set `HF_TOKEN` after accepting the NVIDIA Open Model License for the Cosmos models on Hugging Face, then:

   ```bash
   python scripts/setup_data.py --with-weights --with-raw   # Cosmos environment and weights (about 50 GB), 1.5 GB of footage
   ```

| Setting | Default | Meaning |
|---|---|---|
| `USE_GPUS` | `False` | Notebook setting. `True` generates live on GPUs |
| `COSMOS_SHARED` | `/mnt/shared_storage/cosmos-video-augmentation` | Where data, weights and results live; readable by every node. Shared storage is optional, so some Kubernetes clouds do not have it; the default is then under `/mnt/cluster_storage` |
| `PAINT_REPLICAS` | `8` | GPU replicas of the application. Set it to the number of GPUs you have |

## Key findings

All results use guardrails on, 8 A100 80 GB GPUs on separate nodes.

* **Denoising dominates**: 79% of each 80.3-second request.
* **Live generation**: the Ray Serve application generated 8 drives 100.9 seconds after one click.
* **Structure is preserved**: edge F1 against the source is 0.82 for snow, 0.78 for rain, 0.64 for night and 0.53 for fog, where fog hides distant edges by design.

## System design on Ray

![Architecture](docs/images/architecture.png)

| Ray library | Role in this template |
|---|---|
| Ray Data | One row per video: prepare, generate, score. Each row goes to Ray Serve as soon as its clip is prepared, without waiting for other videos. Checkpoints finished videos, so a rerun resumes, and a changed prompt or setting generates new videos. Saves each video's quality flags, step times and GPU |
| Ray Serve (batch) | 1 replica per GPU, each with Cosmos loaded once in its own Python environment. Scales between 1 and 8 replicas, so the job continues when GPUs are taken away |
| Ray Serve (application) | A FastAPI front end that generates with the same code as the batch pipeline (`CosmosGenerator`). In both, Serve prefers a GPU that has already encoded the clip |

![The live application](docs/images/app.gif)

*The application with guardrails on: pick a drive and a condition, and 8 GPUs generate in parallel. The generation period is shown at 12x speed.*

**Design choices**

* **Scale out by clip.** Splitting one clip across GPUs on separate nodes was slower than a single GPU, because every step then crosses the network. Many clips in parallel is the efficient shape on 1-GPU nodes.
* **Cache what does not change.** The encoded edge map depends only on the clip. It is cached on the GPU and reused exactly, and identical requests return stored outputs at once.

## Running at full scale

```bash
python -m offroad_ray.cli fetch     configs/main.yaml        # 9 drives, 13.4 GB
python -m offroad_ray.cli pipeline  configs/main.yaml        # prepare, generate and score 288 clips on up to 8 GPUs
anyscale job submit -f jobs/job.yaml                         # the same run as an Anyscale Job
python -m offroad_ray.cli prepare   configs/main.yaml        # writes the list of drives the application shows
anyscale service deploy -f jobs/service.yaml                 # the application as an Anyscale Service
python scripts/ping_service.py                               # test it end to end (set SERVICE_URL and SERVICE_TOKEN)
```

Prompts live in `configs/conditions.yaml` (fog, rain, night, snow) and `configs/conditions_v3.yaml` (10 more conditions). Rerunning the pipeline only generates what is missing. Use a new `--namespace` after changing the config.

## Template layout

```
├── README.ipynb / README.md
├── 01_prepare_and_generate.ipynb   Ray Data preparation, generation on Ray Serve
├── 02_quality_and_review.ipynb     Ray Data quality pass, color, a failure case
├── 03_serve.ipynb                  Ray Serve application and API
├── notebook_helpers.py             Loading results, video frames and charts
├── serve_app.py                    Entry point for serve run and the Anyscale Service
├── offroad_ray/                    The batch pipeline (pipeline.py), Cosmos engine, quality and Serve code
├── configs/                        Experiment and prompt configuration
├── jobs/                           Anyscale Job and Service definitions
├── results/                        Stored results the notebooks show
├── scripts/                        Data setup, Cosmos environment build, notebook source
├── tests/test_template.py          CPU checks of the sample videos, configs and replay mode
├── tests/test_gpu.py               End-to-end tests on 2 GPUs: lost nodes, reruns, autoscaling, online app
└── Dockerfile, requirements.txt, compute_config.yaml
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Sample videos not found` in a Setup cell | Run `python scripts/setup_data.py` |
| `Cosmos environment not READY` | Run `python scripts/setup_data.py --with-weights`, which builds it on shared storage |
| Gated repository error while staging weights | Accept the NVIDIA Open Model License on each Cosmos model page and set `HF_TOKEN` |
| `no prepared catalog` when starting the application on GPUs | Run `fetch` and `prepare` with `configs/main.yaml` (13.4 GB of footage) |
| `The TartanDrive 2.0 server is not reachable` | The dataset's own server is offline. The notebooks still run without GPUs. Try the download again later |
| Out of memory on the first request | Use 80 GB GPUs: the first request on each GPU peaks at 71 GB |
| Replay mode rejects a custom prompt | Replay mode only has stored outputs for the preset conditions. Set `USE_GPUS = True` to generate any prompt |

## Data sources and licenses

| Resource | Source | License |
|---|---|---|
| Driving footage | TartanDrive 2.0, AirLab, Carnegie Mellon University [1] | CC BY 4.0. Frames were resampled to 16 fps, re-encoded and used as conditioning for generated changes in appearance |
| Cosmos Transfer 2.5, Cosmos-Reason1, Cosmos-Guardrail1 | NVIDIA [2], [3], [4] | NVIDIA Open Model License; code Apache 2.0 |
| Qwen3Guard-Gen-0.6B, SigLIP | Qwen [5], Google [7] | Apache 2.0 |
| Ray | Anyscale and the Ray community [6] | Apache 2.0 |

## References

1. Sivaprakasam, M., Maheshwari, P., Guaman Castro, M., et al. TartanDrive 2.0: More Modalities and Better Infrastructure to Further Self-Supervised Learning Research in Off-Road Driving Tasks. arXiv:2402.01913 (2024). Dataset: theairlab.org/TartanDrive2
2. NVIDIA. World Simulation with Video Foundation Models for Physical AI. arXiv:2511.00062 (2025). Code: github.com/nvidia-cosmos/cosmos-transfer2.5
3. NVIDIA. Cosmos-Reason1: From Physical Common Sense To Embodied Reasoning. arXiv:2503.15558 (2025)
4. NVIDIA. Cosmos World Foundation Model Platform for Physical AI. arXiv:2501.03575 (2025)
5. Zhao, H., Yuan, C., Huang, F., et al. Qwen3Guard Technical Report. arXiv:2510.14276 (2025)
6. Moritz, P., Nishihara, R., Wang, S., et al. Ray: A Distributed Framework for Emerging AI Applications. OSDI (2018). arXiv:1712.05889
7. Zhai, X., Mustafa, B., Kolesnikov, A., Beyer, L. Sigmoid Loss for Language Image Pre-Training. arXiv:2303.15343 (2023)
