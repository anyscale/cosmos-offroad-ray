"""The GPU half of both the batch pipeline and the online app: Cosmos on Ray Serve, one replica per GPU."""
import asyncio
import os

from ray import serve

from offroad_ray.inference.engine import ChildFailure, CosmosEngine

# Serve remembers this many recent clips per GPU and drops the oldest first. Only IDs, not videos or models.
CLIPS_TRACKED_PER_GPU = 12


@serve.deployment(max_ongoing_requests=1, ray_actor_options={"num_gpus": 1, "num_cpus": 4},
                  health_check_period_s=30, health_check_timeout_s=120, graceful_shutdown_timeout_s=900)
class CosmosGenerator:
    """One GPU with Cosmos loaded.

    Call it with the clip's ID, so that Serve prefers a GPU that has already encoded the clip:
    ``handle.options(multiplexed_model_id=clip_id).generate.remote(request)``
    """

    def __init__(self, settings: dict):
        self.engine = CosmosEngine(os.getpid(), settings)

    @serve.multiplexed(max_num_models_per_replica=CLIPS_TRACKED_PER_GPU)
    async def _register_clip(self, clip_id: str) -> None:
        """Tells Serve that this GPU has the clip, so that it prefers this GPU for the clip's next requests.

        Loads nothing: Cosmos stays in GPU memory for every clip. The clip's encoded edge map is cached
        separately, inside the Cosmos process (``encode_cache``), so a repeat request here skips that step.
        """

    async def generate(self, request: dict) -> dict:
        # Before generating, so that Serve already knows while this video is being made.
        await self._register_clip(serve.get_multiplexed_model_id())  # the ID the caller set: the clip
        try:
            return await asyncio.to_thread(self.engine.generate, request)
        except ChildFailure:
            os._exit(1)  # Cosmos crashed: exit, so Serve starts a fresh replica

    def check_health(self) -> None:
        if self.engine.proc.poll() is not None:
            raise RuntimeError("cosmos subprocess exited")
