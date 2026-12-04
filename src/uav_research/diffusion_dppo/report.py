"""Evaluate one frozen online policy on the configured validation scenes."""
from pathlib import Path

from ..runtime import atomic_json
from ..topk_diagnostic import file_hash
from .config import from_dict
from .evaluation import evaluate
from .learner import DiffusionLearner
from .storage import configure as configure_runtime, load


def evaluate_checkpoint(path, output, device="cpu", seeds=None, moment_repeats=64):
    data = load(path, kinds={"dppo_model", "dppo_full"})
    cfg = from_dict(data["config"])
    cfg.run.device = device
    cfg.diffusion.actor_update_devices = []  # Frozen evaluation never replicates PPO gradients.
    selected_device = configure_runtime(cfg)
    critic = DiffusionLearner(cfg, selected_device)
    critic.load_state_dict(data["learner"])
    actor = critic.actor
    actor.eval()
    result = evaluate(cfg, actor, seeds or cfg.run.validation_seeds, output,
                      critic=critic, moment_repeats=moment_repeats)
    atomic_json(Path(output)/"provenance.json", dict(evaluation_data_version=2, checkpoint=str(path),
        sha256=file_hash(Path(path)/"metadata.pt" if Path(path).is_dir() else path),
        env_steps=data.get("env_steps", 0),
        moment_repeats=moment_repeats, scene_seeds=seeds or cfg.run.validation_seeds,
        action_seed=cfg.run.evaluation_action_seed, device=device))
    return result
