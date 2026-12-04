"""Isolated CUDA/CPU smoke: up to eight transitions, PPO, save/restore and replay."""
import argparse
from pathlib import Path

from n3_paper_runtime import PAPER_BATCHES
from n3_paper_runtime import resolve
from report_n3_dropped_paper import Audit
from uav_research.diffusion_dppo.evaluation import evaluate
from uav_research.diffusion_dppo.learner import DiffusionLearner
from uav_research.diffusion_dppo.runner import train_online
from uav_research.diffusion_dppo.storage import load
from uav_research.runtime import atomic_json, resolve_output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group', choices=sum(PAPER_BATCHES, ()), action='append', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--label', required=True)
    args = p.parse_args()
    if not args.label.isalnum():
        p.error('Use an alphanumeric label for a new smoke directory')
    root = resolve_output(Path('acceptance') / ('n3-paper-' + args.label))
    for group in args.group:
        _, cfg, _, _ = resolve(group, args.device, 'n3-paper')
        # Test the main physical scale, but not the formal rollouts or test scenes.
        cfg.env.horizon = 4
        cfg.run.num_envs = 2
        cfg.run.validation_seeds = [891040, 891041]
        cfg.run.total_steps = 4
        cfg.run.eval_interval = 4
        cfg.run.tensorboard = False
        cfg.algo.rollout_steps = 2
        cfg.algo.ppo_epochs = cfg.algo.ppo_minibatches = 1
        target = root / group
        first = train_online(cfg, target)
        cfg.run.total_steps = 8
        last = train_online(cfg, target, resume=first['full_checkpoint'])
        assert last['status'] == 'complete' and last['env_steps'] == 8
        saved = load(target / 'last.pt', cfg, {'dppo_model'})
        learner = DiffusionLearner(cfg, args.device)
        learner.load_state_dict(saved['learner'])
        audit = Audit(cfg.env.horizon, 881870, group == 'N3-Dropped-U2')
        evaluate(cfg, learner.actor, [891040, 891041], target / 'audit', action_seed=881870,
                 transition_observer=audit)
        assert len(audit.hashes()) == 2
        if group == 'N3-Dropped-U2':
            assert len(audit.rows) == 24
        atomic_json(target / 'verified_smoke.json', dict(steps=last['env_steps'],
                    optimizer_steps=last['optimizer_steps'], scene_hashes=audit.hashes()))


if __name__ == '__main__':
    main()
