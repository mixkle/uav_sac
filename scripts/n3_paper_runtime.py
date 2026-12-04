"""Configuration and two-stage training for the final N3 paper experiments."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path

from uav_research.config import load_config
from uav_research.runtime import resolve_output
from uav_research.diffusion_dppo.config import contract
from uav_research.diffusion_dppo.storage import ensure_budget, load
from uav_research.diffusion_dppo.continuation import prepare_continuation

ROOT = Path(__file__).resolve().parents[1]
SUITE = "n3-paper"

PAPER_BATCHES = (
    ('N3-Dropped-Gaussian', 'N3-Dropped-NoHop', 'N3-Dropped-U2', 'N3-Dropped-U4'),
    ('N3-Dropped-NoUE', 'N3-Dropped-U3', 'N3-Dropped-BeaconTopK', 'N3-Dropped-RefillTopK'),
)
PAPER_REFERENCE = 'M2-N3-DroppedNeighborAdj'
PAPER_TEST_SCENES = list(range(920000, 920100))
PAPER_TEST_ACTION_SEEDS = [992001, 992002, 992003]

def manifest(suite=SUITE):
    if suite != SUITE:
        raise ValueError(f'Unknown experiment suite: {suite}')
    return json.loads((ROOT/'configs/n3_dropped_paper_ablation_10m/manifest.json').read_text())


def select_checkpoint(cfg, original, target, source_steps=1_000_000):
    """Never silently restart, fall back behind published logs, or load best.pt."""
    original,target=Path(original),Path(target)
    candidates=sorted(p for p in (target/'checkpoints').glob('full_[0-9]*')
                      if (p/'index.json').is_file() and (p/'metadata.pt').is_file())
    if candidates:
        if not (target/'continuation.json').is_file():
            raise ValueError('Existing target checkpoint lacks continuation provenance')
        marker=json.loads((target/'continuation.json').read_text())
        if Path(marker['source_run']).resolve()!=original.resolve() or marker['source_steps']!=source_steps:
            raise ValueError('Target belongs to another source run')
        checkpoint=candidates[-1]
    else:
        checkpoint=original/f'checkpoints/full_{source_steps:09d}'
        if target.exists():
            marker=target/'continuation.json'
            if not marker.is_file():
                raise FileExistsError('Target already exists without continuation provenance')
            saved_marker=json.loads(marker.read_text())
            if Path(saved_marker['source_checkpoint']).resolve()!=checkpoint.resolve():
                raise ValueError('Target belongs to another source checkpoint')
    state=load(checkpoint,cfg,{'dppo_full'})
    if checkpoint.parent.parent.resolve()==original.resolve() and state['env_steps']!=source_steps:
        raise ValueError('Original final checkpoint must match the completed source budget')
    if state['env_steps']>=cfg.run.total_steps:
        raise ValueError('Target budget already completed')
    if state['num_envs']!=cfg.run.num_envs:
        raise ValueError('Environment count changed')
    # Catch partial updates written after the last resumable safe point.
    for name in ('metrics.csv','validation.csv'):
        if (target/name).exists():
            with (target/name).open(newline='') as stream:
                if any(int(row['env_steps'])>state['env_steps'] for row in csv.DictReader(stream)):
                    raise ValueError('Target logs are newer than the full checkpoint; refusing rollback')
    return checkpoint,state


def resolve(group, device='cpu', suite=SUITE):
    meta = manifest(suite)
    entry = meta['reference'] if group == PAPER_REFERENCE else meta['runs'][group]
    source = ROOT/meta['reference_config']
    if hashlib.sha256(source.read_bytes()).hexdigest() != meta['reference_sha256']:
        raise ValueError('Reference M2 config changed; review and rebuild this suite')
    configs = []
    for prefix in ('stage1_',''):
        path = ROOT/entry[prefix+'config']
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry[prefix+'sha256']:
            raise ValueError('Control configuration hash changed')
        cfg = load_config(path)
        cfg.run.device = device
        cfg.run.cpu_threads = int(os.environ.get('UAV_TORCH_THREADS',cfg.run.cpu_threads))
        cfg.run.numba_threads = int(os.environ.get('UAV_NUMBA_THREADS',cfg.run.numba_threads))
        cfg.validate()
        configs.append(cfg)
    first, final = configs
    if first.run.total_steps != 1_000_000 or final.run.total_steps != 10_000_000 or contract(first) != contract(final):
        raise ValueError('Expected frozen 1M -> cumulative 10M schedule')
    return first, final, resolve_output(entry['stage1_output']), resolve_output(entry['output'])


def latest_full(cfg, output):
    """Refuse dirty log rollback instead of silently repeating updates."""
    candidates = sorted(p for p in (output/'checkpoints').glob('full_[0-9]*')
                        if (p/'index.json').is_file() and (p/'metadata.pt').is_file())
    if not candidates:
        raise FileNotFoundError(f'No complete checkpoint in existing run: {output}')
    checkpoint = candidates[-1]
    state = load(checkpoint, cfg, {'dppo_full'})
    for name in ('metrics.csv','validation.csv'):
        path = output/name
        if path.exists():
            with path.open() as stream:
                if any(int(r['env_steps']) > state['env_steps'] for r in csv.DictReader(stream)):
                    raise ValueError(f'{path} is newer than the checkpoint; refusing rollback')
    return checkpoint, state


def preflight(group, device='cpu', resume=False, suite=SUITE):
    first, final, source, target = resolve(group, device, suite)
    ensure_budget(final, target)
    if not resume and (source.exists() or target.exists()):
        raise FileExistsError('Experiment output already exists; use --auto-resume explicitly')
    result = dict(group=group, output=str(target), stage1_output=str(source),
        stage1_steps=first.run.total_steps,total_steps=final.run.total_steps,
        neighbor_slots=final.env.neighbor_slots,fixed_observation_dim=final.env.fixed_obs_dim,
        observation_self_adjacency=final.env.observation_self_adjacency,
        observation_neighbor_adjacency=final.env.observation_neighbor_adjacency,
        observation_drop_neighbor_adjacency=final.env.observation_drop_neighbor_adjacency,
        critic_state_dim=final.env.state_dim,motion_rule=final.diffusion.ablation['motion_rule'],
        ue_context=final.diffusion.ablation['ue_context'],
        source_steps=0, resume_checkpoint=None, formal_training_started=False)
    if resume:
        if not source.exists():
            raise FileNotFoundError('No stage1 run; resume never starts a fresh experiment')
        checkpoint, state = latest_full(first, source)
        if state['env_steps'] > first.run.total_steps:
            raise ValueError('Stage1 exceeds its budget')
        if state['env_steps'] == first.run.total_steps:
            del state
            checkpoint, state = select_checkpoint(final, source, target,first.run.total_steps)
        elif target.exists():
            raise ValueError('Final stage exists but stage1 is incomplete')
        result.update(source_steps=state['env_steps'],resume_checkpoint=str(checkpoint))
    return result


def run(group, device='cpu', resume=False, suite=SUITE):
    first, final, source, target = resolve(group, device, suite)
    lock_stem = 'n3_dropped_paper_ablation'
    lock_path = resolve_output(f'.locks/{lock_stem}_10m_{group}.lock')
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(preflight(group,device,resume,suite),indent=2),flush=True)
        from uav_research.diffusion_dppo.runner import train_online
        checkpoint = None
        state = None
        if source.exists():
            checkpoint, state = latest_full(first,source)
        if state is None or state['env_steps'] < first.run.total_steps:
            del state
            print(f'{group}: stage1 start/resume, fresh origin -> 1M',flush=True)
            result = train_online(first,source,resume=checkpoint)
            if result['status'] != 'complete':
                print('Stage1 interrupted safely; NOT starting stage2.',flush=True)
                return result
        else:
            del state
        checkpoint, state = select_checkpoint(final,source,target,first.run.total_steps)
        del state
        if not (target/'continuation.json').exists():
            prepare_continuation(final,checkpoint,target)
        print(f'{group}: full-state continuation -> cumulative 10M',flush=True)
        return train_online(final,target,resume=checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'check'])
    parser.add_argument('--suite', choices=[SUITE], default=SUITE)
    parser.add_argument('--group', choices=(PAPER_REFERENCE, *sum(PAPER_BATCHES, ())), required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--auto-resume', action='store_true')
    args = parser.parse_args()
    action = run if args.command == 'train' else preflight
    result = action(args.group, args.device, args.auto_resume, args.suite)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if args.command == 'check' or result['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
