"""Run the two fixed four-GPU N3 paper batches with a completion barrier."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from n3_paper_runtime import PAPER_BATCHES
from n3_paper_runtime import ROOT, manifest, preflight, resolve
from uav_research.topk_diagnostic import file_hash

SUITE = 'n3-paper'


def log(message):
    print(f'[{datetime.now().isoformat(timespec="seconds")}] {message}', flush=True)


def finished(path):
    marker = path / 'manifest.json'
    if not marker.is_file():
        return False
    state = json.loads(marker.read_text())
    if state['status'] != 'complete':
        return False
    if state['env_steps'] != 10_000_000 or not all((path / f'{kind}.pt').is_file()
                                                 for kind in ('best', 'last')):
        raise RuntimeError(f'Invalid 10M completion record: {path}')
    return True


def validate_devices(gpus, masks):
    if len(gpus) != 4 or len(set(gpus)) != 4 or any(not g.isdecimal() for g in gpus):
        raise ValueError('Select four distinct numeric physical GPU IDs')
    if len(masks) != 4:
        raise ValueError('Select four CPU masks')
    used = set()
    for mask in masks:
        cpus = set()
        for part in mask.split(','):
            limits = [int(n) for n in part.split('-')]
            if not 1 <= len(limits) <= 2 or limits[0] > limits[-1]:
                raise ValueError(f'Invalid CPU mask: {mask}')
            cpus.update(range(limits[0], limits[-1] + 1))
        if len(cpus) < 4 or cpus & used or not cpus <= os.sched_getaffinity(0):
            raise ValueError('CPU masks must be available, disjoint and have at least 4 CPUs')
        used.update(cpus)


def verify_idle(gpus):
    if not gpus:
        return
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True)
    busy = {line.split(',')[0].strip() for line in apps.splitlines()}
    for gpu in gpus:
        status = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=uuid,memory.used',
                                          '--format=csv,noheader,nounits'], text=True).strip()
        uuid, memory = [field.strip() for field in status.split(',')]
        if uuid in busy or int(memory) > 512:
            raise RuntimeError(f'Physical GPU {gpu} is busy; wait for it to become idle')


def run_queue(data, gpus, masks, check_only=False):
    design = manifest(SUITE)
    reference = data / design['reference_output']
    if not finished(reference) or file_hash(reference / 'best.pt') != design['reference_best_sha256']:
        raise RuntimeError('The frozen N3-Dropped reference is missing or has the wrong hash')
    validate_devices(gpus, masks)
    if tuple(tuple(batch) for batch in design['batches']) != PAPER_BATCHES:
        raise ValueError('Batch matrix and manifest differ')
    # All eight configurations and recovery paths must pass before training.
    plan = []
    for batch in PAPER_BATCHES:
        pending = []
        for slot, group in enumerate(batch):
            _, _, source, target = resolve(group, 'cpu', SUITE)
            if finished(target):
                log(f'SKIP completed {group}')
                continue
            resume = source.exists() or target.exists()
            preflight(group, 'cpu', resume, SUITE)
            pending.append((slot, group, target, resume))
            log(f'CHECK {group}: GPU={gpus[slot]} CPU={masks[slot]} resume={resume}')
        plan.append(pending)
    if not any(plan):
        log('All eight groups already complete')
        return
    if shutil.disk_usage(data).free < 31 * 2**30:
        raise OSError('Need 31 GiB free on the data disk before starting')
    verify_idle({gpus[slot] for batch in plan for slot, _, _, _ in batch})
    if check_only:
        log('Preflight passed; no training started')
        return

    logs = data / 'logs/n3_dropped_paper_ablation_10m'
    stop = False
    active = []

    def interrupt(signum, _):
        nonlocal stop
        stop = True
        for _, proc, _ in active:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)

    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        for index, batch in enumerate(plan, 1):
            if not batch:
                continue
            verify_idle({gpus[slot] for slot, _, _, _ in batch})
            log(f'BATCH {index} START')
            with ExitStack() as stack:
                try:
                    for slot, group, target, resume in batch:
                        if stop:
                            break
                        stream = stack.enter_context((logs / f'{group}.log').open('a'))
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[slot], UAV_CPU_AFFINITY=masks[slot])
                        command = ['bash', str(ROOT / 'scripts/train_m2_controls_server.sh'),
                                   'train', '--suite', SUITE, '--group', group]
                        if resume:
                            command.append('--auto-resume')
                        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                        active.append((group, proc, target))
                        if stop and proc.poll() is None:
                            proc.terminate()
                        log(f'START {group} GPU={gpus[slot]} PID={proc.pid}')
                except BaseException:
                    interrupt(signal.SIGTERM, None)
                    for _, proc, _ in active:
                        proc.wait()
                    raise
                exited = [(group, target, proc.wait()) for group, proc, target in active]
                active.clear()
                failed = []
                for group, target, code in exited:
                    if code != 0 or not finished(target):
                        failed.append(f'{group} (exit {code}, incomplete)')
                    log(f'EXIT {group} exit={code}')
                if stop or failed:
                    raise RuntimeError(f'Batch {index} stopped; subsequent batches were not started: {failed}')
            log(f'BATCH {index} COMPLETE')
        log('ALL EIGHT TRAINING RUNS COMPLETE')
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    data = Path(os.environ['UAV_DATA_ROOT'])
    logs = data / 'logs/n3_dropped_paper_ablation_10m'
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_queue(data, os.environ.get('UAV_N3_GPUS', '0,1,2,3').split(','),
                  os.environ.get('UAV_N3_CPUSETS', '0-5|6-11|12-17|18-23').split('|'), args.check_only)


if __name__ == '__main__':
    sys.exit(main())
