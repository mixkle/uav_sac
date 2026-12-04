"""Run the locked paper test on separate GPUs; each worker owns its test directories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Empty, Queue
from shutil import copy2
import subprocess
import sys

from report_n3_dropped_paper import collect, confirm_pairing, lock_inputs, output_report, manifest, SUITE
from uav_research.runtime import resolve_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3'])
    parser.add_argument('--cpus', nargs='+', default=['0-5', '6-11', '12-17', '18-23'])
    parser.add_argument('--output', default='analysis/n3_dropped_paper_ablation_test')
    parser.add_argument('--worker', nargs=3, metavar=('GROUP', 'CHECKPOINT', 'ACTION_SEED'),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = resolve_output(args.output)
    if args.worker:
        lock = json.loads((output / 'blind_lock.json').read_text())
        group, kind, seed = args.worker
        lock['runs'] = {group: {kind: lock['runs'][group][kind]}}
        if int(seed) not in lock['action_seeds']:
            raise ValueError('Action seed is not part of the frozen test')
        lock['action_seeds'] = [int(seed)]
        collect(output, lock, 'cuda:0', write_pairing=False)
        return
    if len(args.gpus) != len(args.cpus):
        parser.error('Supply one CPU set per worker')
    occupied = set()
    for mask in args.cpus:
        cores = set()
        for interval in mask.split(','):
            lo, _, hi = interval.partition('-')
            cores.update(range(int(lo), int(hi or lo) + 1))
        if not cores or occupied.intersection(cores):
            parser.error('Worker CPU sets must be nonempty and disjoint')
        occupied.update(cores)
    lock = lock_inputs(manifest(SUITE), output)
    jobs = Queue()
    for kind in ('best', 'last'):
        for group in lock['runs']:
            for seed in lock['action_seeds']:
                target = output / group / 'test' / kind / str(seed) / 'complete.json'
                if not target.is_file():
                    jobs.put((group, kind, seed))
    logs = output / 'logs'
    logs.mkdir(exist_ok=True)
    for group, kinds in lock['runs'].items():
        src = Path(kinds['last']['path']).parent
        dest = output / group / 'training_data'
        dest.mkdir(parents=True, exist_ok=True)
        for name in ('manifest.json', 'validation.csv', 'metrics.csv'):
            if (src / name).is_file():
                copy2(src / name, dest / name)

    def work(gpu, cpu):
        while True:
            try:
                group, kind, seed = jobs.get_nowait()
            except Empty:
                return
            path = logs / f'{group}_{kind}_{seed}.log'
            print(f'START GPU{gpu} {group} {kind} seed={seed}', flush=True)
            with path.open('a') as log:
                subprocess.run(['taskset', '-c', cpu, sys.executable, '-u', __file__, '--worker',
                                group, kind, str(seed), '--output', str(output)],
                               env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu, 'NUMBA_NUM_THREADS': '2'}, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            print(f'COMPLETE GPU{gpu} {group} {kind} seed={seed}', flush=True)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        workers = [pool.submit(work, gpu, cpu) for gpu, cpu in zip(args.gpus, args.cpus)]
        for worker in workers:
            worker.result()
    confirm_pairing(output, lock)
    output_report(output, lock)
    print(f'Report: {output}/report.md', flush=True)


if __name__ == '__main__':
    main()
