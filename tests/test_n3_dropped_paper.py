from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from n3_paper_runtime import PAPER_BATCHES, PAPER_TEST_SCENES
from n3_paper_runtime import manifest, resolve
from report_n3_dropped_paper import Audit
from uav_research.diffusion_dppo.environment import (
    ServiceEnvironment, local_link_scores, refill_association, resolve_topk,
)
from uav_research.diffusion_dppo.observations import ServiceAction
from uav_research.system_ablation.encoding import without_ue_counts


def test_eight_frozen_variants_and_test_split():
    m = manifest('n3-paper')
    assert m['batches'] == [list(x) for x in PAPER_BATCHES]
    assert len(set(sum(PAPER_BATCHES, ()))) == 8
    for batch in PAPER_BATCHES:
        for group in batch:
            first, final, _, _ = resolve(group, suite='n3-paper')
            assert first.run.total_steps == 1_000_000 and final.run.total_steps == 10_000_000
            assert final.env.neighbor_slots == 3 and final.env.fixed_obs_dim == 33
            assert not final.diffusion.ablation['score_actions']
            assert not set(PAPER_TEST_SCENES) & set(final.run.validation_seeds)


def test_no_ue_count_mask_keeps_positions_and_inputs():
    _, cfg, _, _ = resolve('N3-Dropped-NoUE', suite='n3-paper')
    fixed = torch.ones(2, cfg.env.fixed_obs_dim)
    result = without_ue_counts(fixed, cfg.env)
    assert torch.where(result[0] == 0)[0].tolist() == [4, 16, 22, 28, 32]
    assert fixed.all()


def test_refill_keeps_p0_and_excludes_new_or_failed_edges():
    before = np.array([[1, 1, 0, 1], [1, 0, 0, 0]], dtype=bool)
    after = np.array([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=bool)
    score = np.array([[.9, .7, .95, .8], [.99, .0, .0, .0]])
    original, props, valid = resolve_topk(before, after, score, 2)
    for compiled in (False, True):
        final, pf, vf, extra = refill_association(before, after, score, 2, compiled)
        np.testing.assert_array_equal(props, pf)
        np.testing.assert_array_equal(valid, vf)
        assert (final >= original).all()
        assert np.flatnonzero(final[0]).tolist() == [1]
        assert np.flatnonzero(final[1]).tolist() == [0]
        assert extra['refill_recovered_users'] == 1 and extra['refill_proposals'] == 1


def test_service_exec_and_external_audit_are_paired():
    _, cfg, _, _ = resolve('N3-Dropped-U2', suite='n3-paper')
    paths = []
    for rule in ('sinr_topk', 'beacon_topk', 'sinr_refill_topk'):
        cfg.diffusion.ablation['association'] = rule
        cfg.validate()
        e = ServiceEnvironment(cfg.env)
        obs, _, _ = e.reset(887012)
        a = Audit(3, 1, rule == 'sinr_topk')
        for t in range(3):
            a('before', t, [887012], [e])
            quality = e.uplink.copy() if rule == 'beacon_topk' else e.Y.copy()
            threshold = cfg.env.sensing_threshold_db if rule == 'beacon_topk' else cfg.env.sinr_threshold_db
            action = ServiceAction(np.zeros((18, 2)), np.zeros(len(obs.candidate_ids)),
                                   obs.candidate_ids, np.r_[0, np.cumsum(obs.candidate_lengths)])
            obs, _, _, _, _, info = e.step(action)
            a('after', t, [887012], [e])
            np.testing.assert_allclose(e.last_scores, local_link_scores(quality, threshold))
            assert (e.C.sum(1) <= 10).all() and (e.C.sum(0) <= 1).all()
            assert ('refill_rounds' in info) == (rule == 'sinr_refill_topk')
        if rule == 'sinr_topk':
            assert len(a.rows) == 9
        paths.append(a.hashes())
    assert paths[0] == paths[1] == paths[2]


def test_queue_blocks_second_batch_on_incomplete_first(tmp_path, monkeypatch):
    import pytest
    import queue_n3_dropped_paper as queue

    groups = sum(PAPER_BATCHES, ())
    starts, exits = [], []
    design = manifest('n3-paper')
    monkeypatch.setattr(queue, 'manifest', lambda _: design)
    reference = tmp_path / design['reference_output']
    monkeypatch.setattr(queue, 'file_hash', lambda _: design['reference_best_sha256'])
    monkeypatch.setattr(queue, 'resolve', lambda g, *_: (None, None, tmp_path / 'stage' / g, tmp_path / g))
    monkeypatch.setattr(queue, 'preflight', lambda *_: None)
    monkeypatch.setattr(queue, 'verify_idle', lambda _: None)
    monkeypatch.setattr(queue, 'validate_devices', lambda *_: None)
    monkeypatch.setattr(queue.shutil, 'disk_usage', lambda _: type('Free', (), {'free': 50 * 2**30})())
    monkeypatch.setattr(queue, 'finished', lambda path: path == reference or path.name in exits)
    (tmp_path / 'logs/n3_dropped_paper_ablation_10m').mkdir(parents=True)
    failed = {groups[1]}

    class Process:
        def __init__(self, command, **_):
            self.group = command[command.index('--group') + 1]
            if self.group in PAPER_BATCHES[1]:
                assert set(PAPER_BATCHES[0]).issubset(exits)
            starts.append(self.group)
            self.pid = 123

        def wait(self):
            if self.group in failed:
                return 1
            exits.append(self.group)
            return 0

    monkeypatch.setattr(queue.subprocess, 'Popen', Process)
    with pytest.raises(RuntimeError, match='Batch 1 stopped'):
        queue.run_queue(tmp_path, ['0', '1', '2', '3'], ['0', '1', '2', '3'])
    assert starts == list(PAPER_BATCHES[0])
    failed.clear()
    starts.clear()
    queue.run_queue(tmp_path, ['0', '1', '2', '3'], ['0', '1', '2', '3'])
    assert starts == [groups[1], *PAPER_BATCHES[1]]


def test_rebuild_blind_result_from_paired_data(tmp_path):
    from n3_paper_runtime import PAPER_REFERENCE
    from report_n3_dropped_paper import RULES, output_report
    from uav_research.runtime import atomic_json
    from uav_research.system_ablation.report import write_csv

    scenes, action = [11, 12], 9981
    groups = (PAPER_REFERENCE, *sum(PAPER_BATCHES, ()))
    lock = dict(scenes=scenes, action_seeds=[action], runs={g: {} for g in groups})
    atomic_json(tmp_path / 'external_pairing.json', {'fixture': True})
    names = ['coverage', 'throughput_bps', 'reward', 'effective_action_norm_mean']
    for i, group in enumerate(groups):
        for kind in ('best', 'last'):
            target = tmp_path / group / 'test' / kind / str(action)
            provenance = dict(run_id=group, kind=kind, split='test', action_seed=action, env_steps=10_000_000,
                              config={'env': dict(num_uavs=18, max_speed=30, dt=1, uav_boundary='reflect')})
            atomic_json(target / 'provenance.json', provenance)
            atomic_json(target / 'complete.json', {'status': 'complete'})
            metrics = np.broadcast_to([.6, (900 - 5 * i) * 1e6, .72, .2], (2, 400, 4))
            np.savez(target / 'step_metrics.npz', metrics=metrics, names=names, scene_seeds=scenes)
            if group == PAPER_REFERENCE and kind == 'best':
                rows = [dict(scene=s, action_seed=action, step=t, rule=rule, served_ues=90,
                             throughput_mbps=900, refill_rounds=0, refill_proposals=0)
                        for s in scenes for t in range(301, 401) for rule in RULES]
                write_csv(target / 'association_shadow.csv', rows)
    output_report(tmp_path, lock)
    assert '| 60.00% | 900.00 | 10.00 |' in (tmp_path / 'report.md').read_text()
    assert (tmp_path / 'figures/paper_ablation/best_episode_curves.png').exists()


def test_parallel_test_requires_identical_paths_across_workers(tmp_path):
    import pytest
    from report_n3_dropped_paper import confirm_pairing
    from uav_research.runtime import atomic_json

    scenes, seed = [920000, 920001], 992001
    item = dict(sha256='locked_hash', env_steps=10_000_000)
    lock = dict(scenes=scenes, action_seeds=[seed],
                runs={g: {'best': item} for g in ('reference', 'control')})
    paths = {str(s): dict(initial=str(s), ue_path=f'path{s}') for s in scenes}
    for group in lock['runs']:
        target = tmp_path / group / 'test' / 'best' / str(seed)
        atomic_json(target / 'complete.json', {'status': 'complete'})
        atomic_json(target / 'external_paths.json', paths)
        atomic_json(target / 'provenance.json', dict(**item, run_id=group, kind='best', split='test',
                                                    scene_seeds=scenes, action_seed=seed))
    confirm_pairing(tmp_path, lock)
    changed = {**paths, str(scenes[0]): dict(initial=str(scenes[0]), ue_path='different')}
    atomic_json(target / 'external_paths.json', changed)
    with pytest.raises(ValueError, match='Exogenous paths mismatch'):
        confirm_pairing(tmp_path, lock)
