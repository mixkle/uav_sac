"""Paired held-out paper evaluation; the test scenes never enter the training runner."""
import argparse
import csv
from hashlib import sha256
import json

import numpy as np

from n3_paper_runtime import PAPER_BATCHES, PAPER_REFERENCE, PAPER_TEST_SCENES, PAPER_TEST_ACTION_SEEDS
from n3_paper_runtime import manifest
from queue_n3_dropped_paper import SUITE, finished
from uav_research.diffusion_dppo.config import from_dict
from uav_research.diffusion_dppo.environment import local_link_scores, refill_association, resolve_topk
from uav_research.diffusion_dppo.evaluation import evaluate
from uav_research.diffusion_dppo.learner import DiffusionLearner
from uav_research.diffusion_dppo.storage import configure, load
from uav_research.runtime import atomic_json, resolve_output, seed_all
from uav_research.system_ablation.report import rebuild, write_csv
from uav_research.topk_diagnostic import file_hash

RULES = ('SINR-TopK', 'BeaconTopK', 'RefillTopK')
GROUP_DESCRIPTIONS = {
    PAPER_REFERENCE: (
        '扩散 DPPO 的 actor 只输出运动；使用指数跳数缩放，逐个编码并均值聚合全部感知 UE，按动作前下行 SINR 执行一轮 Top-K。'
        '最多观察三个邻居，删除自身及邻居的直连邻接向量。',
        '论文主方法；Best 为原验证集选出的 5,200,448 步检查点。'),
    'N3-Dropped-Gaussian': (
        '将扩散 DPPO 换为仅输出运动的 Gaussian MAPPO，保留圆盘动作、观测、缩放和关联规则。',
        '比较两套运动学习方案；同时改变了策略分布和训练算法。'),
    'N3-Dropped-NoHop': (
        '关闭指数跳数速度缩放，保留最大指令速度、边界反射和反射后的实际位移历史。',
        '检验缩放对覆盖、吞吐、覆盖波动及总航程的影响。'),
    'N3-Dropped-U2': (
        '保留全部感知 UE 和人数特征，以各特征的均值、二阶矩及最大值替代逐 UE 编码与均值聚合。',
        '比较学习式集合聚合与人工统计量。'),
    'N3-Dropped-U4': (
        '按信标 SNR 选最强 10 个感知 UE，固定排序、补零并用掩码区分空槽后拼接；保留全体感知人数。',
        '与 U3 比较相同 Top-10 输入下的两种表示方式。'),
    'N3-Dropped-NoUE': (
        '屏蔽 actor 的 UE 集合、感知人数、本机及邻居服务人数，以及上一时刻感知人数；保留位置、联网跳数、基站和位移历史。',
        '检验直接 UE 观测的贡献；环境仍正常感知 UE 并执行服务关联。'),
    'N3-Dropped-U3': (
        '使用与 U4 相同的最强 10 个感知 UE 和全体感知人数，对保留的 UE 逐个编码再均值聚合。',
        '与原方法比较截断集合的影响；与 U4 比较聚合和拼接。'),
    'N3-Dropped-BeaconTopK': (
        '将一轮 Top-K 的排序依据从动作前下行 SINR 换成上行信标 SNR；下行服务门槛、候选时序和动作后过滤保持不变。',
        '检验两种关联评分在相同物理约束下的效果。'),
    'N3-Dropped-RefillTopK': (
        '先执行原一轮 SINR Top-K，再让有空位的 UAV 向仍满足条件的未尝试旧候选继续提议，只补未服务 UE，不撤销已有连接。',
        '检验补位能恢复多少覆盖和吞吐，以及需要多少额外提议。'),

}


def group_introduction(groups):
    rows = ['## 实验组简介', '',
            '除下表所列改动外，两批八组沿用原方法的场景、容量和覆盖＋0.1×归一化吞吐奖励。'
            'UE 观测消融只改变 actor 输入，环境中的 UE 感知判定、服务候选和 critic 输入保持不变。'
            '两批各组均训练至累计 10M；Best 和 Last 是同一次训练中按验证结果选出的最佳检查点和最终检查点。', '',
            '| 组别 | 相对原方法的设置或改动 | 比较目的 |',
            '|---|---|---|']
    for group in groups:
        setup, purpose = GROUP_DESCRIPTIONS[group]
        rows.append(f'| `{group}` | {setup} | {purpose} |')
    return rows + ['']


def candidate_mask(env):
    obs = env.obs
    mask = np.zeros_like(env.C, dtype=bool)
    mask[np.repeat(np.arange(env.cfg.num_uavs), obs.candidate_lengths), obs.candidate_ids] = True
    return mask


class Audit:
    """Audit external pairing; optionally run counterfactuals without mutating the rollout."""

    def __init__(self, horizon, action_seed, shadow):
        self.tail = max(0, horizon - 100)
        self.action_seed = action_seed
        self.shadow = shadow
        self.initial = {}
        self.ue_paths = {}
        self.pre = {}
        self.rows = []

    @staticmethod
    def raw(arr):
        return np.ascontiguousarray(arr, dtype='<f8').tobytes()

    def __call__(self, phase, t, seeds, envs):
        for scene, env in zip(seeds, envs):
            if phase == 'before':
                if t == 0:
                    self.initial[scene] = sha256(self.raw(env.uav_xy) + self.raw(env.user_xy)).hexdigest()
                    self.ue_paths[scene] = sha256(self.raw(env.user_xy))
                if self.shadow and t >= self.tail:
                    self.pre[scene] = (candidate_mask(env), env.Y.copy(), env.uplink.copy())
                continue
            self.ue_paths[scene].update(self.raw(env.user_xy))
            if self.shadow and t >= self.tail:
                self.compare(scene, env, t + 1)

    def compare(self, scene, env, step):
        before, sinr, beacon = self.pre.pop(scene)
        after = candidate_mask(env)
        dl = local_link_scores(sinr, env.cfg.sinr_threshold_db)
        ul = local_link_scores(beacon, env.cfg.sensing_threshold_db)
        cap = env.cfg.capacity
        p0, _, _ = resolve_topk(before, after, dl, cap)
        np.testing.assert_array_equal(p0, env.C, err_msg='Shadow P0 must match the executed rule')
        s, _, _ = resolve_topk(before, after, ul, cap)
        f, _, _, info = refill_association(before, after, dl, cap)
        for rule, association in zip(RULES, (p0, s, f)):
            self.rows.append(dict(scene=scene, action_seed=self.action_seed, step=step, rule=rule,
                                  served_ues=int(association.sum()),
                                  throughput_mbps=float((association * env.rates).sum() / 1e6),
                                  refill_rounds=info['refill_rounds'] if rule == RULES[2] else 0,
                                  refill_proposals=info['refill_proposals'] if rule == RULES[2] else 0))

    def hashes(self):
        return {str(s): dict(initial=self.initial[s], ue_path=h.hexdigest()) for s, h in self.ue_paths.items()}


def lock_inputs(design, output):
    runs = {PAPER_REFERENCE: resolve_output(design['reference_output']),
            **{g: resolve_output(e['output']) for g, e in design['runs'].items()}}
    if (design['test_scenes'], design['test_action_seeds']) != (PAPER_TEST_SCENES, PAPER_TEST_ACTION_SEEDS):
        raise ValueError('Held-out scene design changed')
    lock = dict(scenes=PAPER_TEST_SCENES, action_seeds=PAPER_TEST_ACTION_SEEDS, runs={})
    for group, run in runs.items():
        if not finished(run):
            raise ValueError(f'{group} is not complete: {run}')
        lock['runs'][group] = {}
        for kind in ('best', 'last'):
            path = run / (kind + '.pt')
            digest = file_hash(path)
            data = load(path, kinds={'dppo_model'})
            cfg = from_dict(data['config'])
            workers = np.random.SeedSequence([cfg.run.seed, 101]).spawn(cfg.run.num_envs)
            worker_seeds = {int(s.generate_state(1)[0]) for s in workers}
            seen = set(cfg.run.validation_seeds) | worker_seeds | set(cfg.diffusion.fit_seeds)
            seen.update(cfg.diffusion.selection_seeds)
            if set(lock['scenes']) & seen:
                raise ValueError('Held-out scenes overlap the training, demonstration or validation seeds')
            if cfg.env.horizon != 400 or cfg.env.num_users != 150 or cfg.run.num_envs != 16:
                raise ValueError('Frozen test requires 400 steps, 150 users and batch 16')
            if not 0 <= data['env_steps'] <= 10_000_000 or (kind == 'last' and data['env_steps'] != 10_000_000):
                raise ValueError(f'Unexpected checkpoint budget for {path}')
            if group == PAPER_REFERENCE and kind == 'best' and (
                    digest != design['reference_best_sha256'] or data['env_steps'] != design['reference_best_steps']):
                raise ValueError('N3-Dropped research checkpoint changed')
            lock['runs'][group][kind] = dict(path=str(path), sha256=digest, env_steps=data['env_steps'])
    target = output / 'blind_lock.json'
    if target.exists() and json.loads(target.read_text()) != lock:
        raise ValueError('Models or split changed after the test was locked')
    atomic_json(target, lock)
    return lock


def collect(output, lock, device, *, write_pairing=True):
    shared = None
    for group, kinds in lock['runs'].items():
        for kind, item in kinds.items():
            data = load(item['path'], kinds={'dppo_model'})
            cfg = from_dict(data['config'])
            cfg.run.device = device
            cfg.diffusion.actor_update_devices = []
            configure(cfg)
            seed_all(cfg.run.seed)
            learner = DiffusionLearner(cfg, device)
            learner.load_state_dict(data['learner'])
            learner.actor.eval()
            for action_seed in lock['action_seeds']:
                dst = output / group / 'test' / kind / str(action_seed)
                provenance = dict(checkpoint=item['path'], sha256=item['sha256'], kind=kind,
                                  env_steps=item['env_steps'], run_id=group, split='test', scene_seeds=lock['scenes'],
                                  action_seed=action_seed, config=cfg.as_dict(),
                                  actor_parameters=sum(p.numel() for p in learner.actor.parameters()))
                if (dst / 'complete.json').exists():
                    if json.loads((dst / 'provenance.json').read_text()) != provenance:
                        raise ValueError(f'Frozen evaluation source or device changed: {dst}')
                    hashes = json.loads((dst / 'external_paths.json').read_text())
                else:
                    audit = Audit(cfg.env.horizon, action_seed, group == PAPER_REFERENCE and kind == 'best')
                    evaluate(cfg, learner.actor, lock['scenes'], dst, action_seed=action_seed,
                             transition_observer=audit)
                    if file_hash(item['path']) != item['sha256']:
                        raise ValueError(f'Checkpoint changed during test: {item["path"]}')
                    hashes = audit.hashes()
                    atomic_json(dst / 'external_paths.json', hashes)
                    if audit.rows:
                        write_csv(dst / 'association_shadow.csv', audit.rows)
                    atomic_json(dst / 'provenance.json', provenance)
                    atomic_json(dst / 'complete.json', {'status': 'complete'})
                if shared is None:
                    shared = hashes
                elif hashes != shared:
                    raise ValueError(f'Exogenous paths mismatch: {group} {kind} {action_seed}')
    if write_pairing:
        atomic_json(output / 'external_pairing.json', shared)


def confirm_pairing(output, lock):
    shared = None
    for group, kinds in lock['runs'].items():
        for kind, item in kinds.items():
            for seed in lock['action_seeds']:
                dst = output / group / 'test' / kind / str(seed)
                if not (dst / 'complete.json').is_file():
                    raise ValueError(f'Missing completed test: {dst}')
                provenance = json.loads((dst / 'provenance.json').read_text())
                for key in ('sha256', 'env_steps'):
                    if provenance[key] != item[key]:
                        raise ValueError(f'{key} differs from the frozen test: {dst}')
                if (provenance['scene_seeds'] != lock['scenes'] or
                        provenance['action_seed'] != seed or provenance['run_id'] != group or
                        provenance['kind'] != kind or provenance['split'] != 'test'):
                    raise ValueError(f'Test split or source mismatch: {dst}')
                paths = json.loads((dst / 'external_paths.json').read_text())
                if set(paths) != {str(s) for s in lock['scenes']}:
                    raise ValueError(f'Missing exogenous paths: {dst}')
                if shared is None:
                    shared = paths
                elif paths != shared:
                    raise ValueError(f'Exogenous paths mismatch: {dst}')
    atomic_json(output / 'external_pairing.json', shared)


def ratio(cov, mbps, users=150):
    return np.divide(mbps, users * cov, out=np.full_like(mbps, np.nan), where=cov > 0)


def ratio_tables(output, lock, comparisons):
    with (output / 'metrics/per_scene_action.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    paired, summaries, array = [], [], {}
    scenes, actions = lock['scenes'], lock['action_seeds']
    draws = np.random.default_rng(950001).integers(len(scenes), size=(2000, len(scenes)))
    for group in lock['runs']:
        for kind in ('best', 'last'):
            subset = [r for r in rows if r['run_id'] == group and r['checkpoint'] == kind and r['split'] == 'test']
            keyed = {(int(r['scene_seed']), int(r['action_seed'])): r for r in subset}
            if set(keyed) != {(s, a) for s in scenes for a in actions} or len(keyed) != len(subset):
                raise ValueError('Test coverage is incomplete or duplicated')
            stats = np.array([[[float(keyed[s, a][key]) for key in
                                ('last100_coverage', 'last100_throughput_mbps')]
                               for a in actions] for s in scenes]).mean(1)
            point = ratio(*stats.mean(0))
            resample = ratio(*stats[draws].mean(1).T)
            array[group, kind] = point, resample
            summaries.append(dict(group=group, checkpoint=kind, served_ue_rate_mbps=float(point),
                                  low=float(np.quantile(resample, .025)), high=float(np.quantile(resample, .975))))
    for left, right in comparisons:
        for kind in ('best', 'last'):
            point_a, sample_a = array[left, kind]
            point_b, sample_b = array[right, kind]
            lo, hi = np.quantile(sample_a - sample_b, [.025, .975])
            paired.append(dict(contrast=f'{left} - {right}', checkpoint=kind,
                               served_ue_rate_diff_mbps=point_a - point_b, low=lo, high=hi))
    write_csv(output / 'metrics/served_ue_rate.csv', summaries)
    write_csv(output / 'metrics/served_ue_rate_paired.csv', paired)
    return {(r['group'], r['checkpoint']): r['served_ue_rate_mbps'] for r in summaries}


def shadow_report(output, lock):
    data = {rule: {} for rule in RULES}
    for action in lock['action_seeds']:
        src = output / PAPER_REFERENCE / 'test' / 'best' / str(action) / 'association_shadow.csv'
        with src.open(newline='') as f:
            for row in csv.DictReader(f):
                key = (int(row['scene']), int(row['action_seed']), int(row['step']))
                dic = data[row['rule']]
                if key in dic:
                    raise ValueError('Duplicate fixed-layout physical state')
                dic[key] = [float(row[k]) for k in ('served_ues', 'throughput_mbps',
                                                   'refill_rounds', 'refill_proposals')]
    scenes, actions = lock['scenes'], lock['action_seeds']
    steps = range(301, 401)
    keys = {(s, a, t) for s in scenes for a in actions for t in steps}
    draws = np.random.default_rng(950001).integers(len(scenes), size=(2000, len(scenes)))
    points, samples = {}, {}
    for rule, dic in data.items():
        if dic.keys() != keys:
            raise ValueError('Missing paired fixed-layout data')
        x = np.array([[dic[s, a, t] for a in actions for t in steps] for s in scenes]).mean(axis=1)
        points[rule] = x.mean(0)
        samples[rule] = x[draws].mean(1)
    base = points[RULES[0]]
    rows = []
    for rule, p in points.items():
        delta = samples[rule] - samples[RULES[0]]
        rates = ratio(samples[rule][:, 0] / 150, samples[rule][:, 1])
        base_rates = ratio(samples[RULES[0]][:, 0] / 150, samples[RULES[0]][:, 1])
        lo, hi = np.quantile(np.column_stack((delta[:, 0] / 1.5, delta[:, 1], rates - base_rates)),
                             [.025, .975], axis=0)
        rows.append(dict(rule=rule, coverage_pct=p[0] / 1.5, throughput_mbps=p[1],
                         served_ue_rate_mbps=p[1] / p[0], mean_refill_rounds=p[2], mean_refill_proposals=p[3],
                         coverage_diff_pp=(p[0] - base[0]) / 1.5, throughput_diff_mbps=p[1] - base[1],
                         served_ue_rate_diff_mbps=p[1] / p[0] - base[1] / base[0],
                         coverage_diff_low=lo[0], coverage_diff_high=hi[0],
                         throughput_diff_low=lo[1], throughput_diff_high=hi[1],
                         served_rate_diff_low=lo[2], served_rate_diff_high=hi[2]))
    write_csv(output / 'metrics/association_fixed_layout.csv', rows)
    return rows


def output_report(output, lock):
    if not (output / 'external_pairing.json').is_file():
        raise ValueError('Held-out audit must complete before rebuilding')
    groups = list(lock['runs'])
    comparisons = [(g, PAPER_REFERENCE) for g in groups if g != PAPER_REFERENCE]
    comparisons.append(('N3-Dropped-U3', 'N3-Dropped-U4'))
    path = output / 'metrics/unified_best_last.csv'
    rebuild(output, comparisons_extra=comparisons, groupings={
        'paper_ablation': [PAPER_REFERENCE, *sum(PAPER_BATCHES, ())]},
        plot_split='test', plot_checkpoints=('best', 'last'), plot_action_seed=lock['action_seeds'][0])
    rates = ratio_tables(output, lock, comparisons)
    shadow = shadow_report(output, lock)
    with path.open(newline='') as f:
        records = {(r['run_id'], r['checkpoint']): r for r in csv.DictReader(f)}
    text = ['# N3-Dropped 论文消融：未见场景', '',
            '100 个未见场景，三套动作种子。所有组的初始位置及外生 UE 轨迹哈希一致。'
            '覆盖、吞吐与波动使用第301–400步；场景区间不代表训练种子不确定性。', '']
    text += group_introduction(groups)
    for kind in ('best', 'last'):
        text += [f'## {kind}', '',
                 '| 组 | 步数 | 后100覆盖 | 后100吞吐 Mbps | 已服务 UE 平均速率 Mbps | 终态覆盖 | 终态吞吐 Mbps | 后100覆盖SD pp | 全回合飞行 km |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for group in groups:
            r = records[group, kind]
            cov, rate, final_cov, final_rate, sd, km = (float(r[k]) for k in
                ('last100_coverage', 'last100_throughput_mbps', 'final_coverage',
                 'final_throughput_mbps', 'last100_coverage_std_pp', 'full_flight_total_km'))
            text.append(f'| {group} | {r["online_steps"]} | {cov:.2%} | {rate:.2f} | '
                        f'{rates[group, kind]:.2f} | {final_cov:.2%} | {final_rate:.2f} | {sd:.2f} | {km:.2f} |')
        text.append('')
    text += ['## 主方法 Best 的固定布局关联', '',
             '| 协议 | 后100覆盖 | 总吞吐 Mbps | 已服务 UE 平均速率 Mbps | 平均额外轮次 | 平均额外提议 |',
             '|---|---:|---:|---:|---:|---:|']
    for r in shadow:
        text.append(f'| {r["rule"]} | {r["coverage_pct"]:.2f}% | {r["throughput_mbps"]:.2f} | '
                    f'{r["served_ue_rate_mbps"]:.2f} | {r["mean_refill_rounds"]:.3f} | {r["mean_refill_proposals"]:.3f} |')
    (output / 'report.md').write_text('\n'.join(text) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', default='analysis/n3_dropped_paper_ablation_test')
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args()
    output = resolve_output(args.output)
    if args.rebuild:
        lock = json.loads((output / 'blind_lock.json').read_text())
    else:
        lock = lock_inputs(manifest(SUITE), output)
        collect(output, lock, args.device)
    output_report(output, lock)
    print(f'Report: {output}/report.md', flush=True)


if __name__ == '__main__':
    main()
