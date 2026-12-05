# Topology-aware diffusion policies for multi-UAV coverage

This repository contains the final **N3-Dropped** method and its eight paper ablations. The actor controls only UAV motion. It aggregates locally sensed UE features, observes up to three neighboring UAVs without adjacency-vector inputs, and scales the commanded speed by the current hop count. User association is a separate SINR-guided Top-K rule. The online reward is coverage plus 0.1 times normalized throughput.

[Paper draft (English and Chinese)](docs/paper_n3_dropped/manuscript_bilingual.md) · [Model specification](docs/ENVIRONMENT_MODELING_N3_DROPPED.md) · [Experimental protocol](docs/final_experiments.md) · [Results and ablation definitions](analysis/n3_dropped_paper_ablation_test/report.md)

| Component | Where to find it |
|---|---|
| Simulator, actor, critic and optimizer | `src/uav_research/` |
| Frozen configurations and parameter hashes | [`configs/n3_dropped_paper_ablation_10m/manifest.json`](configs/n3_dropped_paper_ablation_10m/manifest.json) |
| Best/Last results and confidence intervals | [`unified_best_last.csv`](analysis/n3_dropped_paper_ablation_test/metrics/unified_best_last.csv), [`paired_differences.csv`](analysis/n3_dropped_paper_ablation_test/metrics/paired_differences.csv) |
| Individual trials and fixed-layout association audit | [`metrics/`](analysis/n3_dropped_paper_ablation_test/metrics/) |
| Final model weights, step data and topology inputs | [Final experiment release](https://github.com/mixkle/uav_sac/releases/tag/n3-dropped-paper-final) |
| Additional baselines: Gaussian IPPO, Heuristic Deployment and Centralized Greedy | [Comparison and data](analysis/n3_dropped_baselines_10m/README.md) |

## Quick start

Use Python 3.11. The pinned CPU environment is sufficient for tests and figure reconstruction. Use the pinned CUDA environment from the experimental protocol for GPU training.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements/dppo-cpu.lock.txt
pip install --no-deps --no-build-isolation -e .
python -m pytest -q
```

Build the ranking figure directly from the published CSVs:

```bash
python scripts/plot_n3_dropped_test_ranking.py analysis/n3_dropped_paper_ablation_test
```

For complete reconstruction, download `final-evaluation.tar.gz`, `final-topology-data.tar.gz`, `final-training-logs.tar.gz` and `SHA256SUMS` from the release; unpack the archives from the repository root. The archives contain relative paths. Run `sha256sum --check --ignore-missing SHA256SUMS` then:

```bash
python scripts/report_n3_dropped_paper.py --rebuild
```

The frozen test uses 100 unseen scenario seeds and three action-sampling repeats per checkpoint. Best is selected on validation before held-out evaluation; the tables retain both Best and Last. Confidence intervals are paired across scenarios and do not describe variation across training seeds.
