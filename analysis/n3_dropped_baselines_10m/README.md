# Additional N3-Dropped baselines

[Five-method comparison](comparison.md) · [Summary CSV](metrics/summary.csv) · [Paired 95% intervals](metrics/five_method_paired_windows.csv) · [Time-evolution figure (PDF)](figures/five_method_performance.pdf)

| Baseline | Change relative to the paper comparison |
|---|---|
| Gaussian IPPO | Same Gaussian motion policy and SINR-TopK as Gaussian MAPPO; shared local critic and per-UAV advantages with the original team reward. |
| Heuristic Deployment | Validation-tuned, deterministic local potential-field controller; uses the same motion scaling and SINR-TopK. No reinforcement-learning training. |
| Centralized Greedy | Same diffusion motion-policy design as Proposed, retrained with post-movement global greedy association. It has access to additional association information. |

The learned baselines ran from scratch to 10 million joint transitions. Best is chosen on validation; Last is the final 10M checkpoint. The test uses scenes 920000–920099, 400 steps per scene and action seeds 992001–992003. The deterministic heuristic repeats the same execution for all three action seeds. [Fixed-deployment audit](fixed_deployment_association/summary.csv) is a separate, two-scene analysis and does not change the replayed policy trajectory.

## Raw test data and figure reconstruction

The [additional-baselines release](https://github.com/mixkle/uav_sac/releases/tag/n3-dropped-baselines-10m) holds one archive per new baseline, including 15 completed test shards, step metrics, representative topology traces, source metadata, and critic predictions for the learned baselines. The archive [manifest](asset_manifest.json) records filenames, sizes and checksums. The Proposed and Gaussian MAPPO results remain in the [original paper release](https://github.com/mixkle/uav_sac/releases/tag/n3-dropped-paper-final).

Download the new `*-blind-test.tar.gz` files and `SHA256SUMS`. With the archives in the repository root, verify and extract:

```bash
sha256sum -c SHA256SUMS
for archive in *-blind-test.tar.gz; do tar -xzf "$archive"; done
```

Extract the original release's `final-evaluation.tar.gz` in the same repository. With NumPy and Matplotlib installed, regenerate the figures and scene-bootstrap comparison tables:

```bash
python analysis/n3_dropped_baselines_10m/plot_comparison.py \
  --source analysis/n3_dropped_paper_ablation_test \
  --results analysis/n3_dropped_baselines_10m
```

The original experiment trees, checkpoints, and eight ablation definitions are unchanged.
