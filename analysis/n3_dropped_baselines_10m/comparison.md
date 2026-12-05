# N3-Dropped：五种方法的统一盲测对比

使用同一批 100 个未见场景（920000–920099），每个回合 400 步，动作采样种子为 992001–992003。每个场景先平均动作重复，再跨场景平均。对每个新评估分片核对 UAV/UE 初始布局与完整 UE 运动轨迹哈希，全部与原论文测试匹配。Proposed 和 Gaussian MAPPO 复用原冻结测试数据。确定性 Heuristic 的三次评估结果相同。

四组学习方法各训练到累计 10M；Best 用原 32 个验证场景按后 100 步覆盖、再按吞吐选择。因此 Best 的保存步数可能早于 10M。测试结果不参与模型选择。

| 方法 | 模型 | 检查点步数 | 后100步覆盖 | 后100步吞吐 (Mbps) | 终态覆盖 | 终态吞吐 (Mbps) | 后100步覆盖 SD (百分点) | 回合回报 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Proposed | best | 5,200,448 | 91.04% | 1,031.05 | 91.21% | 1,034.91 | 1.47 | 388.74 |
| Gaussian MAPPO | best | 651,264 | 83.02% | 914.09 | 83.47% | 922.11 | 1.87 | 346.77 |
| Gaussian IPPO | best | 1,401,408 | 91.18% | 1,003.29 | 91.45% | 1,010.93 | 1.39 | 381.28 |
| Heuristic Deployment | fixed | — | 61.69% | 608.80 | 61.99% | 610.41 | 0.82 | 262.66 |
| Centralized Greedy | best | 5,450,304 | 91.33% | 1,040.80 | 91.63% | 1,045.58 | 1.65 | 389.23 |
| Proposed | last | 10,000,000 | 85.81% | 1,040.19 | 85.87% | 1,045.56 | 2.17 | 371.77 |
| Gaussian MAPPO | last | 10,000,000 | 78.14% | 815.53 | 78.91% | 823.05 | 2.15 | 322.26 |
| Gaussian IPPO | last | 10,000,000 | 86.49% | 882.32 | 86.00% | 874.66 | 2.08 | 364.21 |
| Centralized Greedy | last | 10,000,000 | 84.02% | 982.55 | 83.76% | 980.09 | 2.52 | 370.55 |

覆盖 SD 是先在每个回合的后 100 步上算时间标准差，再按动作重复和场景平均。回报是 400 步奖励之和。

## 配对场景差值（Best / Fixed）

以下差值统一为前者减后者。方括号为 2,000 次场景级配对 bootstrap 的 95% 区间（种子 950001），不代表跨训练种子区间。

| 比较 | 前100步覆盖（百分点） | 后100步覆盖（百分点） | 后100步吞吐（Mbps） |
|---|---:|---:|---:|
| Proposed − Gaussian MAPPO | +8.75 [+7.94, +9.58] | +8.02 [+7.10, +9.04] | +116.96 [+104.53, +130.73] |
| Gaussian IPPO − Gaussian MAPPO | +5.76 [+5.11, +6.48] | +8.16 [+7.22, +9.19] | +89.20 [+76.61, +102.73] |
| Proposed − Gaussian IPPO | +2.99 [+2.41, +3.57] | -0.14 [-0.62, +0.33] | +27.76 [+17.81, +37.98] |
| Centralized Greedy − Proposed | +0.05 [-0.63, +0.79] | +0.29 [-0.28, +0.86] | +9.75 [-1.07, +20.55] |
| Proposed − Heuristic Deployment | +17.91 [+16.95, +18.86] | +29.35 [+27.90, +30.94] | +422.25 [+401.12, +443.29] |

## 后期稳定性与 10M Last

| 方法 | Best / Fixed 后100步联网 UAV | Best / Fixed 后100步覆盖5%分位 | Best / Fixed 后100步每回合 ≥10百分点骤降次数 | Last − Best 后100步覆盖（百分点） | Last − Best 后100步吞吐（Mbps） |
|---|---:|---:|---:|---:|---:|
| Proposed | 99.81% | 88.53% | 0.053 | -5.23 | +9.14 |
| Gaussian MAPPO | 99.50% | 79.80% | 0.190 | -4.88 | -98.55 |
| Gaussian IPPO | 99.81% | 88.73% | 0.077 | -4.69 | -120.97 |
| Heuristic Deployment | 99.98% | 60.19% | 0.080 | — | — |
| Centralized Greedy | 99.50% | 88.40% | 0.333 | -7.31 | -58.24 |

## 结果解读

- **Gaussian IPPO 是更强的分散式基准。** 相对 Gaussian MAPPO，它的后100步覆盖增加 8.16 个百分点，吞吐增加 89.20 Mbps。与 Proposed 相比，IPPO 的后期覆盖和低分位覆盖接近；Proposed 前100步覆盖增加 2.99 个百分点，后期吞吐增加 27.76 Mbps。两者使用相同的 SINR-TopK 服务规则，因此这 27.76 Mbps 不是由换关联规则造成的。四组各只有一个训练种子，不能据此证明局部 critic 普遍比集中 critic 好，也不能把 Proposed 与 IPPO 的全部差异单独归因于扩散策略。
- **Centralized Greedy 的 Best 点估计略高，区间未显示明确的后期收益。** 对比 Proposed，后100步覆盖 +0.29 个百分点、吞吐 +9.75 Mbps，两项配对场景区间都跨过零。其关联需要移动后的全局候选信息；已训练策略之间的对照包含运动适应。另一个[固定布局审计](fixed_deployment_association/summary.csv)在两个场景的六条 Proposed 轨迹上只替换关联，结果是覆盖 +0.60 个百分点、吞吐 −11.36 Mbps，不能外推到全 100 场景。
- **Heuristic 的高联网率没有转化为足够的服务覆盖。** 后100步平均 99.98% 的 UAV 联网，但只有 61.69% 的 UE 被服务。其覆盖标准差更小也不能解读为部署更好，因为它稳定在较低覆盖水平。
- **Best 与 10M Last 的比较得出不同的排名。** 四个学习组的 Last 覆盖均低于各自 Best。10M Last 中 IPPO 的后100步覆盖最高（86.49%），Proposed 的后100步吞吐最高（1,040.19 Mbps），且回报点估计最高（371.77）。论文应同时报告验证选出的 Best 和预算匹配的 Last；不能以单个保存点的排序判断收敛。

## 数据及重建

- [覆盖、吞吐时间曲线 PDF](figures/five_method_performance.pdf) · [PNG](figures/five_method_performance.png)
- [后100步柱形图 PDF](figures/five_method_last100.pdf) · [PNG](figures/five_method_last100.png)
- [完整汇总 CSV](metrics/summary.csv) · [逐场景／动作重复 CSV](metrics/per_scene_action.csv) · [配对覆盖／吞吐 CSV](metrics/five_method_paired_windows.csv) · [完整配对指标](metrics/paired_differences.csv)
- 新测试分片保存在各组 `test/{best,last,fixed}/<action seed>/`，含逐步指标、场景报告、两个固定场景的拓扑、checkpoint 与配置来源。两份正式训练的 manifest 和验证历史在 `training_data/`。
- 作图脚本 [plot_comparison.py](plot_comparison.py)。时间曲线为按时刻跨场景的均值及逐点 95% 区间，阴影标记第 301–400 步。

**Figure caption.** Coverage ratio and aggregate throughput across 100 held-out scenarios. Stochastic policies use validation-selected checkpoints and three action-sampling repetitions per scenario. Bands indicate pointwise 95% scene-bootstrap intervals, and the shaded window marks steps 301–400.
