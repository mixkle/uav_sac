# 最终实验：N3-Dropped 与八组消融

完整的场景、无线、观测、关联和训练定义见 [N3-Dropped 建模文档](ENVIRONMENT_MODELING_N3_DROPPED.md)。

论文主方法的运行标识为 `M2-N3-DroppedNeighborAdj`。扩散 DPPO actor 只控制运动，使用最多三个邻居，不输入自身或邻居的直连邻接向量；逐 UE 编码并均值聚合全部感知集合。指数跳数缩放按执行前跳数算，关联使用动作前实测下行 SINR、移动后物理门控的一轮 Top-K。主方法 Best 来自 5,200,448 步；各组 Last 均为累计 10M。训练统一采用种子 0、中心 UE 初始化、移动 UE、18 UAV／150 UE、容量 10，奖励为 `coverage + 0.1 * normalized_throughput`。

八组只在 [报告的实验组简介](../analysis/n3_dropped_paper_ablation_test/report.md#实验组简介) 所示机制上变化。两批分别为 **Gaussian、NoHop、U2、U4** 和 **NoUE、U3、BeaconTopK、RefillTopK**。两批组均从零训练，无示范、预训练或权重转移；首先训练到 1M，再从完整训练状态续训到累计 10M。两阶段的配置和哈希见 [manifest](../configs/n3_dropped_paper_ablation_10m/manifest.json)。

## 训练／续训

CPU 安装方式见 [README](../README.md#quick-start)。3090 服务器使用 Python 3.11 和 CUDA 11.8 的依赖：

```bash
python3.11 -m venv .venv-dppo
source .venv-dppo/bin/activate
pip install -r requirements/dppo-server-cu118.lock.txt
pip install --no-deps --no-build-isolation -e .
```

下面的单组命令自动执行两阶段。运行目录以 `UAV_DATA_ROOT` 为根；需要从零复训时用独立目录，避免与从 Release 解包的冻结模型混放。

```bash
export UAV_DATA_ROOT="$PWD/reproduction"
CUDA_VISIBLE_DEVICES=0 python -u scripts/n3_paper_runtime.py train \
  --group M2-N3-DroppedNeighborAdj --device cuda:0
```

把 `--group` 改为 `N3-Dropped-Gaussian` 等清单中名称即可训练对照。中断后用同一条命令加 `--auto-resume`；只能从完整检查点恢复，不能把发布的 `best.pt` 或 `last.pt` 当成训练恢复文件。服务器若沿用原 `/home/dym` 和 `/mnt/disk2/dym/uav_sac` 目录约定，可用 `bash scripts/launch_n3_dropped_paper_server.sh --check-only` 预检，再移除 `--check-only` 用 tmux 顺序运行两批。队列要求四张不同卡并核对冻结主方法的 Best；可通过 `UAV_N3_GPUS` 和 `UAV_N3_CPUSETS` 指定设备。

## 使用已发布结果

- `metrics/unified_best_last.csv`：九组各两个检查点，含后期覆盖、吞吐、覆盖波动、回报、航程和其他诊断。
- `metrics/per_scene_action.csv`：九组 × Best/Last × 100 场景 × 三套动作种子，共 5,400 条记录。
- `metrics/paired_differences.csv`：场景内先平均动作重复、再进行配对 bootstrap。固定布局关联审计和每个已服务 UE 时隙的平均速率分别有专用 CSV。
- 各组 `training_data/` 保留最后一次完整训练的验证日志和运行清单；完整训练日志见 Release `final-training-logs.tar.gz`。`blind_lock.json` 和 `external_pairing.json` 记录检查点哈希、盲测种子及各组配对的外生轨迹。原始路径是来源记录，并非运行的前置条件。
- Release `final-checkpoints.tar.gz` 收录九组的 18 个 `best.pt`／`last.pt`、冻结配置和完成清单。`final-evaluation.tar.gz` 收录 54 个盲测分片及固定布局关联审计。`final-topology-data.tar.gz` 收录用于重建两张固定场景拓扑的字段和全部时间点。

在仓库根目录解包 `final-checkpoints.tar.gz` 后，可重新执行冻结评估。为避免覆盖附带的原始报告和盲测锁，请使用另一个输出目录：

```bash
unset UAV_DATA_ROOT
python scripts/report_n3_dropped_paper.py --device cuda:0 \
  --output analysis/final_eval_replay
```

该入口使用场景 920000–920099 和动作种子 992001–992003，评估原冻结模型。不同设备不保证逐位复现。若只需验证表格和图表，使用 README 中的 `--rebuild`；它不加载模型，也不重新执行轨迹。
