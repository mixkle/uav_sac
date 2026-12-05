# N3-Dropped 新 baseline：统一盲测

100 个未见场景，每场景三次动作采样；先在场景内平均，再配对重采样场景。
95% 区间描述场景不确定性，非跨训练种子区间。Heuristic 为固定规则，无 Best/Last。
重训 Greedy 与固定布局反事实为两个独立实验。

|组|检查点|步数|后100覆盖|后100吞吐 Mbps|终态覆盖|后100覆盖 SD (pp)|
|---|---|---:|---:|---:|---:|---:|
|M2-N3-DroppedNeighborAdj|best|5200448|91.04%|1031.05|91.21%|1.47|
|M2-N3-DroppedNeighborAdj|last|10000000|85.81%|1040.19|85.87%|2.17|
|N3-Dropped-CentralizedGreedy|best|5450304|91.33%|1040.80|91.63%|1.65|
|N3-Dropped-CentralizedGreedy|last|10000000|84.02%|982.55|83.76%|2.52|
|N3-Dropped-Gaussian|best|651264|83.02%|914.09|83.47%|1.87|
|N3-Dropped-Gaussian|last|10000000|78.14%|815.53|78.91%|2.15|
|N3-Dropped-Heuristic|fixed|0|61.69%|608.80|61.99%|0.82|
|N3-Dropped-IPPO|best|1401408|91.18%|1003.29|91.45%|1.39|
|N3-Dropped-IPPO|last|10000000|86.49%|882.32|86.00%|2.08|
