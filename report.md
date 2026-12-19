# RAG 文件检索实验报告（2026104529）

## 1. 索引实现与空间口径

实验基于 FIRE 2019 AILA 数据集（186 份文件、8,045 个片段、384 维单位向量，10 条开发查询、40 条测试查询），在 4 vCPU 课程 Docker 容器中完成。

- **NSW**（[indexes/graph.py](indexes/graph.py)）：按行号依次插入，从节点 0 出发用两个堆维护前沿和当前最优集合，`efConstruction=100`，新节点与最多 `M` 个旧节点双向连边；建库后以 CSR 格式（`int64` 偏移 + `int32` 边表）存储。查询从节点 0 出发，宽度由 `efSearch` 控制。
- **IVF-Flat**（[indexes/cluster.py](indexes/cluster.py)）：随机种子 42 初始化中心，按内积分簇并以归一化簇内和迭代更新（最多 20 轮，空簇保留旧中心），存储 `float32` 中心、`int32` 行号和 `int64` 偏移。查询扫描最近 `nprobe` 个簇并按内积排序。
- **自检与额外空间**：[tools/check_indexes.py](tools/check_indexes.py) 覆盖空库、单点、重复向量、无向边对称性、倒排表覆盖及全宽/全簇对照。额外空间按建库后常驻 NumPy 数组 `nbytes` 统计（NSW 计 `offsets + edges`，IVF-Flat 计 `centers + rows + offsets`，精确检索为 0），不含共享向量矩阵（12.36 MB）与临时内存。

## 2. 检索结果

### 2.1 开发集（10 条查询）

| 索引 | 构建参数 | 查询参数 | 建库 ms | 额外空间 (B) | Recall@10 | Hit@5 | P50 ms | P95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 精确 | — | — | 0.002 | 0 | 1.000 | 0.400 | 0.869 | 1.232 |
| NSW | M=8 | efSearch=64 | 7385.256 | 578,960 | 0.960 | 0.300 | 1.596 | 2.595 |
| NSW | M=8 | efSearch=128 | 7385.256 | 578,960 | 1.000 | 0.400 | 2.793 | 5.023 |
| NSW | M=8 | efSearch=256 | 7385.256 | 578,960 | 1.000 | 0.400 | 5.427 | 7.896 |
| NSW | M=16 | efSearch=64 | 9911.826 | 1,093,040 | 1.000 | 0.400 | 2.802 | 4.066 |
| NSW | M=16 | efSearch=128 | 9911.826 | 1,093,040 | 1.000 | 0.400 | 5.527 | 8.606 |
| NSW | M=16 | efSearch=256 | 9911.826 | 1,093,040 | 1.000 | 0.400 | 10.514 | 15.398 |
| IVF-Flat | nlist=32 | nprobe=1 | 820.446 | 81,596 | 0.650 | 0.500 | 0.117 | 0.196 |
| IVF-Flat | nlist=32 | nprobe=4 | 820.446 | 81,596 | 0.930 | 0.500 | 0.284 | 0.398 |
| IVF-Flat | nlist=32 | nprobe=8 | 820.446 | 81,596 | 0.990 | 0.400 | 0.506 | 0.783 |
| IVF-Flat | nlist=64 | nprobe=1 | 820.940 | 131,004 | 0.430 | 0.300 | 0.083 | 0.119 |
| IVF-Flat | nlist=64 | nprobe=4 | 820.940 | 131,004 | 0.830 | 0.400 | 0.161 | 0.290 |
| IVF-Flat | nlist=64 | nprobe=8 | 820.940 | 131,004 | 0.970 | 0.400 | 0.346 | 0.495 |

原始记录：[精确](results/course-dev-exact.jsonl) · [NSW](results/course-dev-graph.jsonl) · [IVF-Flat](results/course-dev-cluster.jsonl)。

![开发集查询 P50 延迟与片段 Recall@10](figures/dev-course.png)

### 2.2 测试集（40 条查询）

按开发集表现，NSW 选 `M=8, efSearch=128`（与 `M=16, efSearch=64` 延迟相近、均达满召回，但建库更快且空间少约一半），IVF-Flat 选 `nlist=32, nprobe=8`（开发集 Recall@10=0.990，便于在相近召回下对照）：

| 索引 | 构建参数 | 查询参数 | 建库 ms | 额外空间 (B) | Recall@10 | Hit@5 | P50 ms | P95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 精确 | — | — | 0.002 | 0 | 1.000 | 0.425 | 0.781 | 0.988 |
| NSW | M=8 | efSearch=128 | 7353.136 | 578,960 | 0.990 | 0.425 | 2.921 | 5.564 |
| IVF-Flat | nlist=32 | nprobe=8 | 846.962 | 81,596 | 0.975 | 0.400 | 0.564 | 0.888 |

原始记录：[精确](results/course-test-exact.jsonl) · [NSW](results/course-test-graph.jsonl) · [IVF-Flat](results/course-test-cluster.jsonl)。

## 3. 实验分析

### 3.1 构建参数的影响

固定 `efSearch=64`，NSW 的 `M` 从 8 增至 16：建库从 7.385 s 增至 9.912 s，额外空间从 578,960 B 增至 1,093,040 B（节点平均度数翻倍），查询 P50 从 1.596 ms 升至 2.802 ms；Recall@10 从 0.960 升至 1.000，Hit@5 从 0.300 升至 0.400。

固定 `nprobe=4`，IVF-Flat 的 `nlist` 从 32 增至 64：额外空间从 81,596 B 增至 131,004 B（新增 32 个 384 维中心占 49,152 B），两次建库均约 821 ms。固定探查 4 个簇时，扫描向量比例由约 1/8 降为 1/16，P50 从 0.284 ms 降至 0.161 ms，Recall@10 从 0.930 降至 0.830，Hit@5 从 0.500 降至 0.400。

### 3.2 查询参数的影响与两类索引对比

固定 NSW `M=8`，`efSearch` 从 64 增至 128 时，P50 增加 1.198 ms，Recall@10 从 0.960 升至 1.000，Hit@5 从 0.300 升至 0.400；继续增至 256，P50 再增 2.634 ms，两项质量指标不变。固定 IVF-Flat `nlist=32`，`nprobe` 从 1 增至 4 再增至 8，P50 依次增加 0.167 ms 和 0.222 ms，Recall@10 从 0.650 升至 0.930 和 0.990。

找回更多精确近邻后，Hit@5 未必同步上升：IVF-Flat `nlist=32` 的 `nprobe` 从 4 增至 8 时，Recall@10 升至 0.990，开发集 Hit@5 反而从 0.500 降至 0.400（与精确检索相同）。原因是 Recall@10 对比精确向量排名，Hit@5 对比人工相关性标注，候选片段变化会改变去重后前 5 份文件的排序；开发集仅 10 题，单题变化即影响 10 个百分点。在 40 题测试集上，精确检索与 NSW 均命中 17/40（0.425），IVF-Flat 命中 16/40（0.400）。

在相近召回水平上（测试集 0.990 对 0.975），IVF-Flat 建库更快（0.847 s 对 7.353 s）、空间更小（81.6 KB 对 579.0 KB）、查询更低（0.564 ms 对 2.921 ms）。8,045×384 向量矩阵仅约 12.4 MB，精确检索只需一次连续内存 BLAS 矩阵乘（0.781 ms）；Python 手写 NSW 在循环中频繁做 `heapq`、集合查重和零散切片，解释器与随机访存开销大于全库矩阵乘。IVF-Flat 查询仅做两次矩阵乘（簇中心 + 约 1/4 候选向量），几乎没有循环开销，P50 比精确检索低 27.8%。

### 3.3 离线与在线时间分布

离线阶段，4 线程、批量 32 对 8,045 个片段做 MiniLM 嵌入耗时 200.066 s（[嵌入记录](results/course-embed.jsonl)）；测试轮建库耗时 NSW 为 7.353 s、IVF-Flat 为 0.847 s。文档嵌入分别占两类索引离线总耗时的 96.5% 和 99.6%。

在线阶段在 3 条固定测试查询上计时（括号内为占完整请求比例，余量为文件去重与 LangGraph 开销）：

| 索引与查询参数 | 查询 ID | 查询嵌入 ms (%) | 检索 ms (%) | 生成 ms (%) | 完整请求 ms | 输出 tokens | 前三证据片段 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| NSW · M=8, efSearch=64 | 00001 | 38.583 (5.7%) | 3.568 (0.5%) | 637.579 (93.4%) | 682.399 | 37 | 858, 7582, 1670 |
| NSW · M=8, efSearch=64 | 00026 | 25.836 (0.8%) | 1.815 (0.1%) | 3102.115 (99.0%) | 3132.213 | 29 | 4088, 6850, 5609 |
| NSW · M=8, efSearch=64 | 00049 | 29.776 (1.1%) | 2.452 (0.1%) | 2760.254 (98.7%) | 2795.262 | 22 | 1741, 1178, 869 |
| NSW · M=8, efSearch=128 | 00001 | 35.420 (5.4%) | 15.728 (2.4%) | 602.072 (91.8%) | 656.018 | 37 | 858, 7582, 1670 |
| NSW · M=8, efSearch=128 | 00026 | 42.877 (7.8%) | 4.255 (0.8%) | 498.919 (90.9%) | 548.834 | 29 | 4088, 6850, 5609 |
| NSW · M=8, efSearch=128 | 00049 | 28.619 (7.6%) | 4.140 (1.1%) | 341.359 (90.7%) | 376.472 | 22 | 1741, 1178, 869 |
| IVF-Flat · nlist=32, nprobe=4 | 00001 | 38.343 (3.1%) | 0.518 (0.0%) | 1206.956 (96.7%) | 1248.437 | 64 | 858, 7582, 4093 |
| IVF-Flat · nlist=32, nprobe=4 | 00026 | 27.902 (5.8%) | 0.382 (0.1%) | 450.759 (93.6%) | 481.653 | 29 | 4088, 6850, 5609 |
| IVF-Flat · nlist=32, nprobe=4 | 00049 | 43.343 (2.4%) | 0.812 (0.0%) | 1722.513 (97.3%) | 1770.175 | 22 | 1178, 869, 4093 |
| IVF-Flat · nlist=32, nprobe=8 | 00001 | 31.258 (5.0%) | 1.051 (0.2%) | 594.301 (94.4%) | 629.588 | 37 | 858, 7582, 1670 |
| IVF-Flat · nlist=32, nprobe=8 | 00026 | 46.540 (7.3%) | 0.593 (0.1%) | 590.998 (92.2%) | 640.894 | 29 | 4088, 6850, 5609 |
| IVF-Flat · nlist=32, nprobe=8 | 00049 | 28.675 (1.6%) | 0.911 (0.1%) | 1765.401 (98.2%) | 1797.757 | 22 | 1741, 1178, 869 |

原始记录：[NSW 在线](results/course-online-graph.jsonl) · [IVF-Flat 在线](results/course-online-cluster.jsonl)。

12 次请求中，生成占完整请求的 90.7%–99.0%，查询嵌入占 0.8%–7.8%，检索仅占 0.0%–2.4%。看同一条查询 `00001`：NSW 将 `efSearch` 从 64 提到 128 后，检索由 3.568 ms 增至 15.728 ms，但前三段证据（`[858, 7582, 1670]`）和输出长度（37 tokens）相同，总耗时接近（682.4 ms 对 656.0 ms）；IVF-Flat 将 `nprobe` 从 4 提到 8 时，检索仅增 0.533 ms，但第 3 段证据由 `4093` 换为 `1670`，输出从 64 tokens 减至 37 tokens，生成耗时由 1207.0 ms 降至 594.3 ms，总耗时随之减半。`00026` 在 4 组配置下的证据和输出长度（29 tokens）完全相同，`00049` 仅在 IVF-Flat `nprobe=4` 时漏掉 `1741`（换入 `4093`）、其余 3 组证据一致且 4 组输出均为 22 tokens；即便输入证据和输出长度相同，这两条查询的生成耗时仍在 341–3102 ms 间波动，主要受单次采样时 CPU 调度和 `llama-server` 缓存状态影响。

## 4. 环境与复现命令

- **硬件与容器**：12th Gen Intel Core i5-12500H（x86_64），课程 Docker 容器，4 vCPU，容器可见内存 7.63 GiB，`network_mode: none`（[环境记录](results/course-environment.jsonl)）。
- **线程与依赖**：ANN BLAS 1 线程（`LAB_BLAS_THREADS=1`），嵌入与 `llama-server` 各 4 线程（`LAB_MODEL_THREADS=4`）；Python 3.11.13、NumPy 1.26.4、LangGraph 1.0.10、PyTorch 2.9.1+cpu、Transformers 5.3.0。
- **索引代码提交号**：`b7a647ad0ba7d500411bc0d8c4064add0fd2d2a1`。

```sh
docker compose up -d --build --wait
docker compose exec lab sh

python tools/check_indexes.py
bench embed > results/course-embed.jsonl

bench search exact > results/course-dev-exact.jsonl
bench search graph --build M=8 --build M=16 \
  --search efSearch=64 --search efSearch=128 --search efSearch=256 \
  > results/course-dev-graph.jsonl
bench search cluster --build nlist=32 --build nlist=64 \
  --search nprobe=1 --search nprobe=4 --search nprobe=8 \
  > results/course-dev-cluster.jsonl

bench search exact --split test > results/course-test-exact.jsonl
bench search graph --split test --build M=8 --search efSearch=128 > results/course-test-graph.jsonl
bench search cluster --split test --build nlist=32 --search nprobe=8 > results/course-test-cluster.jsonl

bench online graph --split test --build M=8 \
  --search efSearch=64 --search efSearch=128 \
  > results/course-online-graph.jsonl
bench online cluster --split test --build nlist=32 \
  --search nprobe=4 --search nprobe=8 \
  > results/course-online-cluster.jsonl

exit
docker compose down
```
