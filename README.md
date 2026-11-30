# MVTec AD 表面缺陷检测：PatchCore-lite + ONNX 推理 + Streamlit 界面

![ci](https://github.com/keqingadd/mvtec-defect-detection/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.12-blue)
![image AUROC](https://img.shields.io/badge/image%20AUROC-0.9540%20(15%E7%B1%BB)-brightgreen)
![onnx speedup](https://img.shields.io/badge/ONNX%20speedup-3.07x-blueviolet)
![int8](https://img.shields.io/badge/INT8-2.72MB%20(3.9x)-orange)

工业表面缺陷检测：**只用良品训练**的无监督异常检测（PatchCore-lite），导出 ONNX 做推理加速对比，配一个能上传图片看热力图的 Streamlit 界面。全部在 CPU 上跑，没有 GPU 也能复现。

## 1. 结果（本机实测，MVTec AD 全部 15 类）

15 类全量：**image AUROC 0.9540 / pixel AUROC 0.9234 / best F1 0.9619**（每类只用良品训练，测试集全部缺陷类型）。单类拟合 9~59 秒、单图推理 53~77 ms，全程 CPU。

| 类别 | 训练图 | 测试图 | image AUROC | pixel AUROC | best F1 | 拟合耗时 | 单图推理 |
|---|---|---|---|---|---|---|---|
| bottle | 209 | 83 | **1.0000** | 0.9758 | 1.0000 | 27.5 s | 63.4 ms |
| hazelnut | 391 | 109 | **1.0000** | 0.9755 | 1.0000 | 58.6 s | 73.9 ms |
| leather | 245 | 124 | **1.0000** | 0.9949 | 1.0000 | 34.2 s | 72.6 ms |
| cable | 224 | 150 | 0.9948 | 0.9425 | 0.9727 | 34.1 s | 75.4 ms |
| metal_nut | 219 | 115 | 0.9946 | 0.8990 | 0.9891 | 24.3 s | 53.4 ms |
| tile | 230 | 117 | 0.9942 | 0.9418 | 0.9882 | 31.1 s | 69.8 ms |
| wood | 247 | 79 | 0.9904 | 0.9329 | 0.9748 | 38.4 s | 76.5 ms |
| carpet | 280 | 117 | 0.9819 | 0.9616 | 0.9775 | 41.6 s | 77.4 ms |
| transistor | 213 | 100 | 0.9754 | 0.8123 | 0.9620 | 32.5 s | 75.6 ms |
| zipper | 240 | 151 | 0.9601 | 0.9250 | 0.9630 | 27.4 s | 58.2 ms |
| pill | 267 | 167 | 0.9574 | 0.8743 | 0.9571 | 32.2 s | 62.4 ms |
| capsule | 219 | 132 | 0.9266 | 0.8891 | 0.9593 | 32.1 s | 72.7 ms |
| grid | 264 | 78 | 0.8889 | 0.9641 | 0.8889 | 30.8 s | 58.5 ms |
| toothbrush | 60 | 42 | 0.8722 | 0.9286 | 0.9375 | 8.9 s | 73.9 ms |
| screw | 320 | 160 | 0.7729 | 0.8340 | 0.8582 | 38.4 s | 60.0 ms |
| **均值** | | | **0.9540** | **0.9234** | **0.9619** | | |

> 15 类里 8 类 image AUROC ≥ 0.98，三个短板各有不同原因（都在 README 里如实写出来，不藏）：
> - **screw 0.7729**：细长小缺陷（划痕、螺纹缺损）在 32x32 的 patch 网格上只占 1-2 个格子，热力图分辨率吃不满；
> - **grid 0.8889**：图像级弱但像素级 0.9641 —— 缺陷能定位，整图的最大异常分却拉不开（网格良品本身的纹理起伏接近缺陷强度）；
> - **toothbrush 0.8722**：训练集只有 60 张良品，coreset 记忆库覆盖不足，同一类牙刷不同摆位会被当成异常；
> - 另外 **transistor pixel AUROC 0.8123** 是定位偏糊（图像级 0.9754 判得出来），缺陷小且同一 patch 内混着良品纹理。
>
> 这些正是最值得调的（提高 patch 网格 / 加 layer1 特征 / 多尺度 / 每类单独调 coreset 比例）。

### 1.1 记忆库多大才够？——coreset 比例扫描

PatchCore 的成本几乎全在记忆库大小。扫了 `coreset_ratio` 0.01→0.4（bottle / carpet / screw 三类代表刚体、纹理、小目标）：

| 类别 | 200 patch | 1000 patch（默认） | 2000 patch |
| --- | --- | --- | --- |
| bottle image / pixel AUROC | 1.0000 / 0.9680 | 1.0000 / 0.9758 | 1.0000 / 0.9768 |
| carpet image / pixel AUROC | 0.9835 / 0.9477 | 0.9819 / 0.9616 | 0.9831 / 0.9657 |
| screw image / pixel AUROC | 0.6520 / 0.6603 | 0.7729 / 0.8340 | **0.8330 / 0.8717** |
| 单图耗时（screw） | 2.62 ms | 3.87 ms | 5.43 ms |

- 强类 200 个 patch 就饱和（像素级只差 0.009），把比例从 0.05 降到 0.01 能省一半推理时间；
- 难类还在吃数据：screw 从 200 → 2000，image AUROC +0.181、pixel +0.211；
- `ratio ≥ 0.1` 后曲线完全水平，因为 `MemoryBank.build` 有 `max_cores=2000` 硬上限（代码里写明），不是模型饱和。

细节与完整 18 行数据：`docs/参数曲线-记忆库.md`；复现 `python scripts/sweep_coreset.py --cats bottle,screw,carpet`。

### 1.2 换成自己拍的照片还准吗？（自采 20 张，重标定阈值）

公开集的 AUC 不能证明"换一台手机、换一个物体、换一个光位还能用"。所以自己拍了 **12 张良品 + 8 张缺陷**（黄色不锈钢杯，缺陷=贴白色纸片+手写涂鸦，手机同一桌面同一光源），跑：

```bash
python scripts/self_collect.py --root data/self --name cup --splits 5
```

**实测结果（5 次随机划分合计，onnxruntime 后端）**

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 缺陷检出率 | **100%**（40/40） | 每次 8 张良品拟合、4 张标定阈值，5 次划分别 8/8、8/8、8/8、8/8、8/8 |
| 良品误报率 | 0%（0/20） | 样本 <20 张时阈值取标定集最大值，**这是构造性的 0，不算独立测量**，所以不写进简历 |
| 良品分数 | min 0.0834 / 中位 0.1744 / max 0.2519 | 12 张良品的分数分布 |
| 缺陷分数 | min 0.2865 / 中位 0.3280 / max 0.3851 | 8 张缺陷全在阈值之上 |
| 分离度 | **1.14x** | 缺陷最低分 / 良品最高分，能分开但余量不大 |

![自采数据：分数分布与热力图](docs/自采数据-对比.png)

图里三件事一眼能看出来：

1. **良品与缺陷的分数不重叠**（0.088~0.241 vs 0.313~0.381），但余量只有 1.14x——不是"完胜"。
2. **热力图确实落在贴纸上**，说明模型看的是缺陷区域而不是整幅图。
3. **也有一部分热力落在桌布花纹上**：背景参与了打分，因为 12 张良品的桌布位置/角度各不相同。这就是分离度不够宽的原因，也说明"固定工装 + 只裁物体区域"能继续提升——写进 README 而不是藏起来。

- 阈值随划分在 0.175~0.252 之间跳（每次只拿 4 张良品标定），所以自采结论只能说"这一批图分得开"，不能说"误报率 0%"。**样本 <20 张时分位数不稳定，脚本自动改用标定集最大值并标注**，不拿它冒充性能。
- 原始 20 张照片已入库（`data/self/cup/`，约 1.5 MB），报告在 [reports/self_cup.md](reports/self_cup.md)，拍摄要求见 [docs/自采数据指南.md](docs/自采数据指南.md)。
- 想提高分离度：良品拍到 20 张以上用分位数标定、把 patch 网格从 32 提到 40（细缺陷）或固定拍摄工装（减少姿态差）。

## 2. ONNX 推理对比（同一台 CPU）

ResNet18 骨干前向，输入 1x3x256x256：

| 线程 | batch | PyTorch p50 | ONNX Runtime p50 | 加速比 |
|---|---|---|---|---|
| 1 | 1 | 55.54 ms | 23.50 ms | 2.36x |
| 4 | 1 | 27.98 ms | 9.10 ms | **3.07x** |
| 8 | 1 | 20.23 ms | 6.42 ms | 3.15x |
| 8 | 8 | 136.71 ms | 48.47 ms | 2.82x（吞吐 58.5 → 165.0 img/s） |

端到端单图链路（读图+预处理+骨干+patch 嵌入+记忆库检索，4 线程）：**PyTorch 52.59 ms → ORT 37.76 ms（1.39x）**。

导出后数值一致性：layer2 最大绝对误差 3.1e-06、layer3 1.97e-06；切到 onnxruntime 后端重跑**全部 15 类**，**image AUROC 与 best F1 逐类逐位一致**（均值 0.9540 / 0.9619），pixel AUROC 只有 transistor 差 0.0017（0.8123 → 0.8106，热力图按 min-max 归一化，对 1e-6 级数值差异敏感），其余 14 类逐位相同。端到端单图 15 类均值 **68.3 ms → 56.8 ms**（单类 53~77 ms 降到 44~68 ms），拟合 15 类合计 492 s → 397 s。细节见 [docs/ONNX对比报告.md](docs/ONNX对比报告.md)。

## 3. 端侧部署：INT8 量化对照（x86 CPU 实测，ARM 未实测）

把骨干 `backbone.onnx` 量化成 INT8，在**同一颗 CPU、同一套记忆库**上跑完整 15 类评测，一条命令复现：

```bash
python scripts/quantize_and_bench.py --cats all      # FP32 / INT8 dynamic / INT8 static 三档，15 类全量
```

| 配置 | 体积 MB | image AUROC | pixel AUROC | best F1 | 骨干 p50 ms | 单帧 p50 ms | 单帧 p95 ms | 峰值内存 MB |
|---|---|---|---|---|---|---|---|---|
| FP32 onnxruntime | 10.61 | **0.9540** | **0.9233** | **0.9619** | 6.78 | 63.32 | 68.76 | 132.1 |
| INT8 dynamic（权重 INT8/激活 FP32） | 2.69（**3.94x**） | 0.9549 | 0.9150 | 0.9618 | 108.38 | 156.38 | 165.64 | 131.0 |
| INT8 static QDQ（每通道，MinMax 校准 48 张良品） | 2.72（**3.90x**） | 0.9527 | 0.9189 | 0.9593 | 6.59 | 62.88 | 71.42 | 135.1 |

- 硬件：Intel Core i5-14600KF（14 核 20 线程）/ 32 GB / Windows 11；onnxruntime 1.32.0 CPUExecutionProvider，intra_op 4 线程。
- 延迟口径：读图 + 预处理 + 骨干 + patch 嵌入 + 记忆库打分（不含模型加载）；每类 warmup 3 次、取 20 次中位数再对 15 类求均值。
- 内存口径：每个配置在独立子进程里跑，记该进程 RSS 峰值（含 Python/onnxruntime 基础开销，所以三档差别不大）。
- FP32 这一行比第 2 节略低（pixel 0.9233 vs 0.9234）是四舍五入；transistor 的 pixel 在本表是 0.8106（onnxruntime 口径，torch 口径 0.8123，见第 2 节）。

结论四条，好话坏话都写：

1. **体积是主要收益**：10.61 MB → 2.72 MB（3.90x），静态量化把 15 类整体 image AUROC 只压了 0.0013（0.9540→0.9527）、F1 只压 0.0026，pixel AUROC 压了 0.0044。
2. **本机延迟没有收益**：骨干 6.78 → 6.59 ms（-3%），端到端单帧 63.32 → 62.88 ms。原因有两层：x86 上 onnxruntime 的 FP32 卷积（MLAS）本来就快，QDQ 的 int8 卷积加进量化/反量化节点后抵掉了算力收益；端到端里预处理与记忆库检索是公共开销，量化管不到。另外实测 QuantFormat.QOperator（QLinearConv）在这台机器上反而 104 ms，官方也警告 x64 上 QOperator 性能差，所以本表用 QDQ。
3. **动态量化在 CPU 上是负优化**：体积一样降到 2.69 MB，但骨干慢 16 倍（6.78→108.38 ms），因为 onnxruntime 把 Conv 换成 ConvInteger，CPU 侧没有优化内核。CNN 端侧量化应当用静态 QDQ，这条是选型结论，比数字本身更有用。
4. **掉点集中在小目标/低对比度类**：image AUROC 掉最多的是 capsule（-0.0363）、pill（-0.0185）、transistor（-0.0146）；pixel AUROC 掉最多的是 pill（-0.0244）、toothbrush（-0.0243）、capsule（-0.0077）。这些类的缺陷小、对比度低，单个 patch 的弱响应被每张量激活量化误差抹平。反向的 toothbrush image +0.0417、screw +0.0021 是测试集小（42 / 160 张）带来的抖动，不代表量化变好。

> **诚实声明**：没有 ARM 板，以上全部是 x86 CPU 数据，README 与简历都写「x86 CPU INT8」，不写「已在边缘设备部署」。上板后的收益（ARM NEON int8 内核）未实测。

逐类明细见 [reports/量化对照表.md](reports/量化对照表.md)（脚本自动生成，14 处数字不许手改），方法、选型与失败分析见 [docs/量化与端侧部署.md](docs/量化与端侧部署.md)。

## 4. 一条命令跑起来

```bash
python -m pip install -r requirements-infer.txt   # 首装依赖（CPU 版 torch）
python scripts/run_all.py                         # 用已有数据：拟合+评估 -> 导出 ONNX -> 跑推理对比
python scripts/run_all.py --fetch --cats bottle   # 连数据一起下（走 hf-mirror）
python scripts/quantize_and_bench.py --cats all   # INT8 量化对照表（体积/精度/延迟/内存）
streamlit run app/streamlit_app.py                # 界面：选类别 -> 挑图 -> 异常分 + 热力图
```

界面长这样（bottle 类，broken_large 缺陷，异常分 0.3466 远高于阈值 0.1186，热力图正好落在瓶口裂纹上）：

![界面截图](docs/ui.jpg)

只验链路、不下数据也能跑（CI 里就是这么做的）：

```bash
python -m pytest tests -q          # 18 条：15 条纯 numpy + 3 条量化链路（需 onnx/onnxruntime）
python scripts/smoke_synthetic.py  # 合成数据端到端冒烟：AUROC = 1.0000
```

## 5. 它是怎么工作的

```
良品图 --resize 256--> ResNet18(ImageNet) --layer2 128x32x32
                                          --layer3 256x16x16
                       上采样对齐 + 拼接成 384 维 patch（32x32=1024 个）
                       3x3 邻域平均平滑 -> 贪心 coreset 采样 5% -> 记忆库
```

- 测试图走同一条路得到 patch 特征，和记忆库算余弦相似度，**异常分 = 1 - 最大相似度**
- 图像级分数取所有 patch 的最大值；像素级热力图 = patch 分数上采样回原图
- 阈值 = 良品训练集分数的 99.5% 分位数（不需要任何缺陷样本）
- 全流程免训练、免反向传播：**拟合一个类别 20-60 秒**，全靠 ImageNet 预训练特征

## 6. 目录

```
src/ano/         features.py(骨干, torch+onnx 两条路径) memory_bank.py(coreset) detector.py metrics.py io_utils.py
scripts/         fetch_data.py fit_and_eval.py export_onnx.py bench_infer.py smoke_synthetic.py run_all.py
                 quantize_and_bench.py（INT8 量化 + 对照表）
app/             streamlit_app.py
tests/           18 条单测（metrics / memory_bank / detector / 量化链路）
docs/            设计说明.md  ONNX对比报告.md  量化与端侧部署.md
reports/         量化对照表.md（脚本生成）+ 各类 metrics/summary（json 不入库）
```

## 7. 局限与下一步

- **screw 只有 0.77**：patch 网格 32x32 对小缺陷太粗，试 48x48 / 加 layer1 特征 / 多尺度
- **阈值口径偏乐观**：best F1 的阈值是在测试集上扫出来的；真实上线应在留出的良品集上定阈值
- **依赖分三层**：requirements.txt（numpy/pillow，CI 用）/ requirements-infer.txt（+torch/onnx）/ requirements-app.txt（+streamlit/matplotlib），CI 不用为跑单测装 2GB 的 torch
- **15 类已全覆盖，但没有逐类调参**：coreset 比例（0.05）、patch 网格（32x32）、top-k 全部 15 类共用一套超参，screw/grid/toothbrush 的短板很可能靠逐类调参能补一部分，本轮没做
- **只看 CPU**：没有 GPU 数据，简历上不会写 GPU 加速
- **量化只在 x86 上验过**：INT8 静态量化把体积压到 3.9x，但在这颗 i5 上延迟没收益（骨干 6.78→6.59 ms）；ARM 板（树莓派/Jetson/RK3588）未实测，不上板就不写「边缘部署」

## 8. 数据来源

MVTec AD（MVTec Software GmbH，CC BY-NC-SA 4.0，仅限非商业研究）。本项目通过 Hugging Face 公开镜像 `foersben/mvtec-ad` 的子集下载（`scripts/fetch_data.py`，默认走 `hf-mirror.com`），不重分发原始数据。

## 9. 简历上怎么写（两行版）

> **工业表面缺陷检测（MVTec AD 15 类）**：只用良品训练的无监督异常检测（PatchCore-lite，ResNet18 多层特征 + 贪心 coreset 记忆库），全 15 类平均 image AUROC 0.9540 / pixel AUROC 0.9234，全程 CPU（单类拟合 9~59 s、单图推理 53~77 ms）；把骨干导出 ONNX 用 onnxruntime 部署，纯前向 27.98 → 9.10 ms（3.07x）、15 类 image AUROC 与 F1 逐类逐位一致，并如实给出端到端只有 1.2~1.4x 的瓶颈分析（预处理与记忆库检索是公共开销）；Streamlit 界面可上传图片看异常分与热力图。

> **其他实践（端侧部署）**：MVTec 模型 INT8 静态量化后体积 **10.61 MB → 2.72 MB（3.90x）**，15 类 image AUROC 0.9540→0.9527、pixel 0.9233→0.9189（掉点 ≤0.005）；x86 CPU 单帧 63.3→62.9 ms（持平，如实写）；同时实测出动态量化在 CPU 上因 ConvInteger 无优化核反而慢 16 倍，量化脚本与对照表已开源。

面试被问到时可以顺着讲：为什么用无监督（缺陷样本少）、coreset 为什么要采样（O(n·k·d) 会爆）、为什么端到端加速比远低于骨干（公共开销）、screw 为什么差（patch 分辨率不够）、grid 为什么图像级弱但像素级强（整图最大分拉不开）、toothbrush 为什么差（只有 60 张良品，记忆库覆盖不足）、transistor 为什么定位糊（小缺陷 + 背景纹理混在一个 patch 里）。
