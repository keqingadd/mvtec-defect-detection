# MVTec AD 表面缺陷检测：PatchCore-lite + ONNX 推理 + Streamlit 界面

![ci](https://github.com/keqingadd/mvtec-defect-detection/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.12-blue)
![image AUROC](https://img.shields.io/badge/image%20AUROC-0.9596%20(8%E7%B1%BB)-brightgreen)
![onnx speedup](https://img.shields.io/badge/ONNX%20speedup-3.07x-blueviolet)

工业表面缺陷检测：**只用良品训练**的无监督异常检测（PatchCore-lite），导出 ONNX 做推理加速对比，配一个能上传图片看热力图的 Streamlit 界面。全部在 CPU 上跑，没有 GPU 也能复现。

## 1. 结果（本机实测，8 个 MVTec AD 类别）

| 类别 | 训练图 | 测试图 | image AUROC | pixel AUROC | best F1 | 拟合耗时 | 单图推理 |
|---|---|---|---|---|---|---|---|
| bottle | 209 | 83 | **1.0000** | 0.9758 | 1.0000 | 27 s | 62 ms |
| hazelnut | 391 | 109 | **1.0000** | 0.9755 | 1.0000 | 60 s | 78 ms |
| cable | 224 | 150 | 0.9948 | 0.9425 | 0.9727 | 35 s | 75 ms |
| metal_nut | 219 | 115 | 0.9946 | 0.8990 | 0.9891 | 25 s | 55 ms |
| carpet | 280 | 117 | 0.9819 | 0.9616 | 0.9775 | 43 s | 77 ms |
| transistor | 213 | 100 | 0.9754 | 0.8123 | 0.9620 | 33 s | 77 ms |
| pill | 267 | 167 | 0.9574 | 0.8743 | 0.9571 | 32 s | 59 ms |
| screw | 320 | 160 | 0.7729 | 0.8340 | 0.8582 | 39 s | 62 ms |
| **均值** | | | **0.9596** | **0.9094** | **0.9646** | | |

> 8 类里 5 类 image AUROC ≥ 0.98，两类短板各不相同：
> - **screw 0.7729**：细长小缺陷在 32x32 的 patch 网格上只占 1-2 个格子，热力图分辨率吃不满；
> - **transistor pixel AUROC 0.8123**：图像级判得出来（0.9754），但定位偏糊 —— 缺陷区域小、且同一个 patch 内混着良品纹理。
>
> 这两类正是后面最值得调的（提高 patch 网格 / 加 layer1 特征 / 多尺度）。

## 2. ONNX 推理对比（同一台 CPU）

ResNet18 骨干前向，输入 1x3x256x256：

| 线程 | batch | PyTorch p50 | ONNX Runtime p50 | 加速比 |
|---|---|---|---|---|
| 1 | 1 | 55.54 ms | 23.50 ms | 2.36x |
| 4 | 1 | 27.98 ms | 9.10 ms | **3.07x** |
| 8 | 1 | 20.23 ms | 6.42 ms | 3.15x |
| 8 | 8 | 136.71 ms | 48.47 ms | 2.82x（吞吐 58.5 → 165.0 img/s） |

端到端单图链路（读图+预处理+骨干+patch 嵌入+记忆库检索，4 线程）：**PyTorch 52.59 ms → ORT 37.76 ms（1.39x）**。

导出后数值一致性：layer2 最大绝对误差 3.1e-06、layer3 1.97e-06；切到 onnxruntime 后端重跑 8 个类别，**image AUROC 与 best F1 逐类完全一致**，pixel AUROC 只有 transistor 差 0.0017（0.8123 → 0.8106，热力图按 min-max 归一化，对 1e-6 级数值差异敏感），其余 7 类逐位相同。端到端单图也从 62~78 ms 降到 47~62 ms。细节见 [docs/ONNX对比报告.md](docs/ONNX对比报告.md)。

## 3. 一条命令跑起来

```bash
python -m pip install -r requirements-infer.txt   # 首装依赖（CPU 版 torch）
python scripts/run_all.py                         # 用已有数据：拟合+评估 -> 导出 ONNX -> 跑推理对比
python scripts/run_all.py --fetch --cats bottle   # 连数据一起下（走 hf-mirror）
streamlit run app/streamlit_app.py                # 界面：选类别 -> 挑图 -> 异常分 + 热力图
```

界面长这样（bottle 类，broken_large 缺陷，异常分 0.3466 远高于阈值 0.1186，热力图正好落在瓶口裂纹上）：

![界面截图](docs/ui.jpg)

只验链路、不下数据也能跑（CI 里就是这么做的）：

```bash
python -m pytest tests -q          # 15 条单测，纯 numpy，不需要 torch
python scripts/smoke_synthetic.py  # 合成数据端到端冒烟：AUROC = 1.0000
```

## 4. 它是怎么工作的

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

## 5. 目录

```
src/ano/         features.py(骨干, torch+onnx 两条路径) memory_bank.py(coreset) detector.py metrics.py io_utils.py
scripts/         fetch_data.py fit_and_eval.py export_onnx.py bench_infer.py smoke_synthetic.py run_all.py
app/             streamlit_app.py
tests/           15 条单测（metrics / memory_bank / detector）
docs/            设计说明.md  ONNX对比报告.md
```

## 6. 局限与下一步

- **screw 只有 0.77**：patch 网格 32x32 对小缺陷太粗，试 48x48 / 加 layer1 特征 / 多尺度
- **阈值口径偏乐观**：best F1 的阈值是在测试集上扫出来的；真实上线应在留出的良品集上定阈值
- **依赖分三层**：requirements.txt（numpy/pillow，CI 用）/ requirements-infer.txt（+torch/onnx）/ requirements-app.txt（+streamlit/matplotlib），CI 不用为跑单测装 2GB 的 torch
- **只用 8 个类别**：MVTec AD 共 15 类（已覆盖 5 个常见类 + transistor/cable/pill 三个难类），剩 7 类（tile/wood/leather/grid/zipper/toothbrush/capsule）尚未下载评估，全量约 40 分钟（本机），脚本已支持 `--cats` 全量
- **只看 CPU**：没有 GPU 数据，简历上不会写 GPU 加速

## 7. 数据来源

MVTec AD（MVTec Software GmbH，CC BY-NC-SA 4.0，仅限非商业研究）。本项目通过 Hugging Face 公开镜像 `foersben/mvtec-ad` 的子集下载（`scripts/fetch_data.py`，默认走 `hf-mirror.com`），不重分发原始数据。
## 8. 简历上怎么写（两行版）

> **工业表面缺陷检测（MVTec AD）**：只用良品训练的无监督异常检测（PatchCore-lite，ResNet18 多层特征 + 贪心 coreset 记忆库），8 类平均 image AUROC 0.9596 / pixel AUROC 0.9094；把骨干导出 ONNX 用 onnxruntime 部署，纯前向延迟 27.98 → 9.10 ms（3.07x，精度零损失），并给出端到端只快 1.39x 的瓶颈分析；Streamlit 界面可上传图片看异常分与热力图。

面试被问到时可以顺着讲：为什么用无监督（缺陷样本少）、coreset 为什么要采样（O(n·k·d) 会爆）、为什么端到端加速比远低于骨干（公共开销）、screw 为什么差（patch 分辨率）、transistor 为什么定位糊（小缺陷 + 背景纹理混在一个 patch 里）。
