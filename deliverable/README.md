# SANSA 推荐算法复现与对比实验（机器学习理论课大作业）

本项目在统一推荐评测框架 **ReChorus** 内复现论文：

> Martin Špičák, Radek Bartyzal, Antonin Hovsekovác, Ladislav Peška,
> Miroslav Tůma. *Scalable Approximate NonSymmetric Autoencoder for
> Collaborative Filtering.* RecSys 2023.
> DOI: 10.1145/3604915.3608827. 官方源码：https://github.com/glami/sansa

并在两个公开数据集上与框架内同属 general（常规 Top-K 推荐）类别的
BPRMF、NeuMF、POP 进行真实对比实验。所有指标均为本项目在 CPU 上真实
运行所得，原始日志见 `results/logs/`。

## 目录结构

```
├── README.md                     本文件
├── code/
│   ├── models/general/
│   │   ├── SANSA.py              本作业实现的 SANSA（a-posteriori 密度裁剪变体）
│   │   └── EASE.py                对照基线 EASE^R（Steck, WWW'2019）
│   └── tools/
│       ├── grid_closed.py        闭式模型（EASE/SANSA）正则与密度网格
│       ├── make_figs.py          由结果生成消融图与对比柱状图
│       ├── gather_summary.py     汇总 dev/test 指标与耗时
│       ├── process_ml1m.py       MovieLens-1M 预处理（5-core / leave-one-out / 99 负样本）
│       └── run_experiments.py    神经模型（BPRMF/NeuMF）驱动脚本
├── results/
│   ├── summary_final.csv         全部模型最终 test/dev 指标汇总
│   ├── closed_*.csv               闭式模型网格结果
│   └── logs/                     每个模型完整训练/评估日志
├── figs/                         报告插图
└── report/                       作业报告（Markdown / docx）
```

## 环境安装

实验在 Python 3.10、CPU 上完成，Python 3.10 及以上版本均可运行。

本项目基于 ReChorus 现行 master 版（模型按 general / sequential / context /
reranker 等目录组织）。把它解压或 clone 到与本 `deliverable/` 同级的目录即可，
目录名可以是 `ReChorus-master`、`ReChorus` 等，工具脚本会自动识别：

```
作业根目录/
├── deliverable/          本交付包（report / code / results / figs）
└── ReChorus-master/      ReChorus 源码
```

```bash
# 1) 把两个模型文件放进框架的 general 目录
#    EASE.py 与 SANSA.py 均为新增文件（master 版 general 下没有这两个模型），
#    不会覆盖框架已有文件
cp code/models/general/SANSA.py  <作业根>/ReChorus-master/src/models/general/
cp code/models/general/EASE.py   <作业根>/ReChorus-master/src/models/general/

# 2) 安装依赖
pip install torch numpy pandas scipy scikit-learn pyyaml matplotlib tqdm
```

其中 `scikit-learn`、`pyyaml` 是框架运行时的顶层依赖（`CTRRunner.py`、
`BaseRerankerModel.py` 会直接 import），缺少会在启动时报 ImportError。

框架的 `models/general/__init__.py` 用 glob 扫描目录，文件放进去即可被
`--model_name` 注册，无需修改 `__init__.py` 或任何框架源码。

## 数据

- **Amazon Grocery and Gourmet Food**：ReChorus 自带数据集，位于
  `ReChorus-master/data/Grocery_and_Gourmet_Food/`（14,681 用户 / 8,713 物品，
  train 121,892 条，dev/test 各 14,681 条，每条 99 个采样负样本）。
- **MovieLens-1M**：原始 ratings.dat 需从 https://grouplens.org/datasets/movielens/1m/
  下载，用 `code/tools/process_ml1m.py` 按 5-core、leave-one-out、99 负样本、
  紧凑重编号处理为 ReChorus 格式，输出到 `ReChorus-master/data/MovieLens_1M/`。
  注意：框架自带的 `MovieLens-1M.ipynb` 只保留 rating≥4 的交互，而本作业把
  **全部评分都视为隐式正反馈**，以与 Grocery 的隐式设定保持一致，因此本作业
  的 ML-1M 规模（6,040 用户 / 3,416 物品 / 987,531 训练交互）与该 notebook 略有不同。

## 路径配置（可选）

`code/tools/` 下的脚本按自身位置推导路径，默认假设 ReChorus 与本包同级、
结果写回 `deliverable/results/`、图片写回 `deliverable/figs/`，通常无需任何配置。
若目录布局不同，可用环境变量覆盖：

| 变量 | 作用 | 默认 |
|---|---|---|
| `RECHORUS_SRC` | 框架 `src/` 路径 | 自动探测同级 `ReChorus*/src` |
| `PYTHON` | 运行框架的解释器 | 当前解释器 `sys.executable` |
| `RESULTS_DIR` | 结果输出目录 | `deliverable/results` |
| `FIGS_DIR` | 图片输出目录 | `deliverable/figs` |
| `ML1M_RAW` | ML-1M 原始 ratings.dat | 作业根目录下 `data_raw/ml-1m/ratings.dat` |
| `ML1M_OUT` | ML-1M 处理后输出目录 | 自动探测 `ReChorus*/data/MovieLens_1M` |

## 运行命令

以下命令均在 `ReChorus/src/` 目录下执行。

```bash
# EASE^R（闭式，--train 0 直接评估）
python main.py --model_name EASE --train 0 --reg_lambda 1000 \
  --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --topk 10,20 --metric NDCG,HR --num_workers 0

# SANSA（a-posteriori 密度裁剪变体，--density 控制保留条目比例）
python main.py --model_name SANSA --train 0 --reg_lambda 500 --density 0.02 \
  --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --topk 10,20 --metric NDCG,HR --num_workers 0

# BPRMF
python main.py --model_name BPRMF --emb_size 64 --lr 1e-3 --l2 1e-6 \
  --epoch 200 --early_stop 10 \
  --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --topk 10,20 --metric NDCG,HR --num_workers 0

# NeuMF
python main.py --model_name NeuMF --emb_size 64 --layers '[64]' \
  --lr 5e-4 --l2 1e-7 --dropout 0.2 --epoch 200 --early_stop 10 \
  --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --topk 10,20 --metric NDCG,HR --num_workers 0
```

批量复现网格（在**作业根目录**下执行，脚本会自动定位框架源码）：

```bash
python deliverable/code/tools/grid_closed.py Grocery_and_Gourmet_Food
python deliverable/code/tools/grid_closed.py MovieLens_1M
python deliverable/code/tools/gather_summary.py
python deliverable/code/tools/make_figs.py
```

## 评测口径

ReChorus 采样协议：每个测试正样本配 99 个随机未交互负样本，共 100 个候选；
HR@K = 正样本排名 ≤ K 的比例，NDCG@K = hit / log2(rank+1)。
该协议下 HR@K 与全量排序 Recall@K 口径不同，报告中已注明。

## 复现说明（偏差声明）

论文 SANSA 的完整大规模机制为「稀疏近似 Cholesky（CHOLMOD/ICF）+ UMR
稀疏近似逆」，需要 SuiteSparse/CHOLMOD 等原生库；本作业运行环境无管理员
权限、无法安装 SuiteSparse，且数据集规模较小（物品数 ≤ 9k），稠密逆可直接
装入内存。因此本项目按论文 a-posteriori 稀疏化的思路，用纯 numpy/scipy 实现了一个可
运行的近似变体：先求精确逆 P=(XᵀX+λI)⁻¹，再按 |条目| 幅度保留目标密度的
条目，最后套用 EASE^R 解码器列缩放（不使用 CHOLMOD，故与论文的稀疏
Cholesky 分解实现在数值细节上存在差异）。密度 → 1 时与稠密 EASE^R 数值
完全一致（等价性校验通过），密度消融复现了论文「随密度单调收敛到 EASE^R」
的结论。两阶段稀疏 LDLᵀ + UMR 机制在报告中作为论文方法描述，未在本环境
冒充复现。
