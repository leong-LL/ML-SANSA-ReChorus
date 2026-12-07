# SANSA 推荐算法复现与对比实验（机器学习理论课大作业）

本项目在统一推荐评测框架 **ReChorus** 内复现论文：

> Jan Špičák, Vojtěch Hladík, Ladislav Peška, et al. *Scalable Approximate
> NonSymmetric Autoencoder for Collaborative Filtering.* RecSys 2023.
> DOI: 10.1145/3604915.3608827. 官方源码：https://github.com/glami/sansa

并在两个公开数据集上与框架内同属 General（一般 Top-K 推荐）类别的
BPRMF、NeuMF、POP 进行真实对比实验。所有指标均为本项目在 CPU 上真实
运行所得，原始日志见 `results/logs/`。

## 目录结构

```
├── README.md                     本文件
├── requirements.txt              依赖
├── code/
│   ├── models/general/
│   │   ├── SANSA.py              本作业实现的 SANSA（a-posteriori CHOLMOD 变体）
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

实验在 Python 3.12、CPU（4 核）上完成，依赖见 `requirements.txt`。
先克隆 ReChorus 主框架（本项目只新增模型文件，不改动框架源码）：

```bash
git clone https://github.com/THUwangcy/ReChorus.git
cd ReChorus/src
# 将 code/models/general/ 下的 SANSA.py、EASE.py 复制到 ReChorus/src/models/general/
pip install -r requirements.txt
```

## 数据

- **Amazon Grocery and Gourmet Food**：ReChorus 自带数据集
  （`ReChorus/data/Grocery_and_Gourmet_Food/`，14,681 用户 / 8,713 物品，
  train 121,893 条，dev/test 各 14,682 条，每条 99 个采样负样本）。
- **MovieLens-1M**：原始 ratings.dat 需从 https://grouplens.org/datasets/movielens/1m/
  下载，用 `code/tools/process_ml1m.py` 按 5-core、leave-one-out、99 负样本、
  紧凑重编号处理为 ReChorus 格式，输出到 `ReChorus/data/MovieLens_1M/`。

## 运行命令

以下命令均在 `ReChorus/src/` 目录下执行。

```bash
# EASE^R（闭式，--train 0 直接评估）
python main.py --model_name EASE --train 0 --reg_lambda 1000 \
  --dataset Grocery_and_Gourmet_Food --path ../data/ \
  --topk 10,20 --metric NDCG,HR --num_workers 0

# SANSA（a-posteriori CHOLMOD 稀疏化变体，--density 控制保留条目比例）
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

批量复现网格：

```bash
python ../../code/tools/grid_closed.py Grocery_and_Gourmet_Food
python ../../code/tools/grid_closed.py MovieLens_1M
python ../../code/tools/gather_summary.py
python ../../code/tools/make_figs.py
```

## 评测口径

ReChorus 采样协议：每个测试正样本配 99 个随机未交互负样本，共 100 个候选；
HR@K = 正样本排名 ≤ K 的比例，NDCG@K = hit / log2(rank+1)。
该协议下 HR@K 与全量排序 Recall@K 口径不同，报告中已注明。

## 复现说明（偏差声明）

论文 SANSA 的完整大规模机制为「稀疏近似 Cholesky（CHOLMOD/ICF）+ UMR
稀疏近似逆」，需要 SuiteSparse/CHOLMOD 等原生库；本作业运行环境无管理员
权限、无法安装 SuiteSparse，且数据集规模较小（物品数 ≤ 9k），稠密逆可直接
装入内存。因此本项目复现的是论文的 **a-posteriori（CHOLMOD）稀疏化变体**：
先求精确逆 P=(XᵀX+λI)⁻¹，再按 |条目| 幅度保留目标密度的条目，最后套用
EASE^R 解码器列缩放。密度 → 1 时与稠密 EASE^R 数值完全一致（等价性校验通过），
密度消融复现了论文「随密度单调收敛到 EASE^R」的结论。两阶段稀疏 LDLᵀ + UMR
机制在报告中作为论文方法描述，未在本环境冒充复现。
