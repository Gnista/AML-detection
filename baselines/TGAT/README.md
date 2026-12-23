# TGAT · Wikipedia 时序图复现

本目录复现 Xu 等人发表于 ICLR 2020 的 [Inductive Representation Learning on Temporal Graphs](https://arxiv.org/abs/2002.07962)，包含未来链路预测、动态节点分类，以及三特征逻辑回归和输入遮蔽对照。可从本目录独立运行，不需要修改仓库根目录或其他基线。

**任务边界**　样本为 Wikipedia 编辑事件。账户筛查是研究动机，实验没有使用银行流水或洗钱标签。表中的 Top-K 以编辑记录计数，同一用户可出现多次。

## 快速运行

以下命令均从本目录执行。如果从仓库根目录开始，先运行 `cd baselines/TGAT`。建议使用 Python 3.13 的独立环境。

Windows PowerShell

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m unittest -v
& $py reproduce.py --out run
```

Linux 或 macOS

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python reproduce.py --out run
```

程序自动选择 CUDA 或 CPU。要匹配本机的 NVIDIA 环境，在安装 requirements 之前用同一解释器执行 `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`。下文的 `python` 均指上述环境的解释器，PowerShell 可写成 `& $py`。

[requirements.txt](requirements.txt) 列出直接依赖。离线单元测试只用合成样本，覆盖时序边界、采样、训练与权重回读等。正式运行先执行测试，再下载及校验数据、预处理、训练、评估、检查特征和运行补充对照。

### 数据与产物

- 数据来自 [Stanford JODIE](https://snap.stanford.edu/jodie/)。首次运行会获取 [wikipedia.csv](https://snap.stanford.edu/jodie/wikipedia.csv)，约 534 MiB。网络受限时可将文件放在 `data/wikipedia.csv`。两种方式都会验证 [SHA-256](data/wikipedia.sha256)。
- 预处理生成 `processed/`。157,474 条编辑涉及 8,227 名用户和 1,000 个页面。索引 0 留给填充，边采用 172 维输入，初始节点特征全零。
- 训练输出 `run/encoder.pt`、`run/classifier.pt`、`run/metrics.json` 和 `run/edge_history.json`。补充输出包括 `features.json`、`reading_checks.json`、`aml_eval.json`。原始数据、矩阵和权重均由本地生成或取得。
- 训练入口默认使用 `run/`。已有训练结果时会停止，避免覆盖。新实验可指定 `--out runs/trial2`。评估模式读取原有参数配置，更新检查文件，保留训练指标与权重。

## 常用命令

| 目的 | 命令 |
| --- | --- |
| 只校验、准备数据 | `python reproduce.py --prepare-only` |
| 从头训练并复评 | `python reproduce.py --out run` |
| 重新校验原始数据，重建特征并复评现有权重 | `python reproduce.py --eval-only --out run` |
| 使用已有矩阵快速复评主实验 | `python run.py --eval-only --out run` |
| 单独运行逻辑回归与输入遮蔽 | `python aml_eval.py --out run` |
| 演示第一批梯度和注意力 | `python trace_batch.py --out run` |
| 排除随机对照恰好等于真实页面的附加实验 | `python reproduce.py --exclude-current --out runs/strict` |

初次运行请先训练。复评需要同一实验的两份权重和 `metrics.json`，仅有参考 JSON 无法复评。单批演示固定使用默认协议。需要改变训练轮次、种子、批大小或邻居数时，先准备数据，再运行 `python run.py --help` 查看参数。非默认实验单独存放，后续命令传入对应的 `--out`。

## 参考结果

以下为原实验的一次运行。发布版在本地使用原实验权重复评。GPU 型号、依赖版本、采样和浮点计算会影响重训数值。原始设置与逐轮结果见 [训练指标](reference/metrics.json) 和 [验证曲线数据](reference/edge_history.json)。

| 链路测试组 | 真实编辑数 | AP | ROC-AUC | 准确率 |
| --- | ---: | ---: | ---: | ---: |
| 全部 | 23,621 | 94.78% | 94.64% | 87.42% |
| 两端均见过 | 11,856 | 94.97% | 94.82% | 87.83% |
| 至少一端未见 | 11,765 | 93.81% | 93.58% | 85.63% |

[节点分类与补充实验](reference/aml_eval.json) 使用最后 23,621 条编辑，正例 44 条。模型按分数降序排列，同分沿用输入顺序。

| 实验设置 | ROC-AUC | AP | 前 200 条命中 | 前 500 条命中 |
| --- | ---: | ---: | ---: | ---: |
| TGAT + MLP | 85.87% | 1.38% | 2 | 9 |
| 三特征逻辑回归 | 88.27% | 2.24% | 6 | 8 |
| 时间编码置零 | 79.67% | 1.07% | 2 | 7 |
| 历史边特征置零 | 72.17% | 0.66% | 2 | 3 |

逻辑回归的整体排序指标更高。TGAT 在前 500 条中多命中 1 条，在前 200 条中少命中 4 条。不能凭单个截点判断模型稳定领先。遮蔽只在推理时进行，所测为输入敏感性，单独评估模块增益还需重训。

## 方法与评估口径

1. [图索引](graph.py) 将双向交互按节点、时间和事件序号整理。只允许严格早于当前查询的历史，每跳有放回均匀抽取 20 条。二跳查询截止到一跳交互时刻。评估时允许读取测试期内已发生的历史。
2. [模型](model.py) 使用可学习余弦时间编码。中心表示、零边特征和零时间差编码用于构造查询。历史邻居、边属性和相对时间编码提供键和值。两层、双头，隐藏宽度 172，dropout 为 0.1。全空历史的注意力权重为零。
3. [训练与评估](run.py) 按 70% 和 85% 时间分位切分，屏蔽 922 个节点后保留 79,202 条训练交互。链路训练使用 Adam，学习率 0.0001，批量 200，种子 2020，最多 5 轮，按验证 AP 选择权重。全局 AP 与逐批 AP 分开记录。
4. 对照页面按测试组独立抽样。默认延续历史协议，允许对照与真实页面碰巧相同。复评中全部、已见、未见组分别有 23、13、25 次重合。严格模式只排除当前真实页面，不能保证该用户与对照页面永远无交互。三个组候选池不同，指标不可直接平均。
5. “未见”按训练图判断。至少一端未见的样本中，10,853 条的未见端点在评分前已有交互。另提供[两端均未见的补充结果](reference/features.json)，其候选池更小。两种口径不能混用。
6. 节点分类冻结编码器，取第一层用户表示，使用前 85% 记录训练 172 → 80 → 10 → 1 的 MLP，15 轮，学习率 0.0003，种子 222。[补充对照](aml_eval.py) 的逻辑回归输入为历史次数与最近间隔的 log1p 变换，以及无历史标记。历史统计只使用评分之前的事件。

## 来源与发布范围

- Xu et al. [Inductive Representation Learning on Temporal Graphs](https://arxiv.org/abs/2002.07962). ICLR 2020. [作者仓库与参考提交](https://github.com/StatsDLMathsRecomSys/Inductive-representation-learning-on-temporal-graphs/tree/66b2ccdd6d466f342900d8837c21224a49eda7e5)。
- Kumar, S., Zhang, X., & Leskovec, J. [Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks](https://snap.stanford.edu/jodie/). KDD 2019. 使用该数据集请引用 JODIE 论文。
- 早期本地实验参考了作者的代码。此目录按上述方法重新实现所需的注意力、时间编码、分类头和预处理，[权重读取器](checkpoints.py) 兼容早期本地实验的参数名。未附带上游源码、数据或模型权重。原始资料的适用条款由各权利方确定。
