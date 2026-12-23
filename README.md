# 中文社交文本谣言识别

[![Offline model tests](https://github.com/Escapeeeeeeeee/bert-lstm-rumor-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Escapeeeeeeeee/bert-lstm-rumor-detection/actions/workflows/tests.yml)

[数据清洗](rumor/data.py) · [模型实现](rumor/model.py) · [训练与评估](rumor/training.py) · [离线测试](tests)

我独立开发了这套中文社交文本分类系统，结合 BERT、双向 LSTM 和注意力池化识别谣言线索。给定一条帖子，模型输出它属于「谣言」标注类的分数。仓库提供数据清洗、训练选模、独立测试和离线推理的完整流程。

## 模型架构

```mermaid
flowchart LR
    A[中文文本] --> B[中文 BERT<br/>冻结参数]
    B --> C[双向 LSTM<br/>两层 × 每向 256]
    C --> D[掩码注意力池化]
    D --> E[线性层 + Sigmoid]
    E --> F[谣言类分数]
```

中文 BERT 提供上下文表示，训练只更新双向 LSTM、注意力层和分类层。每个有效位置产生一个 512 维向量。注意力层为这些向量打分，加权求和得到整条帖子的表示。

对短文本，补齐长度可能超过正文长度。模型在两处排除填充位置的影响。先按有效长度打包序列，让双向 LSTM 只处理实际输入，再在注意力归一化前屏蔽填充位置。[回归测试](tests/test_model.py)将同一句话按两种长度输入，检查模型输出在数值容差内是否一致。

模型只读取文本，不检索外部证据。分数反映模型对训练标签的拟合，判断消息真伪仍需独立查证。

## 原版实验结果与复核

原版实验将 40,009 条样本按 8∶2 随机划分，32,007 条用于训练，8,002 条留出。根据原始混淆矩阵，模型判断正确 7,672 条，**准确率为 95.88%**。以谣言（标签 1）为正类，**精确率为 96.43%，召回率为 95.38%，F1 为 95.90%**。

| 原始标签 | 预测为非谣言 | 预测为谣言 |
| --- | ---: | ---: |
| 非谣言 | 3,814 | 143 |
| 谣言 | 187 | 3,858 |

**结果的适用范围。** 复查原始划分后，我发现留出集中有 1,641 条文本（20.51%）也出现在训练集中，同一留出集还用于跟踪训练过程。另有部分样本以账号认证状态推断标签。这些因素会影响对模型泛化能力的判断。

以上是原版的历史结果。公开版调整了标签来源、去重、数据划分和填充处理，尚未在完整数据上重新训练和评估。

## 快速验证

使用 Python 3.11，在仓库根目录创建虚拟环境。在 Windows PowerShell 中运行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

在 macOS 或 Linux 上，创建虚拟环境后用 `source .venv/bin/activate` 激活。接着安装 CPU 版依赖并运行测试。

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

安装依赖后，8 项测试可断网运行，无需下载预训练权重。[数据测试](tests/test_data.py)检查显式标签、去重、冲突处理和分层划分。[端到端测试](tests/test_model.py)在临时目录创建微型随机 BERT、词表和虚构文本，执行一轮 CPU 训练，检查模型导出、重载和预测。

如需 GPU 训练，先按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) 选择与本机匹配的 2.8.0 CUDA 版本，再安装其余依赖。训练默认检测 CUDA，CPU 路径使用单精度。

## 数据准备

准备有使用权限的 UTF-8 CSV 文件。按表头读取 `text` 和 `label`，忽略其他列。约定 `0` 为非谣言、`1` 为谣言。以下示例只展示格式。

```csv
text,label
星球书店周六举办读书会,0
星球书店声称一张书签能改变天气,1
```

每类清洗后至少需要三条不同文本，才能在训练、验证和测试集中都保留该类样本。实际评估需要更多具有代表性的样本。

```bash
python -m rumor prepare data/source.csv --output data/clean.csv
```

可以在 `prepare` 后传入多个 CSV。若原帖按 JSON 文件存储，每个文件需包含字符串字段 `text`，另备一份 `filename,label` 映射表。下列命令仅导入映射表列出的文件。

```bash
python -m rumor prepare --posts data/posts --labels data/labels.csv --output data/posts-clean.csv
```

[数据模块](rumor/data.py)删除标点及其他非词字符，归并空白，排除空文本。去重键忽略空白和大小写。同文同标只保留首条，标签冲突时剔除整组。命令会汇总输入、重复、冲突和保留数量。输出路径需未被占用。

## 训练和预测

```bash
python -m rumor train --data data/clean.csv --output runs/baseline --epochs 10 --batch-size 64 --seed 42
python -m rumor predict --model runs/baseline --text "星球书店将在周六举办读书会。"
```

首次训练会获取 [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese) 的配置、词表与权重。离线训练可传入 `--encoder models/bert-base-chinese`，目录需含模型配置、词表和 safetensors 权重。显存不足可减小 `--batch-size`，或指定 `--device cpu`。

训练前再次清洗和去重，按类别分层，将样本以约 8∶1∶1 的比例分到训练、验证和测试集。每段输入最多包含 120 个词元，含特殊标记。

训练使用 Adam 优化器和二元交叉熵损失，初始学习率为 `0.001`。验证损失停滞时降低学习率。训练结束后恢复验证损失最低的一轮参数，在测试集上评估一次。

每次训练使用新的输出目录。`predict` 直接读取该目录，返回 `label`、`class_name` 和正类分数 `rumor_score`，无需再次下载模型。

| 输出 | 内容 |
| --- | --- |
| `classifier.safetensors`、配置与词表 | 完整分类模型与离线推理所需文件 |
| `metrics.json` | 清洗统计、划分规模、每轮损失与准确率、选中轮次、测试集准确率、精确率、召回率、F1、ROC-AUC 和混淆矩阵 |
| `report.png` | 文本长度、类别分布、训练曲线、混淆矩阵和 ROC 曲线 |

## 如何解读评估结果

**模型能排对顺序，也可能漏掉所有正例。** [单元测试](tests/test_model.py)给两个负例指定 0.1 和 0.2，给两个正例指定 0.3 和 0.4。正例都排在负例前，ROC-AUC 为 1。但按正类分数大于 0.5 的决策规则，四条都判为负例，正类 F1 为 0。这组人工分数用于验证指标计算，实际评估应结合混淆矩阵检查漏判和误判。

### 实验设计与数据质量

| 原实验中的风险 | 整理版的处理 |
| --- | --- |
| 用账号认证状态推断内容真假 | 只接受显式帖子标注，导入前应核对原始标签定义 |
| 重复文本跨集合、同一集合兼做验证和测试 | 清洗去重后独立划分，测试集不参与选模 |
| 样本演示与交互预测的标签文字不一致 | 统一正类为谣言，ROC-AUC 使用阈值化前的分数 |
| 补齐位置影响双向递归和注意力 | 新训练启用序列打包与掩码，旧权重保留原计算方式 |

同一事件的改写文本、截断后相同的输入仍可能出现在不同集合。评估跨事件或未来时间段的泛化能力时，应另行按事件或时间分组。

### 兼容旧权重

有可信的原始 `state_dict` 文件时，可通过单独入口复查历史模型。下列命令读取本地配置和词表，按原始交互预测逻辑保留标点、固定长度 120、未屏蔽的池化和大于等于 0.5 的正类阈值。

```bash
python -m rumor predict --legacy models/lstm_model_weights.pth --encoder models/bert-base-chinese --text "星球书店将在周六举办读书会。"
```

兼容入口使用 `torch.load(..., weights_only=True)` 严格匹配参数。旧权重继承了历史训练数据的局限，不能据此评估新流程。

### 来源与发布范围

原课程工程记录的资料包括 [CED 论文](https://arxiv.org/abs/1811.04175) 和 [NLP_Bus_Pro 的 fake_news 目录](https://github.com/lqhou/NLP_Bus_Pro/tree/master/fake_news)。这里保留文本分类流程和虚构测试样例。原帖、账号信息、训练权重及课程材料均未收录。
