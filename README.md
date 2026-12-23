# 中文谣言识别实验

[![Offline model tests](https://github.com/Escapeeeeeeeee/bert-lstm-rumor-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Escapeeeeeeeee/bert-lstm-rumor-detection/actions/workflows/tests.yml)

**BERT · BiLSTM · Attention**　[模型实现](rumor/model.py) · [训练与评估](rumor/training.py) · [离线测试](tests)

一个机器学习课程团队项目的整理版。给定一段中文社交媒体文本，模型输出它属于「谣言」标注类的分数。实验关注短文本中的有效词元如何参与序列建模，以及重复文本和错误标签如何影响评估。

```mermaid
flowchart LR
    A[中文文本] --> B[中文 BERT<br/>冻结参数]
    B --> C[双向 LSTM<br/>两层 × 每向 256]
    C --> D[掩码注意力池化]
    D --> E[线性层 + Sigmoid]
    E --> F[谣言类分数]
```

模型只读取文本，不检索外部证据。分数反映模型对训练标签的拟合，不能用来判定事实真伪或直接作出内容处置决定。

## 快速验证

使用 Python 3.11，在仓库根目录运行。下列命令安装 CPU 版依赖，适合在普通电脑上验证完整流程。

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux 使用 source .venv/bin/activate

python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

依赖安装后，测试可断网运行。[端到端测试](tests/test_model.py)在临时目录创建微型随机 BERT、词表和虚构文本，执行一轮 CPU 训练，检查模型导出、重载和预测。它还验证补齐长度不改变新模型的输出，以及 ROC-AUC 使用连续分数。合成样本仅验证程序行为。

如需 GPU 训练，先按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)选择与本机匹配的 2.8.0 CUDA 版本，再安装其余依赖。训练默认检测 CUDA，CPU 路径使用单精度。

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

- **序列建模**　输入最多 120 个词元，包含特殊标记。冻结 BERT 并关闭其随机失活，按有效长度打包输入双向 LSTM，在注意力归一化前屏蔽补齐位置。
- **训练与选模**　使用 Adam、初始学习率 `0.001` 和 `BCEWithLogitsLoss`。验证损失停滞时降低学习率，保留验证损失最低的一轮。
- **评估**　训练前再次清理、去重，随后按类别分层，约按 8∶1∶1 划分训练、验证、测试集。选定模型后仅评估一次测试集。正类分数大于 0.5 时预测为谣言。

每次训练使用新的输出目录。`predict` 直接读取该目录，返回 `label`、`class_name` 和正类分数 `rumor_score`，无需再次下载模型。

| 输出 | 内容 |
| --- | --- |
| `classifier.safetensors`、配置与词表 | 完整分类模型与离线推理所需文件 |
| `metrics.json` | 清洗统计、划分规模、每轮损失与准确率、选中轮次、测试集准确率、精确率、召回率、F1、ROC-AUC 和混淆矩阵 |
| `report.png` | 文本长度、类别分布、训练曲线、混淆矩阵和 ROC 曲线 |

## 复现实验时的注意事项

| 原实验中的风险 | 整理版的处理 |
| --- | --- |
| 用账号认证状态推断内容真假 | 只接受显式帖子标注，导入前应核对原始标签定义 |
| 重复文本跨集合、同一集合兼做验证和测试 | 清洗去重后独立划分，测试集不参与选模 |
| 样本演示与交互预测的标签文字不一致 | 统一正类为谣言，ROC-AUC 使用阈值化前的分数 |
| 补齐位置影响双向递归和注意力 | 新训练启用序列打包与掩码，旧权重保留原计算方式 |

同一事件的改写文本、截断后相同的输入仍可能出现在不同集合。评估跨事件或未来时间段的泛化能力时，应另行按事件或时间分组。这里不报告旧实验的性能数字。

### 兼容旧权重

有可信的原始 `state_dict` 文件时，可通过单独入口复查历史模型。下列命令读取本地配置和词表，按原始交互预测逻辑保留标点、固定长度 120、未屏蔽的池化和大于等于 0.5 的正类阈值。

```bash
python -m rumor predict --legacy models/lstm_model_weights.pth --encoder models/bert-base-chinese --text "星球书店将在周六举办读书会。"
```

兼容入口使用 `torch.load(..., weights_only=True)` 严格匹配参数。旧权重继承了历史训练数据的局限，不能据此评估新流程。

### 来源与发布范围

原课程工程记录的资料包括 [CED 论文](https://arxiv.org/abs/1811.04175)和 [NLP_Bus_Pro 的 fake_news 目录](https://github.com/lqhou/NLP_Bus_Pro/tree/master/fake_news)。这里保留文本分类流程和虚构测试样例。原帖、账号信息、训练权重及课程材料均未收录。
