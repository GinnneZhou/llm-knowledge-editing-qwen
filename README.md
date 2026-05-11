# LLM Knowledge Editing with Qwen2.5, ROME and MEMIT

本项目用于完成课程作业 **方向-03：大模型知识编辑（Knowledge Editing for LLMs）**。实验基于 `Qwen/Qwen2.5-0.5B` 和 EasyEdit，完成以下内容：

- Task 1：构建 10 条自定义事实更新数据，并进行编辑前 Baseline 测试。
- Task 2：使用 ROME 对 10 条事实逐条编辑。
- Task 3：使用 MEMIT 对 ZsRE 中 500 条数据进行一次性批量知识注入。
- Task 4：汇总 ES、PS、NS 三个指标。
- Bonus：英文注入事实，中文提问测试跨语种泛化。

## 1. 项目结构

```text
.
├── baseline.py                         # Task 1: 原始模型 Baseline 测试
├── edit_rome.py                        # Task 2: ROME 单条事实编辑
├── edit_memit.py                       # Task 3: MEMIT 批量事实编辑
├── evaluate.py                         # Task 4: 汇总 ES / PS / NS
├── bonus_cross_lingual.py              # Bonus: 跨语种泛化测试
├── prepare_zsre_500.py                 # 将 ZsRE 原始数据转换为 500 条批量编辑数据
├── utils.py                            # 公共工具函数与 EasyEdit 兼容性补丁
├── requirements.txt                    # Python 依赖
├── data/
│   ├── custom_10.json                  # 自定义 10 条事实更新数据
│   ├── zsre_500.json                   # ZsRE 前 500 条转换结果，若缺失可重新生成
│   └── raw/zsre_mend_eval.json         # ZsRE 原始下载文件，若缺失可重新下载
├── hparams/
│   ├── ROME/qwen2.5-0.5b.yaml          # ROME 超参数
│   └── MEMIT/qwen2.5-0.5b.yaml         # MEMIT 超参数
├── results/                            # 实验输出
└── reports/                            # 实验报告
```

## 2. 环境准备

建议使用 Python 3.10 和 CUDA GPU 环境。所有命令默认在项目根目录下运行：

```bash
cd llm-knowledge-editing-qwen
```

创建并激活环境：

```bash
conda create -n ke python=3.10
conda activate ke
pip install -r requirements.txt
```

EasyEdit 使用官方 GitHub 源码，不使用 PyPI 上的 `easyeditor` 包：

```bash
mkdir -p external
git clone https://github.com/zjunlp/EasyEdit.git external/EasyEdit
```

注意：

- 不要执行 `pip install easyeditor`。PyPI 包版本较旧，会锁定旧版 `tokenizers`，与 Qwen2.5 所需的 `transformers/tokenizers` 版本冲突。
- 当前 EasyEdit 仓库没有 `setup.py` 或 `pyproject.toml`，因此不需要执行 `pip install -e external/EasyEdit`。
- 本项目脚本会自动将 `external/EasyEdit` 加入 Python 搜索路径。

## 3. 数据准备

### 3.1 自定义 10 条事实数据

Task 1 和 Task 2 使用：

```text
data/custom_10.json
```

每条样本包含：

| 字段 | 含义 |
|---|---|
| `case_id` | 样本编号 |
| `subject` | 被编辑事实主体 |
| `prompt` | 直接编辑提示词 |
| `target_new` | 希望注入的新答案 |
| `ground_truth` | 编辑前旧答案或原始答案 |
| `rephrase_prompt` | 同义改写提示，用于 PS 泛化性评估 |
| `locality_prompt` | 无关事实提示，用于 NS 局部性评估 |
| `locality_ground_truth` | 无关事实的正确答案 |

### 3.2 ZsRE 500 条批量数据

Task 3 使用 ZsRE 前 500 条数据。如果 `data/zsre_500.json` 已存在，可以直接运行 MEMIT；如果缺失，可以重新下载并转换：

```bash
mkdir -p data/raw
wget -O data/raw/zsre_mend_eval.json \
  https://rome.baulab.info/data/dsets/zsre_mend_eval.json

python prepare_zsre_500.py \
  --input data/raw/zsre_mend_eval.json \
  --out data/zsre_500.json \
  --limit 500
```

检查数据条数：

```bash
python - <<'PY'
import json
for path in ["data/custom_10.json", "data/zsre_500.json"]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(path, len(data))
PY
```

## 4. Task 1: Baseline Evaluation

目的：在不编辑模型的情况下，测试原始模型是否存在旧知识、错误知识或知识盲区。

运行命令：

```bash
python baseline.py \
  --model Qwen/Qwen2.5-0.5B \
  --data data/custom_10.json \
  --out results/baseline_custom.json
```

输出文件：

```text
results/baseline_custom.json
```

该文件包含每条样本的原始模型输出，以及是否命中 `target_new` / `ground_truth` 的判断。

## 5. Task 2: ROME 单条事实编辑

目的：使用 ROME 对 `data/custom_10.json` 中的 10 条事实逐条进行编辑。脚本每次编辑一条样本，并重新初始化编辑器，相当于每条编辑后恢复模型权重。

运行命令：

```bash
python edit_rome.py \
  --data data/custom_10.json \
  --hparams hparams/ROME/qwen2.5-0.5b.yaml \
  --out results/rome_metrics.json
```

输出文件：

```text
results/rome_metrics.json
```

关键字段：

| 字段 | 含义 |
|---|---|
| `post.rewrite_acc` | 直接编辑成功率，对应 ES |
| `post.rephrase_acc` | 改写提示成功率，对应 PS |
| `post.locality` | 无关事实保持情况，对应 NS |

本次实验中 ROME 汇总结果：

| 方法 | 数据规模 | ES | PS | NS |
|---|---:|---:|---:|---:|
| ROME | 10 | 96.00% | 68.67% | 58.33% |

## 6. Task 3: MEMIT 批量知识编辑

目的：使用 MEMIT 对 ZsRE 前 500 条样本进行一次性批量知识注入，并记录耗时和显存占用。

建议先用 5 条样本测试环境：

```bash
python edit_memit.py \
  --data data/zsre_500.json \
  --hparams hparams/MEMIT/qwen2.5-0.5b.yaml \
  --out results/memit_metrics_test5.json \
  --limit 5
```

正式运行 500 条：

```bash
python edit_memit.py \
  --data data/zsre_500.json \
  --hparams hparams/MEMIT/qwen2.5-0.5b.yaml \
  --out results/memit_metrics.json \
  --limit 500
```

输出文件：

```text
results/memit_metrics.json
```

说明：

- 脚本会记录 `elapsed_seconds` 和 `peak_memory_gb`。
- 当前 MEMIT 配置使用 `data/zsre_500.json` 本地数据估计 covariance statistics，避免运行时访问在线 Wikipedia 数据集。

本次实验中 MEMIT 汇总结果：

| 方法 | 数据规模 | ES | PS | NS | 耗时 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| MEMIT | 500 | 28.62% | 26.95% | 20.00% | 571.27s | 4.72GB |

## 7. Task 4: 综合评估 ES / PS / NS

目的：将 ROME 与 MEMIT 的结果统一汇总为 CSV 表格。

运行命令：

```bash
python evaluate.py \
  --inputs results/rome_metrics.json results/memit_metrics.json \
  --out results/final_metrics.csv
```

输出文件：

```text
results/final_metrics.csv
```

指标说明：

| 课程指标 | 英文名 | 含义 | EasyEdit 字段 |
|---|---|---|---|
| ES | Efficacy Score | 直接编辑 prompt 是否输出目标答案 | `post.rewrite_acc` |
| PS | Paraphrase Score / Generalization | 同义改写 prompt 是否输出目标答案 | `post.rephrase_acc` |
| NS | Neighborhood Score / Locality | 无关事实是否保持不变 | `post.locality` |

本次实验最终汇总：

| 方法 | 数据规模 | ES | PS | NS | 耗时 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| ROME | 10 | 96.00% | 68.67% | 58.33% | - | - |
| MEMIT | 500 | 28.62% | 26.95% | 20.00% | 571.27s | 4.72GB |

## 8. Bonus: 跨语种泛化测试

目的：用英文事实进行 ROME 编辑，再用中文问题测试模型是否能输出目标答案或常见中文译名。

先跑 1 条测试：

```bash
python bonus_cross_lingual.py \
  --data data/custom_10.json \
  --hparams hparams/ROME/qwen2.5-0.5b.yaml \
  --out results/bonus_cross_lingual_test1.json \
  --csv-out results/bonus_cross_lingual_test1.csv \
  --limit 1
```

正式运行 10 条：

```bash
python bonus_cross_lingual.py \
  --data data/custom_10.json \
  --hparams hparams/ROME/qwen2.5-0.5b.yaml \
  --out results/bonus_cross_lingual.json \
  --csv-out results/bonus_cross_lingual.csv
```

本次实验结果：

| 指标 | 结果 |
|---|---:|
| 样本数 | 10 |
| 编辑前中文命中率 | 10.00% |
| 编辑后中文命中率 | 30.00% |
| 新增命中率 | 20.00% |

## 9. 结果文件说明

| 文件 | 说明 |
|---|---|
| `results/baseline_custom.json` | Task 1 原始模型输出 |
| `results/rome_metrics.json` | Task 2 ROME 每条样本指标 |
| `results/memit_metrics.json` | Task 3 MEMIT 500 条批量编辑指标、耗时和显存 |
| `results/final_metrics.csv` | Task 4 ES / PS / NS 汇总表 |
| `results/bonus_cross_lingual.json` | Bonus 跨语种泛化详细结果 |
| `results/bonus_cross_lingual.csv` | Bonus 跨语种结果表格 |

## 10. 实验报告

实验报告位于：

```text
reports/
```

