# 推理时注入 check / verify（2027-01-01 建立）

这是一个独立于 OPD 的新项目。本文件给新会话提供全部背景：动机、已有证据、相关工作、实验规划和环境约束。
目前只有分析，没有做过任何干预实验，也没有写干预代码。

## 一句话

在小模型（先用 Qwen3-1.7B）做数学推理时，通过推理阶段的干预提高 check / verify 的出现次数，
看准确率能否随次数提高，作为一种 test-time scaling 方法。暂不训练，暂不考虑最大长度限制。

## 动机从哪里来

在 OPD 项目里观察到：蒸馏训练中学生的回答长度先暴涨后回落，反思类词汇随之先增后减。
由此想到反思类词汇与准确率的关系，并做了两轮分析。

### 第一轮（小样本，结论已被第二轮修正）

Bernoulli 蒸馏（seed 5678）的 step 0 / 39 / 199，AIME24，每个 120 条回答。
做对的回答里 wait 的密度约为做错的 2 倍，check/verify 约 1.4–1.9 倍。
文件：`results/bernoulli_s5678_text_analysis.json`，脚本 `analysis/analyze_length_dynamics.py`。

**这个 wait 的结论是假象**，来自题目难度混杂、截断回答和样本量太小，见第二轮。

### 第二轮（同题内比较，任务 7736560）

- 数据：Qwen3-1.7B 学生、Qwen3-4B 老师设置下 12 个蒸馏模型，AIME24 / AIME25 / HMMT25 / AMC23，
  每题 32 条，共 39,680 条回答、130 道题。
- 只在"同一个模型、同一道题"内部比较做对和做错的回答。
- 排除被长度上限截断的 4,081 条和陷入循环的 29 条，剩 35,570 条。
- 指标是每 1,000 token 的出现次数；置信区间按题目重采样。

同题内，做对减做错的密度差（517 个"模型 × 题目"组合）：

| 词类 | 做对 | 做错 | 差值（95% 区间） | 做对更高的组合占比 |
|---|---:|---:|---|---:|
| wait | 1.99 | 2.04 | −0.05（−0.17 到 +0.06） | 50% |
| check / verify | 0.80 | 0.67 | +0.13（+0.07 到 +0.18） | 65% |
| 自我否定（actually、mistake/wrong、let me re-） | 0.53 | 0.65 | −0.12（−0.19 到 −0.07） | 38% |
| 换方法（alternatively、let me try 等） | 0.24 | 0.38 | −0.14（−0.19 到 −0.10） | 28% |
| but | 5.63 | 6.57 | −0.93（−1.25 到 −0.60） | 32% |
| therefore / thus / hence | 0.31 | 0.33 | −0.02（−0.05 到 +0.01） | 47% |

各词类同时进入回归（题目固定效应，控制回答长度）；系数是密度升高一个标准差时准确率变化的百分点：

| 词类 | 系数 | 95% 区间 |
|---|---:|---|
| check / verify | +3.0 | +1.7 到 +4.3 |
| wait | +3.1 | +1.9 到 +4.4 |
| 自我否定 | +0.1 | −1.2 到 +1.4 |
| 换方法 | −4.6 | −5.8 到 −3.4 |
| but | −4.1 | −6.1 到 −2.4 |
| 回答长度（对数） | −4.6 | −6.6 到 −2.5 |

按同题内密度分低、中、高三档的准确率：

| 词类 | 低 | 中 | 高 |
|---|---:|---:|---:|
| check / verify | 51.0% | 59.0% | 58.5% |
| wait | 55.6% | 58.0% | 54.7% |
| 换方法 | 56.0% | 63.1% | 44.2% |

读法：

- check/verify 是唯一稳健的正信号，4 个 benchmark、12 个模型全部同号；但区分力弱（AUC 0.574）。
- check/verify 的关系是饱和的：几乎不检查的回答更差，中等以上再多没有额外好处。
- wait 不稳定：直接比较没有差别，分模型方向不一致（两个 Bernoulli 模型为正，Hybrid、SuRe、PowerOPD 为负）。
- "换方法"类词是最强的负信号；自我否定类的负相关在控制长度后消失。

限制：

- 只是相关性。模型可能是"有把握时才有效检查"，而不是"检查让它做对"。
- 原想只统计"给出答案之前"的文本，但 `\boxed` 出现在回答的 98–99% 处，这个切分等于全文，没起到作用。
- 短语靠正则匹配，不区分语境（"check" 也匹配 "checking cases"）。
- 分析对象都是蒸馏后的学生，不含基础 Qwen3-1.7B，也不含 Vanilla OPD（没有每题 32 条的留存）。

完整输出：`results/phrase_accuracy_main_setting.json`（含分 benchmark、分模型结果）；日志 `logs/phrase-accuracy-7736560.log`。

### 基础模型的参考数

基础 Qwen3-1.7B 在 AIME24 上（每题 4 条）：准确率约 12.5–14.2%，平均长度约 4,900–5,100 token，
截断率 5.8%，每条回答约 3.4 次 check/verify、0.7 次 wait。提升空间最大，所以先在它上面做。

## 相关工作（2027-01-01 检索，只读了摘要，没有通读原文）

| 工作 | 做法 | 关系 |
|---|---|---|
| s1: Simple test-time scaling（arXiv 2501.19393） | 模型想结束时追加 "Wait" | 只在结尾加，词是 wait |
| It's Not That Simple（arXiv 2507.14419） | 认为 s1 的提升主要来自限制最大长度 | 质疑 |
| Does Thinking More Always Help?（arXiv 2506.04210） | 延长思考先升后降，建议并行采样 | 质疑；等预算对照的来源 |
| AlphaOne（arXiv 2505.24863） | 思考前段按计划随机插入 "wait"，后段禁止 | 最接近；词是 wait，不控制次数 |
| Learning a Continue-Thinking Token（arXiv 2506.11274） | 训练专用 token 代替 Wait | 训练版本 |
| NoWait（arXiv 2506.08343） | 压制 Wait、Hmm、Alternatively | 反方向 |
| ReflCtrl（arXiv 2512.13979）、Reflection Steering（arXiv 2608.25542） | 在激活空间减弱"反思方向" | 反方向 |
| Self-Verification Dilemma（arXiv 2602.03485） | 85–95% 的自我验证只是确认原答案 | 会被用来质疑"多验证有用" |
| Incentivizing LLMs to Self-Verify（NeurIPS 2025）、FABSVer（arXiv 2605.28389） | 训练模型在答案后验证 | 训练版本 |
| Steering with a Single Token（arXiv 2612.45557） | 单 token logit 偏置改变解题策略 | 方法相同，目标不同 |
| On the Self-Verification Limitations of LLMs（arXiv 2402.08115） | 自我验证不可靠 | 质疑 |

没有找到的组合：把 check 和 verify 分开、按 1–20 次做剂量曲线、在小模型上做。
新意中等，需要靠"哪种反思词有用、加多少次饱和"这个更细的结论立住。

## 实验规划

### 两种干预

- **方法 A：logit 偏置。** 生成全程给 check 或 verify 的 token 加固定偏置，3 个强度。
  次数不可控，偏置大了可能出现无意义重复。推理服务是否支持 logit 偏置参数，**尚未确认**。
- **方法 B：强制注入（主方法）。** 每生成固定数量的 token，在下一个换行处插入一句话，再让模型接着写，共 N 次。
  - 注入句：`Let me check this step.` 与 `Let me verify this step.` 分开做。
  - 次数 N：1、2、4、8、16（用户提到的范围是 1–20）。
  - 间隔：先固定 1,000 token；回答提前结束就少插，实际插入次数如实记录。
  - 变体：只在模型即将写出最终答案前插入一次（对应 s1 的位置）。

### 对照

1. 不干预，但用同一套分段生成流程，确认能复现已有准确率。
2. 中性句（如 `Let me continue.`），同位置同次数，区分"验证"与"被打断"。
3. `Wait`，同位置同次数，对应 s1 和 AlphaOne。

### 模型和数据

- 第一阶段：基础 Qwen3-1.7B，AIME24 加 AMC23，每题 8 条。
- 第二阶段：第一阶段最好的 2–3 个配置，四个 benchmark 每题 32 条。
- 用户决定：本项目**先不考虑 Bernoulli 等蒸馏学生**。

### 指标

- 准确率、平均长度、截断率。
- 干预后 check/verify 的实际密度。
- 每次注入前后答案是否改变，改对还是改错。
- 准确率对总 token 数的曲线（之后与等预算的多次采样比较）。

### 判断标准

- 继续：check 或 verify 注入比中性句对照高 3 个百分点以上，并在第二阶段保持。
- 放弃：与中性句没有差别，或只和 Wait 一样。

### 已知的困难

- 第一阶段每个配置 560 条回答，准确率误差约 3 个百分点，而相关性分析估计的效应上限也约 3 个百分点。
  第一阶段只能筛掉明显无效或有害的配置。
- 相关性是饱和的，预期收益集中在 N 较小的一端。
- 成本没有实测。粗估第一阶段约 30 个配置、1.7 万条回答，4 张 GPU 几个小时。

## 评测设置（沿用 OPD 项目，便于对比）

- 采样：temperature 0.7，top-p 0.8，top-k 20；OPD 评测的最大生成长度是 32,768。
- 提示格式：Qwen3 对话模板，关闭思考（助手段以空的 `<think>\n\n</think>` 开头），推理过程写在正文里。
- 数据：`data/` 下是五个 benchmark 的副本（AIME24 30 题、AIME25 30 题、HMMT25 30 题、AMC23 40 题、MATH500 500 题）。
- 判分：OPD 项目用的是 Slime 评测流程里的数学判分，新脚本应复用同一个判分函数，具体位置需要在
  `opsa/slime-upstream` 里查。

## 环境和资源

- 集群：Arrhenius，GH200（aarch64）计算节点；登录节点是另一种架构。
- **登录节点不要**激活 `opsa-slime`、导入研究用的 Python 库、运行 pytest、安装或编译软件。
  语法检查可以用系统自带的 `python3 -m py_compile`。
- 计算任务走 Slurm：账户 `ehpc-reg-2026r01-278-gpu`，分区 `gpu`，必须申请 GPU。
  例：`sbatch -A ehpc-reg-2026r01-278-gpu -p gpu --gpus=1 --cpus-per-task=16 --time=02:00:00 <脚本>`。
- Python 环境：`source ~/miniconda3/etc/profile.d/conda.sh && conda activate opsa-slime`
  （含 PyTorch、SGLang、transformers、scipy、pandas、huggingface_hub）。
- 推理服务：`opsa/sglang`（打过补丁，不要重置）。GH200 上必须用 `--sglang-attention-backend triton`。
- 计算节点可以访问外网；Hugging Face 的写入令牌已保存在本机。
- 更完整的集群约束见 `opsa/AGENTS.md`。

### 需要先准备的东西

- **基础模型本地已删除**，需要重新下载公开的 `Qwen/Qwen3-1.7B`（约 3.8 GB）。
  `opsa/models/` 下只剩训练框架格式的 `Qwen3-1.7B_torch_dist`，推理服务不能直接用。
- 第二轮分析拉回的 20 个评测文件在 `opsa/results/` 下，占 7.8 GB；Hugging Face 私有数据集仓库
  `opd-eval-rollouts` 里有副本，本地这份可以删。

### 磁盘

项目盘整体在 1000 GB 的软配额线附近，文件数超过 100 万的软配额。新实验尽量少留大文件。

## 本目录的内容

```text
verify-injection/
├── README.md
├── analysis/
│   ├── analyze_phrase_accuracy.py       # 第二轮：同题内比较、固定效应回归、三档准确率
│   ├── download_results_from_hf.py      # 从私有数据集仓库拉回指定评测文件
│   ├── run-analyze-phrase-accuracy.sh   # 第二轮的任务脚本（下载 + 分析）
│   └── analyze_length_dynamics.py       # 第一轮脚本的副本（原件在 OPD 仓库）
├── results/
│   ├── phrase_accuracy_main_setting.json
│   └── bernoulli_s5678_text_analysis.json
├── data/                                # 五个 benchmark 的副本
└── logs/
    └── phrase-accuracy-7736560.log
```

Git 远程仓库：`duterscmy/lets-check-verify`，分支 `main`。

## 与 OPD 项目的关系

- OPD 代码仓库：`opsa/slime-upstream`，分支 `bernoulli_opd`。长度动态的分析留在那里
  （`proposal/opd-length-dynamics/`）。
- 本项目的分析文件已从 OPD 仓库移出，OPD 仓库里不再有它们。
- 本项目用到 OPD 的：评测数据、评测设置、判分函数、推理服务环境，以及 Hugging Face 上的评测回答。

## 下一步（建议顺序）

1. 重新下载 `Qwen/Qwen3-1.7B`。
2. 在 `opsa/sglang` 的代码里确认推理服务是否支持 logit 偏置，以及如何做"续写"式的分段生成。
3. 写分段生成脚本（方法 B）和判分，先用几道题做冒烟测试：不干预时能否复现基础模型约 13% 的 AIME24 准确率。
4. 提交第一阶段。
