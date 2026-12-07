# tinypoetMoE

输入创作要求和完整格律模板，生成构思与诗、词、曲正文。发布权重取自以 GPT-6 Luna 为教师的 SFT 第 8 轮。模型从零预训练，使用固定版本的 UER 词表。 [发布记录](outputs/sft-psi-18k/可用版本一.md) · [网络设计](docs/architecture.md)

每道题的原始答案和格律通过率都在 [tinypoetMoE 的 150 题测评](docs/tinypoetMoE-生成测评.md)。

## 恢复完整项目

从 [GitHub Release](../../releases/tag/tinypoetMoE-full) 下载全部附件。数据包包含本次训练使用的原始语料、预训练分片、SFT 数据及格律资料。运行包包含三份保留权重、配套分词器和实验记录。

在克隆的仓库根目录运行以下命令，将 `/path/to/downloads` 换成附件下载目录。

```bash
downloads=/path/to/downloads
(cd "$downloads" && sha256sum -c SHA256SUMS)
cat "$downloads"/tinypoet-data.tar.gz.part-* | tar -xzf -
cat "$downloads"/tinypoet-runs.tar.gz.part-* | tar -xzf -
```

完整解包后，`data/datasets/`、`artifacts/` 和 `outputs/` 会恢复到代码对应路径。归档保留了相对符号链接和检查点硬链接。依赖按 `requirements.txt` 安装。

## 直接生成

在 `作业二` 目录用 Python 3.11 安装 `requirements.txt`。本地已有发布权重和配套分词器，可以直接用 CPU 演示。

```bash
python scripts/run.py generate --device cpu \
  --checkpoint outputs/sft-psi-18k/psi/tinypoetMoE.pt \
  --task '用五言绝句写夜航闻笛，首尾呼应一个物件。' \
  --meter-template docs/examples/五言绝句.txt
```

生成结果包含 `thought` 和 `text`。发布权重保存在 `outputs/sft-psi-18k/psi/`，加载时核对同目录 `tokenizer/` 的签名。训练和生成默认使用物理 GPU 1。CPU 通过 `--device cpu` 显式选择。

## 数据准备

| 数据 | 当前用途 |
| --- | --- |
| [原始来源](data/datasets/raw/) | 固定版本的古籍、诗词曲和谱表。原包、许可和来源记录保留。 |
| [预训练数据](data/datasets/pretraining/) | `verse/` 保存清洗后的韵文，`packed/` 保存预训练的训练、验证和测试分片。 |
| [tinypoetMoE SFT 数据](data/datasets/sft/luna_v1/) | 18,000 条训练样本，验证和测试各 720 条，包含格律模板、构思和正文。 |
| [谱表来源](data/datasets/references/) | 构造格律样本使用的种子和查重语料。 |

已有冻结数据可直接训练。重建预训练语料时，用 `scripts/fetch_pretrain_sources.py` 获取固定版本的原始来源，用 `scripts/run.py tokenizer` 准备词表，复制[预训练数据配置](configs/pretraining/data.yaml)并指定新的 `output` 和 `verse_output`，再以 `scripts/run.py prepare-mixed --config <配置>` 构建。教师蒸馏数据制作由 `scripts/sft_psi.py` 和 [数据配置](configs/sft/data.yaml) 提供，历史生成的教师回执已经随运行记录保留。运行教师流程可能产生 API 费用。 [目录映射和来源](docs/datasets.md)

## 预训练

```bash
python scripts/run.py pretrain --run-name tinypoetMoE-repro
```

一条命令从零开始训练至 300M，再从该轮的 `last.pt` 延续到 500M。两段读取同一组固定分片，分别使用原学习率窗口。续训恢复优化器、采样位置和随机状态。当前正式配置使用 512 Token 上下文、BF16、微批 32 和梯度累积 4。 [统一配置](configs/pretraining/luna_v1.yaml)

输出在 `outputs/pretraining/tinypoetMoE-repro/`。用相同配置和运行名重跑，会跳过已经完成的一段并恢复未完成的一段。500M 最佳权重在 `500m/best_val.pt`。运行时可用 `python scripts/run.py watch --run outputs/pretraining/tinypoetMoE-repro/300m` 查看进度，续训期间把路径末尾换成 `500m`。历史运行的两份权重和 provenance 见下表。

## SFT

```bash
python scripts/run.py sft --run-name tinypoetMoE-repro
```

默认从历史 500M 最佳权重开始。要使用刚跑完的一键预训练结果，添加 `--init outputs/pretraining/tinypoetMoE-repro/500m/best_val.pt`。SFT 根据验证损失选择最佳权重，再在固定测试集上评估。新记录、最佳权重和学习曲线保存到 `outputs/sft/tinypoetMoE-repro/`。 [SFT 配置](configs/sft/luna_v1.yaml)

## 评估与权重

```bash
python scripts/run.py evaluate --device cpu --split test \
  --checkpoint outputs/sft-psi-18k/psi/tinypoetMoE.pt
python scripts/run.py evaluate-meter --device cpu --limit 3 \
  --checkpoint outputs/sft-psi-18k/psi/tinypoetMoE.pt \
  --output outputs/tinypoetMoE-meter-smoke.json
```

`evaluate` 报告留出集损失和困惑度。`evaluate-meter` 用冻结题目贪心生成，检查逐句字数、押韵、完整格律和重复，保存逐题正文。移除 `--limit` 可跑全部 150 道题。历史 SFT 测试损失为 1.6904。历史完整格律抽测为诗 46/50、词 41/50、曲 11/50。 [测试报告](outputs/sft-psi-18k/psi/test.json) · [生成报告](outputs/sft-psi-18k/生成抽测-各50.md)

| 保留权重 | 用途 |
| --- | --- |
| [300M `last.pt`](outputs/pretrain-mixed-300m-20261122/last.pt) | 500M 续训起点。`best_val.pt`、`tokens-300000000.pt` 是同一文件的硬链接。 |
| [500M `best_val.pt`](outputs/pretrain-mixed-500m-round2-20261122/best_val.pt) | tinypoetMoE SFT 的初始化权重。 |
| [tinypoetMoE 发布权重](outputs/sft-psi-18k/psi/tinypoetMoE.pt) | 最终生成模型，与同目录的 `best_val.pt` 是硬链接。 |

## 代码与工程验证

入口在 `scripts/`，配置在 `configs/`，预训练和 SFT 分别由 `train/pretraining.py` 和 `train/sft_workflow.py` 编排。`data/` 负责数据，`model/` 负责网络与分词器，`inference/` 和 `eval/` 分别负责生成与评估，`core/` 负责检查点和运行基础设施。预训练和 SFT 的具体来源见 [正式训练记录](docs/history/训练计划.md)。

安装 pytest 后执行 `python -m pytest -q tests`。工程用例覆盖小模型训练、断点恢复、权重来源、留出评估和 GPU 0 拒绝。
