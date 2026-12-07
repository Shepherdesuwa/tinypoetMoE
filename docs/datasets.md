# tinypoetMoE 数据目录

| 内容 | 当前目录 | 清单使用的路径 |
| --- | --- | --- |
| 原始语料、谱表和押韵资料 | [raw/](../data/datasets/raw/) | 原路径 |
| 混合预训练分片、书目和清单 | [pretraining/packed/](../data/datasets/pretraining/packed/) | `data/datasets/mixed_prepared/` |
| 预训练前整理的诗词曲及排除记录 | [pretraining/verse/](../data/datasets/pretraining/verse/) | `data/datasets/verse_prepared/` |
| tinypoetMoE 的训练、验证、测试和格律 | [sft/luna_v1/](../data/datasets/sft/luna_v1/) | `data/datasets/sft_psi_18k/` |
| tinypoetMoE 数据构建使用的格律种子和查重语料 | [references/37k-meter-seed/](../data/datasets/references/37k-meter-seed/) | `data/datasets/sft_diverse_37k/` |

清单使用的旧路径通过相对符号链接指向当前目录。构建记录固定了原始来源、样本划分和哈希。tinypoetMoE 构建时会读取 37k 种子中的谱表和三份分片，分别用于确定格律和检查近重复。 [韵谱资料](../outputs/sft-mixed-36k-work/references/) · [tinypoetMoE 正式生成回执](../outputs/sft-psi-18k-data/6a26254560a5df27/) · [tinypoetMoE 数据清单](../data/datasets/sft/luna_v1/manifest.json)
