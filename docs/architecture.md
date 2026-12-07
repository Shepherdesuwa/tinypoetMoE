# tinypoetMoE：网络、Tokenizer、数据与训练参数

此文件保留网络、词表和最初设计的技术细节。正式训练配置和操作见项目 README。 [正式路线](../README.md)

> **v1.2｜网络、Tokenizer、数据、训练参数 + Fixed Expert 实现。** 目标：从零预训练一个中文古典诗、词、曲生成 GPT，使用现成 Tokenizer，但**不使用现成语言模型权重**。

## 1. 网络结构

### 1.1 结构总览

```text
文本 → Tokenizer → input_ids [B,T]
    → Token Embedding [V,512]
    → Block 1: RMSNorm → Attention → 残差 → RMSNorm → Dense FFN → 残差
    → Block 2: RMSNorm → Attention → 残差 → RMSNorm → 3-Expert MoE → 残差
    → Block 3: Attention + Dense FFN
    → Block 4: Attention + 3-Expert MoE
    → Block 5: Attention + Dense FFN
    → Block 6: Attention + 3-Expert MoE
    → Block 7: Attention + Dense FFN
    → Block 8: Attention + 3-Expert MoE
    → Final RMSNorm
    → LM Head（与 Embedding 权重共享）
    → logits [B,T,V] → 下一个 Token
```

> 所有 8 层均串行执行，每层都运行 Attention。**MoE 只替换第 2、4、6、8 层的 FFN，不替换 Attention。** 每个 MoE 层有独立的 Router 和 3 个独立的 FFN；整机共 **4 个 Router、12 个 Expert FFN**。

### 1.2 网络维度

| 参数 | 取值 |
|---|---|
| 架构 | Decoder-only Causal Transformer |
| 层数 `n_layer` | **8** |
| 隐藏维度 `d_model` | **512** |
| 注意力头数 `n_head` | **8** |
| 每头维度 `head_dim` | **64** |
| Attention | 普通多头自注意力（MHA），Q/K/V 均为 8 头 |
| 位置编码 | RoPE，`theta=10000`，作用于 Q/K 的全部 64 维 |
| Norm | Pre-RMSNorm，`eps=1e-6`，每块 2 个，末尾 1 个 |
| FFN | SwiGLU，`512 → 1536 → 512` |
| Dense FFN 层 | 1、3、5、7 |
| MoE 层 | 2、4、6、8 |
| 每 MoE 层专家数 | **3** |
| Router | 无 Bias 的 `Linear(512,3)` |
| 路由策略 | 主配置：Token-level Top-1 学习式 Router；固定路由见第 1.5 节 |
| 单专家 FFN | 与 Dense FFN 同规格：SwiGLU 512→1536→512 |
| 最大上下文 | **512 Tokens**（先用 256 训练） |
| Linear Bias | **关闭** |
| Dropout | 初始 0.0；验证集过拟合时尝试 0.1 |
| 输出 | `Linear(512,V)`，权重与输入 Embedding 共享 |

### 1.3 Attention、FFN、MoE 具体计算

**Attention（每一层都有）：**

- `Wq/Wk/Wv/Wo`: 四个 `512 × 512` 投影矩阵，不使用 Bias。
- 对 `[B,T,512]` 投影并拆头后得到 Q/K/V：`[B,8,T,64]`。
- Q/K 应用 RoPE，再用 **Causal Mask** 调用 PyTorch SDPA；拼接并经 `Wo` 输出 `[B,T,512]`。
- 单层 Attention 参数：`4 × 512² = 1,048,576`。

**Dense SwiGLU FFN（第 1/3/5/7 层）：**

```text
up   = Linear(512,1536)(x)
gate = SiLU(Linear(512,1536)(x))
y    = Linear(1536,512)(up * gate)
```

每个 FFN 参数：`3 × 512 × 1536 = 2,359,296`。

**MoE FFN（第 2/4/6/8 层）：**

```text
Router:  x [B,T,512] → scores [B,T,3] → softmax → Top-1 expert_id
Expert:  将选中该专家的 Token 分组，交给对应 SwiGLU FFN
Output:  用选中专家的 softmax 门控概率加权输出，恢复原 Token 顺序
```

- 每层 3 个 FFN，**每 Token 只运行其中 1 个**；不是运行全部 3 个再丢弃输出。
- 每层 Router 1536 个权重参数。
- Router 的硬 Top-1 选择 `argmax` 不可导；保留可微的门控权重，并使用负载均衡辅助损失。训练时记录各层每个专家收到的 Token 比例。
- **三个 Expert 起初没有固定的“诗/词/曲”身份**。本方案主模型采用学习式路由，不强制一一对应；如果要固定分工，属于另一个模型配置。

**Transformer Block 残差公式：**

```text
a = x + Attention(RMSNorm1(x))
y = a + (DenseFFN 或 MoEFFN)(RMSNorm2(a))
```

### 1.4 Embedding / LM Head / 参数量

- `Embedding(vocab_size=V, embedding_dim=512)`：**随机初始化**，不复用 UER 模型的 Embedding。
- 输出 LM Head 使用同一个参数矩阵：`lm_head.weight = token_embedding.weight`（Weight Tying）。
- 不使用额外可训练位置 Embedding。
- 具体参数以 `V = len(tokenizer)` 为准，**不要手动写死词表长度**。

| 组件 | 参数数量 |
|---|---:|
| Token Embedding（同时作为 LM Head） | `512V` |
| 8 层 Attention | 8,388,608 |
| 4 个 Dense FFN | 9,437,184 |
| 12 个 Expert FFN | 28,311,552 |
| 4 个 Router | 6,144 |
| 17 个 RMSNorm | 8,704 |
| **总参数量** | **`46,152,192 + 512V`** |
| **Top-1 激活参数量（近似）** | **`27,277,824 + 512V`** |

例如：**仅当**基础词表实际为 22,557 且新增 9 个 Token（`V=22,566`）时，模型约 **57.71M 总参数 / 38.83M 激活参数**。真实数量以本地运行结果为准。

### 1.5 Fixed Expert MoE：诗 / 词 / 曲固定路由的实现（可直接写代码）

这是**可选的固定路由版本**，与上面「Router 自动学习」的版本并列，不要同时启用。选用 Fixed Expert 时，**不需要 Router、Softmax、Top-K 或负载均衡损失**。路由由数据标注直接决定：

| `genre_id` | 体裁 | 使用的专家（每个 MoE 层内） |
|---:|---|---|
| `0` | 诗（`shi`） | `Expert 0` |
| `1` | 词（`ci`） | `Expert 1` |
| `2` | 曲（`qu`） | `Expert 2` |

第 2、4、6、8 层都各自有 3 个 **独立的 SwiGLU FFN**。例如一首词经过第 2 层的词专家，再经过第 4 层的**另一个**词专家，以此类推。Attention、Embedding、第 1/3/5/7 层 Dense FFN 等仍由全部文体共享。

**PyTorch 核心实现：**

```python
import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    def __init__(self, d_model=512, d_ff=1536):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class FixedExpertMoE(nn.Module):
    """按已知诗/词/曲标签路由；输入/输出均为 [B,T,D]。"""
    def __init__(self, d_model=512, d_ff=1536):
        super().__init__()
        self.experts = nn.ModuleList([
            SwiGLU(d_model, d_ff) for _ in range(3)
        ])

    def forward(self, x, genre_ids):
        # genre_ids: [B] 表示每个样本一种体裁；
        # 或 [B,T] 表示每个 Token 的体裁（适用于混合打包）。
        # 0=诗，1=词，2=曲，-1=Padding（跳过专家）。
        B, T, D = x.shape
        if genre_ids.ndim == 1:
            if genre_ids.shape[0] != B:
                raise ValueError("genre_ids must have shape [B]")
            genre_ids = genre_ids[:, None].expand(B, T)
        if genre_ids.shape != (B, T):
            raise ValueError("genre_ids must have shape [B] or [B,T]")

        genre = genre_ids.reshape(-1).to(device=x.device, dtype=torch.long)
        if torch.any((genre < -1) | (genre > 2)):
            raise ValueError("genre_ids must be -1, 0, 1, or 2")

        flat = x.reshape(B * T, D)
        out = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            token_idx = torch.nonzero(genre == expert_id, as_tuple=True)[0]
            if token_idx.numel() == 0:
                continue
            expert_input = flat.index_select(0, token_idx)
            expert_output = expert(expert_input)
            out.index_copy_(0, token_idx, expert_output)

        return out.reshape(B, T, D)
```

**插入 Transformer Block：**在之前网络的 2、4、6、8 层，用 `FixedExpertMoE` 替换普通 FFN。下面只展示关键接口，`CausalSelfAttention` 仍使用第 1.3 节的实现。

```python
# 初始化 Block 时（layer_id 从 1 开始）
self.is_moe = layer_id in (2, 4, 6, 8)
self.ffn = (FixedExpertMoE(512, 1536) if self.is_moe
            else SwiGLU(512, 1536))

# Block.forward(x, genre_ids) 内；attn / norm 已按前文初始化
x = x + self.attn(self.norm1(x))
h = self.norm2(x)
x = x + (self.ffn(h, genre_ids) if self.is_moe else self.ffn(h))
return x
```

**训练时如何传标签：**路由标签是 Dataset 的元数据，不是 Tokenizer 的 Token ID。模型接口需统一为 `model(input_ids, genre_ids, labels=...)`，并将 `genre_ids` 传入全部 8 个 Block（只有 MoE Block 会用到）。

```python
GENRE_TO_ID = {"shi": 0, "ci": 1, "qu": 2}

# 不混合打包时：一个 batch 中有 3 首不同体裁的作品
batch_genres = ["shi", "ci", "qu"]
genre_ids = torch.tensor(
    [GENRE_TO_ID[g] for g in batch_genres],
    dtype=torch.long,
    device=input_ids.device,
)  # [B]，此处 [3]

outputs = model(input_ids=input_ids, genre_ids=genre_ids, labels=labels)
loss = outputs.loss
loss.backward()
```

- **预训练**：JSONL 已有 `genre` 字段，直接转换成 `genre_ids`；所有样本共用同一个 GPT，只有专家 FFN 按体裁分开更新。某个 batch 没有曲数据时，该 batch 不更新曲专家，但共享层仍更新。
- **SFT**：继续使用相同的固定映射。指令如“按《如梦令》填词”，训练记录应标注 `genre=ci`，推理时传 `genre_id=1`；不能仅靠文字里的 `<CI>` 自动选择专家，除非程序显式解析后形成路由标签。
- **Sequence Packing**：第一版建议**同一条样本只打包同一文体**，使用 `[B]` 标签最简单。如果一个序列里混装了诗和词，必须按 Token 建立与 `input_ids` 对齐的 `[B,T]` `genre_ids`；另外需正确处理作品边界的 Attention Mask，避免无意跨作品读取上下文。Padding 可标为 `-1`，其 Loss 仍设为 `-100`。
- **Loss**：`loss = cross_entropy(...)`；固定路由**不需要** `router_balance_loss` 或 `genre_router_loss`，因为不存在可训练 Router。
- **推理**：用户选“诗 / 词 / 曲”，程序设置一次 `genre_id`，后续每一步自回归生成都沿用这个标签。

**对应网络规模：**取消 4 个可学习 Router（共 6,144 参数），其余与第 1.4 节相同：

- 总参数：`46,146,048 + 512V`（`V=len(tokenizer)`）。
- 每 Token 激活参数：`27,271,680 + 512V`（忽略计数上的路由开销）。
- 若 `V=22566`，分别约 **57.70M 总参数、38.83M 激活参数**。

**正确性测试：**输入 `genre_ids=[1,1]`，执行一次反向传播后，应只有每个 MoE 层的 `experts[1]` 获得该 batch 的 FFN 梯度，`experts[0]`、`experts[2]` 的梯度为 `None`（前提是本轮前已 `zero_grad(set_to_none=True)`）。这能确认没有悄悄计算全部专家。

> 建议实现顺序：先跑通 Fixed Expert（简单、可控），再加入 Learned Router 做可选版本。二者使用相同的 Tokenizer、数据划分、共享层和专家规模，方便以后比较。

---

## 2. Tokenizer：直接用现成的

**选用：** `uer/gpt2-chinese-poem` 的 `BertTokenizer`。它负责文本切词和 Token ID；我们**不加载** `GPT2LMHeadModel.from_pretrained(...)`，模型所有可训练权重均随机初始化。

```python
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained(
    "uer/gpt2-chinese-poem", do_lower_case=False
)

ADDED = [
    "<SHI>", "<CI>", "<QU>",  # 诗 / 词 / 曲
    "<TITLE>", "<TUNE>",     # 标题 / 词牌或曲牌
    "<BODY>", "<EOT>",       # 正文 / 一条作品结束
    "<TASK>", "<ANSWER>",    # SFT 任务 / 回答
]
tokenizer.add_special_tokens({"additional_special_tokens": ADDED})
V = len(tokenizer)
print("vocab size:", V)
print(tokenizer.tokenize("如梦令·常记溪亭日暮"))
print(tokenizer.encode("春眠不觉晓", add_special_tokens=False))
tokenizer.save_pretrained("artifacts/tokenizer")
```

**这些标记只表示数据结构，不是独立模型，也不是额外专家：**

| 标记 | 读法 |
|---|---|
| `<SHI>` / `<CI>` / `<QU>` | 后面是一首诗 / 词 / 曲 |
| `<TITLE>` | 后面是作品标题 |
| `<TUNE>` | 后面是词牌/曲牌名，例如“如梦令”；**词牌名本身不是特殊 Token** |
| `<BODY>` | 从这里开始是作品正文 |
| `<EOT>` | 本条记录结束，推理时可作为停止标记 |
| `<TASK>` / `<ANSWER>` | SFT 阶段用于分隔创作要求和输出 |

- 基础词表已有 `[CLS]`、`[PAD]`、`[UNK]` 等。用 `[CLS]` 作为每条记录开头；编码时 `add_special_tokens=False`，避免 BERT 自动加多余标记。
- 保留原本的中文标点 `，。！？` 表示停顿；第一版不另加 `<NL>`，诗句边界主要依靠标点。
- 先测试**诗、词、曲各自的 `[UNK]` 比例**和重要生僻字的 Encode→Decode 结果。若丢字明显，不能直接训练，应扩词表或更换适合的字符级 Tokenizer。
- Tokenizer **只在预训练前注册一次特殊 Token**，SFT 不再修改词表。

---

## 3. 训练数据怎么准备

### 3.1 语料来源与数据字段

- 唐诗、宋诗、宋词：优先用 [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) 的结构化数据。
- 元曲：单独选取**明确标注为元曲/散曲**的可靠语料；不要把“元代诗歌”全部算成元曲。核对原始来源、格式和授权。
- 第一版主训练集仅混合**诗 / 词 / 曲**；不必额外加入海量现代中文文本。

统一为 JSONL，每行一首作品：

```json
{"genre":"ci","title":"如梦令·常记溪亭日暮","tune":"如梦令","form":null,"body":"常记溪亭日暮，沉醉不知归路。兴尽晚回舟，误入藕花深处。争渡，争渡，惊起一滩鸥鹭。","source":"source_file.json"}
```

字段：`genre ∈ {shi,ci,qu}`；`form` 用于五言绝句、七言律诗等；`tune` 用于词牌和曲牌。没有确证的元数据留空，不要编造。

### 3.2 清洗、去重、划分

1. 去 HTML、注释、乱码、重复空格；保留必要标点。统一简繁及标点规则，保存原文副本。
2. 同一首作品去重；标点不同、简繁不同或异文相近的作品要尽量归到同一组。
3. **先按作品组划分**：训练集 90%、验证集 5%、测试集 5%；保持三种文体大致分层。
4. 任何测试集原作都不得出现在预训练或 SFT 中；同时统计每类作品数、Token 数、主要词牌样本数和 `[UNK]` 比例。
5. 采样按 **Token 数** 而不是按作品条数控制。初始建议诗:词:曲 = **50:30:20**；曲类数据不够时谨慎过采样并关注过拟合。

### 3.3 Pretraining 文本格式

```text
[CLS]<SHI>体裁：五言绝句<TITLE>静夜思<BODY>床前明月光，疑是地上霜。举头望明月，低头思故乡。<EOT>
[CLS]<CI><TUNE>如梦令<TITLE>常记溪亭日暮<BODY>常记溪亭日暮，沉醉不知归路。兴尽晚回舟，误入藕花深处。争渡，争渡，惊起一滩鸥鹭。<EOT>
[CLS]<QU><TUNE>天净沙<TITLE>秋思<BODY>枯藤老树昏鸦，小桥流水人家，古道西风瘦马。夕阳西下，断肠人在天涯。<EOT>
```

- 所有文字使用**同一个 Tokenizer** 编码。`input_ids = ids[:-1]`、`labels = ids[1:]`，执行标准 Next Token Prediction；实际可使用同长度输入/目标张量在模型内移位。
- 用 `<EOT>` 结束每条；较短作品可以 Sequence Packing 到 256 Tokens，不能跨 Train/Val/Test 拼接。Padding 的 Label 设为 `-100`。
- 训练时不单独按体裁训练三个模型：**所有数据共同更新共享层，路由专家由每层 Router 选择**。

### 3.4 SFT 文本格式

```text
[CLS]<TASK>写一首五言绝句。<ANSWER>床前明月光，疑是地上霜。举头望明月，低头思故乡。<EOT>
[CLS]<TASK>按《如梦令》词牌填词。<ANSWER>常记溪亭日暮，沉醉不知归路。兴尽晚回舟，误入藕花深处。争渡，争渡，惊起一滩鸥鹭。<EOT>
```

- 每个回答从**对应预训练语料的真实作品**构造；输入的体裁、词牌必须有可靠标注。
- 如果要加“以秋夜为主题”等任务，必须有可信主题标签；不要直接把标题自动当成主题。
- SFT 只在 `<ANSWER>` 后的正文及 `<EOT>` 上计算 Cross Entropy；Prompt 部分 Label 设 `-100`。
- SFT 从预训练模型 Checkpoint 继续，**Tokenizer、Embedding 维度、网络层数全部不变**。

---

## 4. 训练超参数

### 4.1 Pretraining

| 超参数 | 初始值 |
|---|---|
| 初始化 | **全部模型权重从零随机初始化** |
| Optimizer | AdamW |
| Learning Rate | `3e-4` |
| AdamW Betas | `(0.9, 0.95)` |
| AdamW Epsilon | `1e-8` |
| Weight Decay | `0.1`；Norm / Bias 不衰减 |
| LR Schedule | 2% Warmup + Cosine Decay |
| Minimum LR | `3e-5` |
| Gradient Clip | `1.0` |
| Precision | 优先 BF16；不支持时 FP16 + GradScaler |
| Context Length | **先 256**，显存允许再设 512 |
| Micro Batch Size | **4**，OOM 则降到 2 或 1 |
| Gradient Accumulation | **16**（配合 Batch=4）；有效 16,384 Tokens/Step（无 Padding 时） |
| Attention 实现 | PyTorch `scaled_dot_product_attention` |
| MoE Top-K | `1` |
| Router Balance Loss 系数 | `0.01`（初始值） |
| 文体监督 Router Loss | `0`，第一版先不使用 |
| Dropout | 初始 `0.0`，过拟合时尝试 `0.1` |
| 初次训练预算 | 先 5M–10M Tokens 检查，再尝试 50M Tokens；按验证集决定是否延长 |
| 保存 | `last` + `best_val`，同时保存模型配置和 Tokenizer |

### 4.2 Post-training（SFT）

| 超参数 | 初始值 |
|---|---|
| 初始化 | 加载最佳 Pretraining Checkpoint |
| 更新范围 | 所有 Embedding、Attention、Dense FFN、Experts、Router |
| Learning Rate | `5e-5` |
| Epoch | 先 **2–5**，按验证集早停 |
| Optimizer | AdamW |
| Context Length | 256–512；不能把长词作截掉结尾而不报告 |
| Loss | 仅 Answer 区域的 Next Token Cross Entropy + 小权重 Balance Loss |
| Tokenizer | **与预训练完全一致** |
| Batch/Accumulation | 从预训练可运行设置起步，按显存调整 |

### 4.3 首次运行检查

- `len(tokenizer)` 是否与 Embedding / LM Head 输出维度一致；`[UNK]` 是否可接受。
- 输入 `[B,T]` → 隐状态 `[B,T,512]` → Logits `[B,T,V]`。
- Causal Attention 不看未来 Token；Embedding 与 LM Head **确实共享**权重。
- 每个 MoE 层每 Token 只选 1 个专家；选中专家与 Router 均有梯度，路由负载不长期塌缩。
- 先尝试在 **100 条作品上过拟合**，确认 Loss 能下降，再启动正式训练。
- RTX 4070 Laptop 8GB 优先使用 SDPA + 混合精度；显存不足时先降 Micro Batch 和序列长度，再考虑 Gradient Checkpointing。

> **第一版到此为止：**Fixed Expert 与 Learned Router 二选一；网络架构固定、Tokenizer 固定、数据清洗与标注、Pretraining 和 SFT 参数齐全；不加入 RL、外部词谱检索、复杂多任务评估系统或额外工程模块。
