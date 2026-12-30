# Gemma 4 Unified 的 HF 参考配置与逐 token 分歧

**状态：待确认官方参考配置** · 2026-12-30 · `google/gemma-4-12B-it` · InfiniLM 实现 `bbaf0df`，测试 `dc9a74f`

当前实现与显式视觉掩码、静态缓存的 HF 参考在 5 条媒体样例上逐 token 一致。直接调用 HF 默认动态缓存时，沐曦版 PyTorch 在首次拼接空缓存时抛出异常。只处理这个空张量兼容性问题后，默认 SDPA 有 **1/5** 条一致，指定 eager 有 **2/5** 条一致。官方采用的 HF 配置尚未公开，不能用这几组结果中的任意一组代替官方验收结论。

## 1. 怎样判定一致

在 C550 单卡上使用 BF16、batch 1 和贪心解码。设备报告 Mars X203，HPCC 3.8.2.5，PyTorch `2.10.0+mars3.8.2.2`，Transformers `5.20.2`。通过 `gemma4_eval_package` 固定文本、图像和音频输入。媒体请求先放提示词，再放媒体，最多生成 128 个 token，允许 EOS 提前停止。

逐条核对处理后的输入 ID、有效掩码、媒体张量 SHA-256，再比较去掉输入前缀后的完整生成 ID 序列，包括生成出的 EOS。另核对停止原因及解码文本。所有可比较组的输入均一致。下表只统计 3 张图和 2 段音频。

| HF 参考条件 | 图文 | 音文 | 合计 | 图像预填充时可看到同图后续位置的层 |
| --- | ---: | ---: | ---: | --- |
| 每条请求独立 StaticCache，显式视觉掩码，eager | 3/3 | 2/2 | 5/5 | 仅滑窗层 |
| HF 分配 StaticCache，eager | 0/3 | 2/2 | 2/5 | 两类层均不可见 |
| 关闭缓存，eager | 0/3 | 1/2 | 1/5 | 滑窗层和全局层 |
| 默认 DynamicCache，未做兼容处理 | 无输出 | 无输出 | 无法比较 | 首层拼接时失败 |
| DynamicCache，空缓存兼容处理，默认 SDPA | 0/3 | 1/2 | 1/5 | 滑窗层和全局层 |
| DynamicCache，空缓存兼容处理，eager | 0/3 | 2/2 | 2/5 | 滑窗层和全局层 |

两组动态缓存兼容实验的纯文本均为 20/20。此前记录的 **25/25 条、597/597 个生成 token** 组合了关闭缓存的文本参考和第一行的媒体参考。具体构建、运行命令及测试结果见[多模态交接记录](gemma4_unified_handoff.md)。

### 首个分歧位置

从第一个新生成的 token 开始计数。下表的 SDPA 和 eager 都使用动态缓存并处理了首次空张量拼接。ID 一栏为 InfiniLM → HF SDPA。

| 样例 | SDPA | eager | 首个不同 ID | 分歧示例 |
| --- | ---: | ---: | --- | --- |
| `image-001` 皮卡丘 | 21 | 21 | 1018 → 12204 | HF 在“宝可梦”后多输出破折号 |
| `image-002` 道路 | 80 | 52 | 237026 → 92662 | “背景是”与“背景中有” |
| `image-003` 化石 | 10 | 10 | 217834 → 237474 | “考古或地质发现”与“化石标本” |
| `audio-001` 中文 | 11 | 一致 | 19157 → 239504 | 转录内容不同，InfiniLM 在 125 个 token 时结束，HF SDPA 达到 128 个上限 |
| `audio-002` 英文 | 一致 | 一致 | 相同 | 均为 38 个 token |

## 2. 已定位的问题

**动态缓存首次写入失败。** HF 的 `DynamicLayer.lazy_initialization` 创建形状为 `[0]` 的空张量。首次在 `DynamicSlidingWindowLayer.update` 中执行 `torch.cat([self.keys, key_states], dim=-2)` 时，沐曦 GPU 抛出 `IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 2)`。关闭观察钩子后仍然复现。默认 SDPA 与指定 eager 都在 25 条请求的首个 token 生成前失败。

两个独立进程分别尝试了以下兼容方法，均未改写 HF 掩码或模型权重。

1. 在初次建立缓存时，将空 K/V 缓冲区变为 `[B, H, 0, D]`，保留原有拼接操作。用只读钩子确认缓存类型以及两类层的可见性。
2. 保留 HF 初始化逻辑，去掉观察钩子。仅当上述 GPU 拼接抛出相同维度异常时，在该调用中忽略一维空项，将非空项作为单元素列表交给 `torch.cat`。

两个进程的 SDPA 结果在 25 条请求上逐 token 一致，文本及停止原因也相同。两种兼容处理只用于独立诊断，未加入 InfiniLM 的运行路径。

**视觉掩码随 HF 调用方式变化。** [现有注意力实现](../csrc/models/gemma4_unified/gemma4_unified_attention.cu)只在滑窗层允许同图双向可见。[固定参考脚本](../test/models/gemma4_unified/hf_reference.py)的 `--vision-mask` 在首次预填充时显式向 HF 的 `create_masks_for_generate` 补传处理器生成的 `mm_token_type_ids`。该模式为每条请求单独分配长度为输入长度加 128 的静态缓存。直接使用 HF 静态缓存时，本环境在构造掩码时未收到该参数。动态缓存则通过模型前向构造掩码，两类层均允许同图双向可见。

**注意力后端也会改变输出。** 在动态缓存兼容实验中，仅切换 SDPA 与 eager，三张图和中文音频的生成序列就有变化。两组的音频掩码均保持因果。当前证据不足以将所有分歧归结为掩码或单个浮点运算。

## 3. 如何复现

先按[交接记录](gemma4_unified_handoff.md)准备模型、依赖和素材，从 InfiniLM 仓库根目录运行。设置 `MODEL_DIR` 和 `ASSETS`，分别指向模型目录和测试包的 `assets/` 目录。

### 最小化复现 GPU 空缓存异常

```python
import torch

k = torch.zeros((1, 8, 282, 256), device="cuda", dtype=torch.bfloat16)
for shape in [(0,), (1, 8, 0, 256)]:
    try:
        out = torch.cat([k.new_empty(shape), k], dim=-2)
        print(shape, out.shape, torch.equal(out, k))
    except IndexError as error:
        print(shape, error)
```

在上述环境中，一维空项触发异常，四维零长度空项能正确拼接。在 CPU 上，两种形状都能通过这一小型算子检查。

### 在相同输入上独立比较动态缓存

先生成 InfiniLM 媒体结果，另开进程运行 HF。以下示例默认保留 HF 原始行为。遇到上述异常时，可在新的 Python 进程中设置 `EMPTY_4D=1` 复查第一种兼容方法，另外设置 `HF_EAGER=1` 可指定 eager。不要覆盖已归档的参考结果。

```bash
export RUN="$(mktemp -d)"
export PYTHONPATH="$PWD/test/models/gemma4_unified${PYTHONPATH:+:$PYTHONPATH}"
python test/models/gemma4_unified/test_media_contract.py \
  "$MODEL_DIR" "$ASSETS/media_manifest.json" "$RUN"
```

```bash
python - <<'PY'
import json
import os
from contextlib import nullcontext
from itertools import zip_longest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration
from transformers.cache_utils import DynamicLayer

from hf_reference import encode_media, media_cases

root = Path(os.environ["RUN"])
directory = os.environ["MODEL_DIR"]
manifest = Path(os.environ["ASSETS"]) / "media_manifest.json"
native = {r["id"]: r for r in map(json.loads, (root / "native_media.jsonl").read_text().splitlines())}
processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
opts = {"attn_implementation": "eager"} if os.getenv("HF_EAGER") == "1" else {}
model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
    directory, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"}, **opts
).eval()
original = DynamicLayer.lazy_initialization


def empty_4d(layer, key_states, value_states):
    original(layer, key_states, value_states)
    for field, x in (("keys", key_states), ("values", value_states)):
        buf = getattr(layer, field)
        assert buf.shape == (0,) and buf.device == x.device
        setattr(layer, field, buf.reshape(*x.shape[:-2], 0, x.shape[-1]))


compat = os.getenv("EMPTY_4D") == "1"
context = patch.object(DynamicLayer, "lazy_initialization", empty_4d) if compat else nullcontext()
print("empty_4d", compat, "attention", model.config.get_text_config()._attn_implementation)
with context, torch.inference_mode():
    for kind, item, path in media_cases(manifest):
        batch = encode_media(processor, kind, item["prompt"], path)
        inputs = {k: v.to(model.device) for k, v in batch.items()}
        row = native[item["id"]]
        assert inputs["input_ids"][0].tolist() == row["input_ids"]
        result = model.generate(**inputs, do_sample=False, max_new_tokens=128)
        ids = result[0, inputs["input_ids"].size(1):].tolist()
        pairs = zip_longest(row["generated_ids"], ids)
        first = next((i for i, (x, y) in enumerate(pairs, 1) if x != y), None)
        print(item["id"], "HF length", len(ids), "first difference", first)
PY
```

该示例用于定位首个分歧，遇异常即停止。现有 [`check_reference`](../test/models/gemma4_unified/test_media_contract.py) 会校验固定静态参考的版本、哈希、掩码与缓存长度。动态实验应单独记录，混用两类参考会使校验失败。

## 4. 确认参考后再处理的事项

公开测试包通过 HTTP 发送固定请求。文本脚本检查预期子串，媒体脚本记录响应文本及请求错误，均未取得原始生成 ID。HTTP 文本与直接调用一致只能验证服务路径。公开包未提供 HF 参考程序或标准生成 ID，无法据此确定最终逐 token 验收方式。

- [ ] 向主办方确认 Transformers 与模型版本、参考硬件、精度、注意力后端、缓存类型及容量、处理器与聊天模板、停止规则。优先获取参考程序或完整生成 ID。
- [ ] 若只能获取一个样例，先核对 `image-002` 的前 80 个生成 ID。本次 5 组能生成结果的参考在该位置之前或该位置已有差异，可以辅助识别参考配置。
- [ ] 在指定环境中复跑全部 25 条，分别核对输入、两类层的掩码、生成 ID 和停止原因。若仍有分歧，固定共同前缀，检查首个不同位置的投影、注意力输出及候选 logits。
- [ ] 对齐后独立复跑模型级测试、HTTP 和设备驻留检查。保留旧参考及配置，避免通过改提示词、截短输出或按样例特判消除差异。
