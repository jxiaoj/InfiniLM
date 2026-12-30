# Gemma 4 Unified 12B 从 P2 到 P4

P2 基线为 `feat/gemma4-unified-text`，标签 `gemma4-unified-p2`。P3 多模态分支为 `feat/gemma4-unified-multimodal`，保留 P2 作为回归对照。性能阶段暂未启动。

> **待确认的正确性问题**　下文的 5/5 采用显式视觉掩码与静态缓存。HF 默认动态缓存首次拼接在当前环境报错，兼容处理后 SDPA 对齐 1/5，eager 对齐 2/5。见[HF 参考配置与逐 token 分歧](gemma4_unified_hf_alignment.md)。

## 复现文本基线

先读[验收报告](gemma4_unified_change_report.md)和[构建与推理记录](gemma4_unified_run_01.md)。本轮运行在 C550 环境，设备驱动报告 Mars X203，使用 HPCC、BF16、TP1、静态缓存 4096 和单行贪心解码。

- 当前主仓库未更新子模块指针。在干净环境按构建记录给 InfiniOps 7ccd782 应用 [Mars 补丁](gemma4_unified/mars-provider.patch)并使用[裁剪配置](gemma4_unified/mars-greedy.json.in)构建。正式合并前单独提交底层改动。
- 权重、主办方素材及诊断张量不随仓库分发。下列命令假设完整评测包和 InfiniLM 源码目录同级。设置 MODEL_DIR 指向官方模型目录，RUN 指向新的空目录。编译并安装原生扩展后从仓库根目录运行以下命令。

```bash
set -eu
: "${MODEL_DIR:?}" "${RUN:?}"
t=test/models/gemma4_unified
export MODEL_DIR RUN
mkdir -p "$RUN"
export ASSETS="$(realpath ../gemma4_eval_package/assets)"
p="$ASSETS/text_prompts.json"
python "$t/hf_reference.py" "$MODEL_DIR" "$p" "$RUN"
python "$t/test_text_infer.py" "$MODEL_DIR" "$p" "$RUN"
python "$t/test_cache.py"
python -m pytest -q "$t/test_checkpoint.py" "$t/test_processor.py" "$t/test_text_infer.py" "$t/test_cache.py"
```

每次改动后对照[实测结果](gemma4_unified/results.json)。保持 677 项严格加载、20 条逐 token 一致、官方 HTTP 20/20、缓存 33 个位置和窗口 16 步 top-1 一致。全网 logits 仍有浮点差异，遇到分歧先定位首个偏离位置。专项测试需要额外的原生 bridge、诊断副本和 InfiniOps Python 扩展，见验收报告第 5 节。

## P3 多模态接入与复现

P3 在 P2 的 48 层文本主干上支持图文和音文生成。当前验证范围是单卡、BF16、TP1、eager、单请求、静态 KV 缓存 4096。可解析 256K 配置，未实测满长。媒体路径只支持完整 prefill，不支持前缀命中、分页调度或视频。

- `Gemma4UnifiedProcessor` 复用 HF 模板、图像处理器和音频分帧逻辑。HTTP 复用 InfiniLM 的消息解析。图片可用本地文件或图像 data URL，WAV、MP3 使用推理进程可读的本地路径。解码、转单声道和重采样属于输入预处理。测试使用 `soundfile` 和 `scipy`，见 `pyproject.toml` 的 `audio` 可选依赖。
- 复用 `pixel_values` 和 `visual_token_ranges`，增加可选的 `image_position_ids`、`input_features`、`audio_token_ranges`。处理器去掉无效补齐项，检查每段占位符数量。引擎在首次 prefill 上传紧凑张量，解码时只更新 token 和位置等元数据。静态缓存的媒体请求全程传递 `static_attention_length`，由输入长度和请求的最大生成长度相加得到。
- `gemma4_unified_text.cpp` 的 `merge_media` 使用现有权重、InfiniOps GEMM 和设备端归一化。图像输入是展平的 48×48 RGB patch，经过两次 LayerNorm 之间的带偏置线性映射、二维位置嵌入和位置归一化。音频以 16 kHz、640 个采样点为一帧。两类特征分别经过无缩放 RMSNorm 和线性投影，直接写入 3840 维文本嵌入的对应行，再进入同一个 Decoder。
- `gemma4_unified_attention.cu` 只在滑窗层对同一图像区间放开双向可见性。全局层、音频和文本保持因果。测试桥接模块用单图、双图和短滑窗对照 HF 的实际掩码。使用 P2 的 checkpoint 名称绑定投影权重，保留原有通用 attention 和 KV cache 语义。

### 直接调用引擎与 HF 对照

在前述环境下将 `ASSETS` 指向官方包的 `assets` 目录，`RUN` 为独立输出目录。若已按上节生成文本结果，可在同一目录补齐媒体结果。脚本以独占方式创建生成记录，复跑请使用新目录。

```bash
export ASSETS="$(realpath ../gemma4_eval_package/assets)"
export MODEL_DIR RUN
t=test/models/gemma4_unified
manifest="$ASSETS/media_manifest.json"
scripts="$ASSETS/../scripts"
mkdir -p "$RUN"
python "$scripts/verify_assets.py" --manifest "$manifest"
# P3 的测试桥需要与当前内核一起重新编译并链接 hcBLAS。
d=csrc/models/gemma4_unified
htcc -std=c++17 -O3 -fPIC -c "$d/gemma4_unified_attention.cu" -o "$RUN/attention.o"
g++ -O2 -std=c++17 -shared -fPIC $(python -m pybind11 --includes) -I"$d" \
  "$t/attention_bridge.cpp" "$RUN/attention.o" -L"$HPCC_PATH/lib" -lhcblas -lhcruntime \
  -o "$RUN/_gemma4_probe$(python3-config --extension-suffix)"
export PYTHONPATH="$RUN${PYTHONPATH:+:$PYTHONPATH}"
python "$t/hf_reference.py" "$MODEL_DIR" "$manifest" "$RUN" --media --vision-mask
python "$t/test_media_contract.py" "$MODEL_DIR" "$manifest" "$RUN"
python -m pytest -q "$t/test_media_contract.py" "$t/test_image_infer.py" "$t/test_audio_infer.py"
```

### HF 参考口径

固定媒体参考采用本机 Transformers 5.20.2、torch 2.10.0+mars3.8.2.2、BF16、eager、`do_sample=False`、`num_beams=1` 和最多 128 个生成 token。每条请求单独建立 `StaticCache`，长度为输入长度加生成上限。测试脚本调用真实的 `model.generate()`，仅在首次预填充时临时包装模型的 `create_masks_for_generate`，补传处理器给出的 `mm_token_type_ids`。HF 自己构建掩码，脚本在两类 Decoder 层记录实际可见范围，退出时恢复原方法。此项修改只存在于参考脚本中。

比较器核对参考版本、源码与配置哈希、媒体区间、两类掩码和缓存长度，随后逐项比较输入 ID、有效掩码、媒体张量 SHA-256、完整生成 ID、停止原因及文本。混用其他模式的参考会触发测试失败。重新生成参考时保留原始文件作为独立对照。

| HF 的调用方式 | 预填充时能看到同图后续位置的层 | 当前原生输出完全匹配 |
| --- | --- | --- |
| `--media --vision-mask` | 仅滑窗层，符合模型专用视觉掩码函数 | 5/5 |
| `--media` | 原样静态缓存生成，两类层均看不到 | 2/5 |
| `--media --no-cache` | 原样关闭缓存，两类层都能看到 | 1/5 |

本机原样静态缓存调用在构造掩码时没有传入媒体类型。即使掩码相同，自动分配缓存时的长度调整和跨请求复用也可能改变 BF16 归约结果。下面两条命令可复查对照组。

```bash
python "$t/hf_reference.py" "$MODEL_DIR" "$manifest" "$RUN/static" --media
python "$t/hf_reference.py" "$MODEL_DIR" "$manifest" "$RUN/full" --media --no-cache
```

本项目逐 token 比较完整生成序列。评测包未指定 HF 版本、视觉掩码传参和缓存分配方式，因此上述结果仅适用于列明的参考口径。若主办方发布参考程序或生成 ID，独立保存并重新逐项核验。

### 官方 HTTP 自测

同机启动服务，保证进程可以读取脚本传入的媒体绝对路径。下面的参数对应本轮实测。在另一终端设置相同的 `ASSETS`、`RUN`，`model` 替换为 `/v1/models` 返回的实际 ID。

```bash
python python/infinilm/server/inference_server.py --model "$MODEL_DIR" --device mars \
  --max-cache-len 4096 --max-batch-size 1 --max-new-tokens 256 --tp 1 \
  --temperature 0 --top-k 1 --host 127.0.0.1 --port 18030
```

```bash
url=http://127.0.0.1:18030/v1
scripts="$ASSETS/../scripts"
for kind in image audio; do
  python "$scripts/run_${kind}_inference.py" --api-url "$url" --model model \
    --manifest "$ASSETS/media_manifest.json" --output "$RUN/$kind.json"
done
python "$scripts/run_text_correctness.py" --api-url "$url" --model model \
  --prompts "$ASSETS/text_prompts.json" --output "$RUN/text.json"
```

官方文本脚本判断预期子串。两个媒体脚本只记录请求结果和错误，另需核对非空输出与直接调用结果，并单独执行 HF 对照。正常生成的拷贝追踪和诊断 logits 检查分开运行，后者会显式读回张量，不能混用日志。

### 2026-12-30 正确性复测

固定集 **25/25 条、597/597 个生成 token** 一致。文本沿用此前复跑一致的两份 HF 文本参考，媒体按上节的显式视觉掩码重跑。媒体生成结果同时与修正前已归档的同口径 HF 参考一致。沿用原权重、提示词、贪心解码和同分选择规则。

| 样例 | 逐 token 核验 | 结束条件或补充核验 |
| --- | --- | --- |
| 纯文本固定集 20 条 | 20/20 条，共 50 个 token | 官方 HTTP 文本脚本另测 20/20 |
| `image-001` 皮卡丘 | 128/128 | 长度上限 |
| `image-002` 道路 | 128/128 | 长度上限 |
| `image-003` 化石 | 128/128 | 长度上限 |
| `audio-001` 中文 | 125/125 | EOS |
| `audio-002` 英文 | 38/38 | EOS |

官方 HTTP 客户端收到 25 个非空结果，解码文本与直接调用逐条相同。HTTP 结果本身不包含 token ID。当前正确性结论针对固定集，不能据此推断任意输入的 logits 全等或长上下文已经验收。

### 偏差来源与修正

1. **图像投影**。原先先把线性层输出舍入到 BF16 再加偏置。道路图有 262470 个投影元素与 HF 的带偏置线性层不同。当前使用 hcBLAS 在 FP32 累加时加入偏置，再转 BF16。三处 LayerNorm 使用与本机 HF 一致的 Welford 归约顺序。
2. **归一化与旋转位置编码**。对齐 FP32 均值的分组、倒平方根和 softmax 的舍入方式。加载配置时依据 `rope_theta`、头宽和旋转比例生成与 HF 初始化一致的 FP32 频率常量。位置乘法、三角函数和 Q/K 旋转均在设备上执行。未安装 torch 时原生配置解析可按公式计算频率，该配置未做本次逐 token 验收。
3. **注意力矩阵布局**。道路图预填充已对齐时，单步解码仍在第 35 层出现过 19 个不同的注意力元素。同一份 Q/K/V 重放表明，单 KV 头物理复制和零步长共享视图会触发不同的 BF16 归约。化石图的预填充则在第 5 层出现过 135 个差异。当前短序列预填充时按头连续存放矩阵，在单行解码且只有一个 KV 头时使用共享视图。两个阶段均复用 InfiniOps GEMM。
4. **缓存形状**。固定集下引擎保留 4096 的物理缓存。短请求按逻辑请求长度组织注意力列，未写入的 K/V 位置清零并屏蔽。解码不重传媒体张量。超过滑窗的请求走分块计算路径，保持原先的窗口与因果语义。

设备检查覆盖 `DeviceOnly` 提交、设备及类型断言、HPCC 内核、hcBLAS 以及 `copy_trace.cpp` 记录的同步和异步拷贝。普通生成时文本和媒体分别观察到 50 次与 547 次设备到主机拷贝，每次 8 字节，均与返回 token 数相符。该追踪范围内未观察到图像、音频或中间张量回传 CPU 参与计算。权重抽查和逐层诊断单独执行，诊断版读回数据不用于正常推理。

本轮模型与服务测试共 61 项通过。复跑完整测试前，按验收报告第 5 节准备诊断数据并将 `TRACE_DIR` 指向包含 `prefill/` 的目录，在上文环境执行 `python -m pytest -q "$t" test/service/test_processor_contracts.py test/llm/test_prompt_logprobs.py`。读取 `bajie.wav` 时 scipy 跳过了一个非音频数据块，产生一条警告。测试抽查了 677 项设备权重，33 个缓存位置和 16 步滑窗检查的 top-1 全部一致。小型 Llama 的 4 个生成 token 与 HF 一致。新进程复跑 5 条媒体后，原生 JSONL 文件逐字节相同。

另跑通用回归，51 项通过，2 项失败。`test_qualified_cpu_float_conversions_need_no_torch` 和 `test_qwen35_final_norm_offset_preserves_gated_norm` 分别在 CPU 权重类型转换和 `ones` 调用处失败，当前裁剪构建未启用相应的 CPU 实现。在相同环境复测未修改的 P2 版本，失败项和报错相同。

本地验收文件保存在仓库同级的 `P3验收结果/align/`。查看 `heads/summary.json` 获取逐条比对结果，`heads/combined.log` 记录模型与服务测试，`heads-repeat/` 保存独立复跑输出，`http-heads/` 保存 HTTP 原始响应。`after-regress.log` 与 `p2reg.log` 分别对应当前版本和 P2 的通用回归。旧目录 `P3验收结果/final/` 保留修正前的结果。

## P4 验收与优化

当前暂停。进入性能阶段后，按赛方 `benchmark_config.json` 执行。文本输入 2048 token，媒体使用规定素材。三种场景各生成 128 token，batch 1，temperature 0，top_k 1，忽略提前 EOS。各预热一次，正式测量三次取中位数。记录生成吞吐、首 token 延迟、预填充时间与峰值显存，三场景等权。若官方脚本更新，随结果保存实际配置。

重点检查长序列 attention 和单步解码耗时。P2 曾尝试双行复制以减少 GEMM 舍入差异，32 步诊断耗时增加约 17.5%，收益有限，已撤销。正式测速关闭诊断导出。提交前运行仓库格式化、构建和模型回归，按主办方通知 rebase 后复测。
