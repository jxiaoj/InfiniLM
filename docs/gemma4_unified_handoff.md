# Gemma 4 Unified 12B 从 P2 到 P4

P2 基线为 `feat/gemma4-unified-text`，标签 `gemma4-unified-p2`。从该标签切出 `feat/gemma4-unified-mm` 开发多模态。P3 正确性通过后再从验证过的提交切出性能分支。保留 P2 作为回归对照。

## 复现文本基线

先读[验收报告](gemma4_unified_change_report.md)和[构建与推理记录](gemma4_unified_run_01.md)。本次运行在 Mars X203 单卡、HPCC、BF16、TP1、静态缓存 4096、单行贪心解码下完成。独立 C550 与 MACA 环境尚待复验。

- 当前主仓库未更新子模块指针。在干净环境按构建记录给 InfiniOps 7ccd782 应用 [Mars 补丁](gemma4_unified/mars-provider.patch)并使用[裁剪配置](gemma4_unified/mars-greedy.json.in)构建。正式合并前单独提交底层改动。
- 权重、主办方素材及诊断张量不随仓库分发。将完整评测包置于仓库根目录的 `gemma4_eval_package/`。设置 MODEL_DIR 指向官方模型目录，RUN 指向新的空目录。编译并安装原生扩展后从仓库根目录运行以下命令。

```bash
set -eu
: "${MODEL_DIR:?}" "${RUN:?}"
t=test/models/gemma4_unified
p=gemma4_eval_package/assets/text_prompts.json
python "$t/hf_reference.py" "$MODEL_DIR" "$p" "$RUN"
python "$t/test_text_infer.py" "$MODEL_DIR" "$p" "$RUN"
python "$t/test_cache.py"
python -m pytest -q "$t/test_checkpoint.py" "$t/test_processor.py" "$t/test_text_infer.py" "$t/test_cache.py"
```

每次改动后对照[实测结果](gemma4_unified/results.json)。保持 677 项严格加载、20 条逐 token 一致、官方 HTTP 20/20、缓存 33 个位置和窗口 16 步 top-1 一致。全网 logits 仍有浮点差异，遇到分歧先定位首个偏离位置。专项测试需要额外的原生 bridge、诊断副本和 InfiniOps Python 扩展，见验收报告第 5 节。

## P3 开发入口

当前路径为 Gemma4UnifiedProcessor → InferEngine → Gemma4UnifiedForConditionalGeneration::forward。处理器仅接受文本，原生 forward 也拒绝媒体。新增支持时同时接通处理器、请求分发和模型入口，避免单独去掉拒绝条件造成静默丢失。

1. **图像**　在 csrc/models/gemma4_unified 下新增图像投影组件。按 gemma4_unified_checkpoint.cpp 已绑定的 model.vision_embedder.* 处理 patch 归一化、线性映射和二维位置，再用 model.embed_vision.embedding_projection.weight 映射至 3840 维。先核对 highway.png 的 280 个补齐位置和 273 个有效位置。
2. **音频**　新增音频投影组件。按 16 kHz、每帧 640 个采样点处理输入，依据 input_features_mask 筛选有效帧，按上游归一化后使用 model.embed_audio.embedding_projection.weight。bajie.wav 样例有 332 个有效帧。
3. **统一序列**　将投影结果在设备上按占位符顺序写入文本嵌入，核验有效数量。对照 test_media_contract.py 和 Transformers 5.20.2 的 create_masks_for_vision_model。仅滑窗层在同一图像块内允许双向可见，全局层及音频保持因果，排除 padding。decode 沿用展开后的绝对位置和缓存，避免重复插入媒体。
4. **回归**　新增 test_image_infer.py、test_audio_infer.py，覆盖有效长度变化、空媒体、错误占位数量及跨请求隔离。逐场景比较 HF 输出、停止原因与设备复制记录。验收前保持不支持的组合显式报错。

## P4 验收与优化

正确性通过后按赛方 benchmark_config.json 执行。文本输入 2048 token，媒体使用规定素材。三种场景各生成 128 token，batch 1，temperature 0，top_k 1，忽略提前 EOS。各预热一次，正式测量三次取中位数。记录生成吞吐、首 token 延迟、预填充时间与峰值显存，三场景等权。若官方脚本更新，随结果保存实际配置。

重点检查长序列 attention 和单步解码耗时。P2 曾尝试双行复制以减少 GEMM 舍入差异，32 步诊断耗时增加约 17.5%，收益有限，已撤销。正式测速关闭诊断导出。提交前运行仓库格式化、构建和模型回归，按主办方通知 rebase 后复测。
