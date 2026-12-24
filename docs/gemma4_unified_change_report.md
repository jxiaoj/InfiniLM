# Gemma4 Unified 12B 纯文本改动与验收

2026-12-24，题目 2。InfiniLM 基线 `6e7f58a65d4692909ae3ba74d22720d34e8aa138`，候选为未提交工作树。详细记录见[执行日志与命令](gemma4_unified_run_01.md)、[机器可读结果](gemma4_unified/results.json)和[实验设计](gemma4_unified_p0_p2.md)。

**结论**　按用户指定，使用单卡 Mars X203 作为 C550 实验环境。固定集逐 token 和官方 HTTP 各通过 20/20，32 步强制解码和四组滑窗边界均无 top-1 分歧。只验证静态缓存、单行、TP1、BF16、eager、greedy。没有在另一个物理 C550 或 MACA 上运行。尚无图像、音频生成、满长 256K 推理、其他平台或比赛性能分数。

## 1. 环境及来源

- 远程目录 `/data/gemma4-p0`，ARM64，单卡 64 GiB，驱动 3.100.0，HPCC 3.8.2.5，xmake 3.1.3，release，C++11 ABI 1。InfiniCore 78bdc99，InfiniRT 95996f3，InfiniOps 7ccd782，InfiniCCL eed517b。实际用源码快照和 JSON 3.12.0 头文件，另有下述 provider 补丁。主库子模块指针未更新。合并前须在完整子模块工作树复建并独立提交上游改动。
- [Google 12B 模型镜像](https://modelscope.cn/models/google/gemma-4-12B-it) 单文件 23919549408 字节，权重 SHA256 为 `5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d`，config.json 为 `478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9`。以文件哈希固定版本。未上传权重。
- Transformers 5.20.2，torch 2.10.0+mars3.8.2.2。官方模板，单 user，生成提示开启，EOS 为 1、106、50，上限 256。固定集 SHA256 为 `2d4ca08303b9f55b2c44c37a6d3c6b4627f9209ef6c8f8ac6feffe75bd0a3b18`。HF 两次全前缀无 cache 重算，候选使用 4096 静态 KV。HF generation_config 的媒体禁用 token 列表未在通用采样器中新增专用逻辑，固定集未触发这些 token。

## 2. 改动边界和接口约定

上游以安装版 `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` 为准。F 表示 BF16，S 为当前输入长度，T 为累计长度，D 为逐层头宽。下表为已有 InfiniLM 接口内的组合实现，没有新增全局 attention、KV cache 或模型工厂语义。

| 上游入口 | 本地实现与参数 | 结果、布局与限制 |
|---|---|---|
| configuration_gemma4_unified.py 中的根和文本配置 | UnifiedConfig(root)、create_config(config)，显式注册宏 | 按 layer_types 解析 48 层，最大位置 262144。无 PLE、MoE、独立塔。错类型、层数、头数、RoPE 或未知模式抛异常 |
| Gemma4UnifiedForConditionalGeneration.forward | 同名 C++ 模型 forward(input,context)，input_ids 和 position_ids 为连续 int64，单行无 padding，位置按绝对 token 编号 | F [1,1,262144] 或采样所有位置时 [1,S,262144]。静态 cache 每层 [2,1,KV,4096,D]。不支持的设备、批量、graph、媒体或 dtype 显式失败 |
| Gemma4UnifiedTextScaledWordEmbedding、Gemma4UnifiedRMSNorm | Embedding(ids,weight,out)，kernels::normalize(stream,input,weight,output,rows,width,epsilon) | [S,3840] 或按头等宽的 F，归一化内部 FP32。缩放为 BF16 舍入后的 sqrt(3840)。V 无学习权重 |
| Gemma4UnifiedTextRotaryEmbedding、apply_rotary_pos_emb、Gemma4UnifiedTextAttention.forward、eager_attention_forward | gemma4_unified_attention.cu 中 attention(stream,Q,K,V,positions,cache,output,S,Q头数,KV头数,D,容量,窗口,旋转维数,theta) | Q [S,16,D]，K/V [S,KV,D]，输出与 Q 同形同类型。滑窗 8×256，theta 10000，可见 [i−1023,i] 与非负位置交集。全局 1×512，theta 1000000，128 维按半宽频率补零，可见 [0,i]。共用原始 K 投影，分开归一化，仅 Q/K 旋转。scale=1，FP32 softmax 后 BF16 概率乘 V |
| Gemma4UnifiedTextDecoderLayer、Gemma4UnifiedTextMLP、输出头 | gemma4_unified_text.cpp，linear(runtime,x,weight)，四处 norm、GELU tanh 门控、两次残差、层系数、final norm、softcap | F [S,3840] → [S,15360] → [S,3840]。Gemm 使用 [out,in] 权重和 trans_b=1。绑定词表权重，最终 softcap 30 |
| processing_gemma4_unified.py 的 processor | Gemma4UnifiedProcessor.apply_chat_template、encode_chat_inputs | 文本转结构化 user 消息。输入 ID、mask、渲染后重分词均校验。媒体明确拒绝，下一阶段以第 3 节为输入约定 |

**权重事务**　gemma4_unified_checkpoint.cpp 的 bind_checkpoint 按原名、原 shape、BF16 绑定 666 个文本参数及缓冲区和 11 个媒体参数，单分片 model.safetensors。没有改名、融合、转置副本或延迟加载。输出头复用 embed_tokens，full 层没有独立 v_proj。checkpoint_audit.py 的 expected_shapes 可生成逐项清单。modeling_utils.py 的严格恒等映射检查只为本模型启用，读取全部文件头后再发布权重，检查分片、索引、重复、未知、缺失、shape 和 dtype。沿用现有 ERNIE 索引边界校验，保留其错误标签。

**公共改动及回退**　处理器延迟表增加一项，保留用户覆盖。Mars 设备名从 context_impl.cc、pybind11/runtime/device.hpp 到 Python _core/device.py、base_config.py 和 model_runner.py 贯通。rope.cpp 把 Mars 放入已有合并表列表，避免旧模型调用空实现。xmake.lua 在配置 HPCC_PATH 时编译模型专用 .cu。卸载时先移除模型目录及 xmake 对应段、processor 注册和严格检查表项。设备补丁可独立回退，回退后 Mars 不再可用。公共 TextCausalLM、模型工厂、通用缓存和其他模型结构未变。

## 3. P3 输入契约

两项 HF processor 实测及设备侧合成 embedding 插入见 test_media_contract.py。所有范围左闭右开。样例使用直接文本包围占位符，正式聊天请求需重新按模板计算位置。

| 样例 | processor 输出 | 统一序列 |
|---|---|---|
| highway.png | pixel_values FP32 [1,280,6912]，image_position_ids int64 [1,280,2]，去掉无效位置后 273 个 patch | 类型 1，占位 [3,276)，有效长 279，下一位置 279 |
| bajie.wav | 24 kHz 单声道重采样至 16 kHz，input_features FP32 [1,332,640]，input_features_mask bool [1,332] | 类型 3，占位 [3,335)，有效长 338，下一位置 338 |

后续图像路径按 patch_ln1、patch_dense、patch_ln2 和二维位置 embedding 与 pos_norm 的上游顺序处理，音频按有效帧处理，两者按官方归一化及投影得到 [有效数,3840]。按有效占位顺序替换，解码继续使用展开后的绝对位置。HF create_masks_for_vision_model 实测仅滑窗层允许同一图像块双向可见，仍受窗口限制。全局层和音频维持因果，padding 不可见。当前仅验证输入和合成组装，投影、真实 embedding 合并及多模态 decoder mask 尚待 P3 实现。

## 4. 实测及评审结论

远端最终版本在 `final/`，HF、逐层和媒体诊断在 `verified_hf/`，复制记录在 `traced/`。阶段性旧实现日志仅用于复盘。

| 项目 | 实测与判定 | 证据 |
|---|---|---|
| P0-01 构建与基线 | 通过。随机两层 Llama 在 HF 与原生均生成 121、121、440、426 | compile9.log、final.log |
| P0-02 参考 | 两次 HF、最终原生、复制跟踪版的 JSONL 均逐字节相等 | final/hf.jsonl、repeat.jsonl、native.jsonl、traced/native.jsonl |
| P0-03 算子 | 24 个混合长度检查点，相对 L2 均低于预设 0.01。滑窗最大 0.000130，全局最大 0.000536 | probe3.log |
| P1-01 至 P1-03 | 677 键、48 层 cache、20 条输入和负例通过。最终 21 项含配置 1、checkpoint 15、processor 4、已有 logprobs 1 | final.log |
| P1-04 | 5 份素材哈希通过，2 个输入契约测试通过。WAV 非数据块有一次读取警告 | assets.json、contract2.log |
| P2-01 单层 | 0、5、47 层等输入重放，输出相对 L2 为 0.001057、0.002439、0.000208。首层归一化及 Q/K/V 相等，首个观测差异在 attention 输出 | verified_hf/layers.json |
| P2-02 prefill | 首 token 236832。前两名分差 HF 14.6875，原生 14.75，前五名及误差见结果文件 | verified_hf/layers.json |
| P2-03 cache | HF 全前缀、原生全前缀、原生缓存共 33 个位置，top-1 全部相等。最大相对 L2 对 HF 8.1662%，对原生重算 7.2998% | final/cache.json |
| P2-04 滑窗 | 1023、1024、1025、2048 各续 4 步，16/16 一致。等分注意力单独验证窗口内外 V 可见性 | final/windows.json、probe3.log |
| P2-05 生命周期 | A→B→A logits 完全相等。两类 RoPE 的 262143 单位置测试通过。未启用分块调度 | final.log、probe3.log |
| P2-06 固定集 | 20/20 输入、输出 token 和停止原因完全一致。官方 HTTP 20/20，0 异常 | final/comparison.json、official_text.json、server.log |
| P2-07 设备 | Mars Embedding、Gemm、Argmax 均有实现 0。裁剪后的 Cast 无实现，调用明确报错 | provider-final.log、traced/copies.log |
| P2-08 回归 | 改动文件用 python scripts/format.py --path 格式化，git diff --check 通过。服务契约本地 10 passed，InfiniOps Mars 三个变更算子 94 passed | compile9.log、final.log、ops-tests.log |

**误差解释**　BF16 浮点诊断没有预设全网误差线，故只据精确 top-1 和 token 序列判定生成。不可声称 logits 全等。固定第 0 层最后一行输入，单行与 25 行 Gemm 的 K 投影差 1 个元素，O 投影差 6 个，说明归约路径是误差来源之一。试验双行复制使 32 步诊断耗时中位数从 0.915 秒升到 1.075 秒，相对原生重算最大相对 L2 仅降至 7.281%，已撤销。该诊断含主机检查，不能作为官方吞吐。

**驻留证据**　模型以 runtime.stream() 提交 HPCC 的 RMS、旋转、缓存、attention、门控、残差、softcap，InfiniOps 处理 embedding、矩阵乘及 greedy。模型检查输入和权重设备、连续性与 dtype，测试逐层检查缓存。单独以 copy_trace.cpp 追踪正式固定集的 hcMemcpy 和 hcMemcpyAsync，关闭中间张量导出。1039 次 H2D 共 23919470596 字节，前 677 次合计 23919460448 字节，正好是 checkpoint 去头后的大小。其余 10148 字节为输入及调度。D2H 仅 50 次，每次 8 字节，与 50 个生成 ID 一一对应。复制记录与源码检查未发现算子级 CPU 回退。独立层检查和 cache 测试允许的主机读出不参与模型前向。

## 5. 复现补充

从实验目录执行 `source env.sh`，再按[实验记录](gemma4_unified_run_01.md)构建与生成。构建量较大，先检查 HPCC_PATH、INFINI_ROOT、CPLUS_INCLUDE_PATH、PYTHONPATH。测试 bridge 需按执行记录用当前 .cu 单独构建。InfiniOps 的 Python 扩展单独打开 GENERATE_PYTHON_BINDINGS，`ops-python/infini` 指向安装前缀 bind。配置测试需将 nlohmann 头文件目录加入 CPLUS_INCLUDE_PATH。

```bash
t=native/test/models/gemma4_unified
export MODEL_DIR=$PWD/model RUN=$PWD/final TRACE_DIR=$PWD/verified_hf
export CPLUS_INCLUDE_PATH=/opt/conda/include:$CPLUS_INCLUDE_PATH
PYTHONPATH=$PWD/integration:$PWD/ops-python:$PYTHONPATH python -m pytest -sq "$t"
g++ -std=c++17 -shared -fPIC "$t/copy_trace.cpp" -ldl -o trace-copy.so
mkdir trace-new
GEMMA_COPY_TRACE=$PWD/trace-new/copies.log LD_PRELOAD=$PWD/trace-copy.so:$HPCC_PATH/lib/libhcruntime.so \
  python "$t/test_text_infer.py" model gemma4_eval_package/assets/text_prompts.json trace-new
```

生成 TRACE_DIR 时先用 trace_build.py 输入生产 gemma4_unified_text.cpp 路径、输出诊断副本路径。在隔离构建目录用副本替换源文件，构建后以 RUN 指向含 inputs.json 的诊断目录，顺序执行 `python "$t/layer_replay.py" capture` 和 `python "$t/layer_replay.py" compare`。恢复生产源文件并重新构建。正式验收不使用诊断副本。gemm_probe.py 在同一诊断目录下独立运行。

InfiniOps 的 [provider 补丁](gemma4_unified/mars-provider.patch) 三个头文件与远端 SHA256 一致，按其 CI 的 clang-format 21.1.8 --dry-run -Werror 通过。独立构建后在 InfiniOps 根目录执行 `python -m pytest -q tests/test_argmax.py tests/test_tril.py tests/test_triu.py --devices mars`。使用[裁剪配置](gemma4_unified/mars-greedy.json.in)时 public_api_only 仅保留接口。未进行全仓 CI、结赛 rebase、发布 PR 或修改子模块指针。

**补充复测**　rotary-final.log 共 8 passed。test_rotated_projections 将诊断副本导出的第 0 层和第 5 层真实 Q、K 分别送入同一 rotate 函数，通过缓存读出并与 HF apply_rotary_pos_emb 比较。四组相对 L2 都为 0。此处仅断言该样本的旋转结果。
