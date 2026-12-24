# Gemma4 Unified 12B 模型接入与 C550 纯文本推理适配（P0～P2）

适用赛题 2，目标为 `google/gemma-4-12B-it`，根配置 `model_type=gemma4_unified`。方案编写基线为 InfiniLM `6e7f58a`。本文记录实验设计。已执行的 Mars X203 版本、实际命令和限制见[验收报告](gemma4_unified_change_report.md)。文中的 metax 命令是原平台计划，当前环境请用 mars 和 HPCC。

**阶段目标**　在主办方 C550 环境，用完整原始 checkpoint 和官方 processor 完成从聊天请求到 greedy 输出的纯文本推理。P1 同时固定图像和音频接入方式。P2 通过仅证明文本阶段完成，图文、音文和最终入围验收仍需单独执行。

## 1. 实施顺序和决策点

| 阶段 | 交付物 | 退出条件 |
|---|---|---|
| P0 环境与可行性 | 可复现的构建、HF 基准、C550 算子实测表、缓存方案 | 已有模型可运行，参考结果可重放，两类 attention 的关键路径有设备实测依据 |
| P1 加载与接口 | 独立模型注册、配置、全量权重清单、processor 和输入契约 | 真实 12B 文本参数严格加载，全部媒体 key 有归属，负例按预期失败，20 条输入 ID 与 HF 一致 |
| P2 文本推理 | 两类 attention、decoder、cache、生成、服务、回归与设备证据 | 第 5 节所有必测项通过，提交第 7 节的记录 |

先做 P0 的两种 attention 最小样例。若全局 512 维或 scale=1 不受支持，先验证设备端组合实现，再决定是否需要改 InfiniCore。P1 的静态配置与映射可并行准备。未解决的设备缺口保持 BLOCKED，禁止用 CPU 运算补齐。性能调优、其他平台、赛题 1 和独立音视频塔均不在本阶段。

## 2. 固定参考与实验变量

主参考为 Transformers，便于从同一 checkpoint 对照 processor、层输出和生成 token。参考入口为 [12B 配置](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json)、[模型实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py)、[公开接口](https://huggingface.co/docs/transformers/en/model_doc/gemma4_unified)。链接会更新，执行时记录模型 revision、Transformers commit 或安装包版本与源码哈希，报告改用固定链接。权重目录与下表不同时，先记录差异并更新预期。

| 核查点 | 当前公开配置对应的实验预期 |
|---|---|
| 主干 | 48 层，hidden 3840，MLP 15360，16 Q，词表 262144，最大位置 262144，禁用 PLE、MoE |
| 层序 | 逐项读取 `text_config.layer_types`。当前 40 层 sliding，8 层 full，首对代表层为 0 和 5（从 0 计） |
| sliding | 8 KV，D=256，窗口 1024，默认 RoPE，theta=10000 |
| full | 1 KV，D=512，proportional RoPE，theta=1000000，partial_rotary_factor=0.25 |
| 注意力 | scaling=1.0。full 的 K/V 共用原始投影，K 做归一化和旋转，V 单独归一化。禁止原地改写导致 V 被旋转。跨层 KV 共享数为 0 |
| 输出 | gelu_pytorch_tanh，RMSNorm eps=1e-6，绑定词嵌入，最终 logits softcap=30 |

**统一控制变量**　同一权重、dtype（以实际原始配置为准）、模板、特殊 token、生成提示、思考模式、停止 ID 列表和输出上限。记录 HF attention backend、TP、设备编号、cache 类型和块大小。HF 使用 eval、关闭采样和 dropout，InfiniLM 使用 greedy，batch=1。单卡能容纳时先 TP=1 定位问题，验收按主办方参数复跑。HF 可在独立参考环境运行，候选模型的计算必须在 C550。每次只替换一个变量。

## 3. P0　环境、基准和算子实验

### P0-01　环境基线

在干净的实验工作树执行。按主办方工作流准备带 METAX provider 的 InfiniCore 前缀，确认 C500 示例的裁剪列表是否覆盖 C550 所需算子。记录驱动、运行库、编译器、ABI、实际加载的动态库路径与 provider。以下为仓库构建入口，变量由实验环境提供。

```bash
set -eu
: "${INFINI_ROOT:?Set the installed InfiniCore prefix}"
: "${INFINILM_CXX11_ABI:?Match the installed libraries}"
: "${RUN:?Set a new absolute experiment directory outside the repository}"
mkdir -p "$RUN"
git submodule update --init --recursive
git rev-parse HEAD > "$RUN/commit.txt"
git submodule status --recursive > "$RUN/submodules.txt"
git status --short > "$RUN/status.txt"
xmake f -y -m release --cxx11-abi="$INFINILM_CXX11_ABI" --capability-profile=release
python -m pip install -e . --no-build-isolation > "$RUN/build.log" 2>&1
python gemma4_eval_package/scripts/verify_assets.py \
  --manifest gemma4_eval_package/assets/media_manifest.json > "$RUN/assets.json"
python examples/test_infer.py --device metax --model="$BASE_MODEL" --top-k=1 --temperature=0 --batch-size=1 > "$RUN/baseline.log" 2>&1
```

`BASE_MODEL` 选环境里已支持的文本模型，固定同一输入、greedy 参数和输出 token，作为 P2 回归对照。确认推理进程加载本次构建产物。未提供前缀、权重或设备时记录 BLOCKED，静态检查单列。

### P0-02　制作双重对照

1. 校验 `gemma4_eval_package/assets/text_prompts.json` 有 20 个唯一 ID。本次 SHA-256 为 `2d4ca08303b9f55b2c44c37a6d3c6b4627f9209ef6c8f8ac6feffe75bd0a3b18`。固定集变更时重建基准。
2. 用官方 processor 按单条 user 消息套用聊天模板，保存每条的 ID、输入 IDs、mask、生成配置、仅新增的 token IDs、停止原因和解码文本到 `hf.jsonl`。最多生成 256 token，保留终止 token，剔除 batch 补齐。重复生成核验确定性。
3. 为首个滑窗层、首个全局层和末层保留小样本的输入、输出及最后位置 logits，供逐层重放。仅在显式调试模式导出，禁止将导出的张量用于候选模型后续计算。大张量、权重与私有路径均留在实验目录。

### P0-03　设备最小验证

| 组别 | 在 C550 上的样例 | 必查结果 |
|---|---|---|
| 基础算子 | embedding、RMSNorm、GEMM、GELU 门控、残差、softcap、argmax | dtype、累加精度、输出和设备，含加载后初始化 |
| 局部注意力 | Q/KV 头 16/8，D=256，prefill 1025 和单步 decode | GQA 分组、绝对位置、窗口左边界、缓存写入 |
| 全局注意力 | Q/KV 头 16/1，D=512，同长度、同 scale | p-RoPE 频率布局、未旋转的 V、保留远端历史 |
| 混合缓存 | 一层 sliding 接一层 full，清空并重建，按官方 TP 复验 | 层间形状隔离、单 KV 头分配、读写地址与显存峰值 |

每项记录 `op / shape / dtype / layout / provider / kernel / 参考误差 / 状态 / 日志路径`。检查 [模型接入指南](../MODELS_ZH.md)、[缓存分配](../csrc/cache/kv_cache.cpp) 和 [静态批处理检查](../csrc/engine/compiler/static_batching_compiler.cpp)。先试现有接口，必要时在模型目录内实现分层分配及 reset_cache。禁止改变其他模型的缓存约定。缺失算子按设备组合、专用 kernel、明确报错的顺序处理，报错只算负例通过。

## 4. P1　模型加载与共用接口

| 改动位置 | 工作与验收 |
|---|---|
| `csrc/models/gemma4_unified/` | 新增 config、conditional generation、checkpoint 相关组件。用 INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL 接入，分别解析根类型、text_config、vision_config 和 audio_config。不得在 model_factory 加专属分支 |
| `python/infinilm/modeling_utils.py` | 按需接入 `_WEIGHT_REMAPPER`。只在一处做名称转换，列明分片、转置、融合与绑定关系 |
| `python/infinilm/processors/` | 通过 register_processor 注册 Unified processor。20 条消息逐条比较模板、BOS、输入 IDs、mask 和生成起始位置 |
| `python/infinilm/multimodal/` | 核对 image_url、audio_url 的路由与输入契约。当前音频读取仍有 TODO。P1 未实现的媒体请求必须明确报错，不能丢弃后按纯文本返回 |
| `test/models/gemma4_unified/` | 新增 test_config.py、test_checkpoint.py、test_processor.py，真实权重测试与轻量负例分开 |

**P1-01 配置**　检查第 2 节全部参数及 256K 配置解析，不预分配完整上下文。错误根类型、缺层、未知层类型、非法头数应给出可定位错误。验证不创建 PLE、MoE 或独立 encoder。

**P1-02 权重**　枚举所有 safetensors 分片头并与索引、模型参数三方核对。保存源 key、目标 key、shape、dtype、变换、所属分片和别名。覆盖两类 attention、全部层、输出头及图像和音频投影权重。检查 full 层实际是否缺省 v_proj 及绑定 lm_head。合法别名需有依据，禁止通配忽略。逐一注入缺 key、多 key、重名、错 shape、错分片，必须明确失败。文本里程碑允许逐项列出暂缓加载的媒体参数，记录目标模块、原因和后续测试。任何未知 key 或被延迟的文本参数均阻断 P1。完整模型验收要求延迟清单清零，全部参数真实加载。

**P1-03 共用接口**　以 HF 逻辑布局作为对照，内部打包须记录还原规则。B 为批量，S 为本次 token 数，T 为可见缓存长度，H=3840，V 为词表大小，F 为模型浮点 dtype。下表是接口设计预期，PR 需补齐实际 C++ 符号、源码版本、异常和验证编号。

| Transformers 对象（均在上述 modeling 文件） | 输入 | 输出 | 需要说明的转换 |
|---|---|---|---|
| Gemma4UnifiedForConditionalGeneration.forward | input_ids [B,S] int64 或 inputs_embeds [B,S,H] F，position_ids [B,S] int64，attention_mask，past_key_values | logits [B,S或保留位置数,V]，实际 dtype 以参考记录为准，更新 cache | padding 与因果 mask、最后有效位置、停止逻辑 |
| Gemma4UnifiedTextRotaryEmbedding + apply_rotary_pos_emb | 位置、层类型、Q/K [B,S,heads,D] F | 旋转后的 Q/K，shape 和 dtype 保持 | 频率排列与广播，禁止旋转 V |
| Gemma4UnifiedTextAttention.forward | hidden [B,S,H] F、位置嵌入、mask、cache | hidden [B,S,H] F，更新 K/V [B,KV,T,D] | KV 物理分页、窗口裁剪、缩放与头分组 |
| Gemma4UnifiedTextDecoderLayer.forward | hidden、mask、位置与 cache | hidden [B,S,H] F | norm、残差和门控顺序 |
| 同一生成入口的媒体参数 | pixel_values、image_position_ids、input_features、input_features_mask、mm_token_type_ids | 后续合入 [B,S,H] F | P1 保存真实 processor 样例的 shape、dtype、占位区间与顺序。P3/P4 验证投影和媒体 mask |

媒体预处理可在主机完成。进入模型后图像 patch、音频波形投影和 embedding 合并均在设备执行。纯文本请求不分配媒体中间张量。测试空媒体、占位数量不符、互斥参数及未支持请求。

### P1-04　预留多模态序列语义

沿用 `apply_chat_template → build_model_inputs → InfinilmModel::forward → 请求状态更新` 的分工，复用现有设备、内存和 stream。用一图、一音频各自配文本生成 HF 样例，保存有效长度、padding、占位区间、模态类型、位置和 mask。以合成 embedding 测试序列组装和输入契约，不能据此宣称媒体推理通过。

- 记录图像 patch 的归一化、位置 embedding 及投影顺序，记录音频波形分帧、有效帧 mask、归一化与投影边界。无需独立 encoder。
- 配置为 `use_bidirectional_attention="vision"` 时，保存 HF 对同一图像块内、块外文本及 padding 的可见性样例。纯文本保持 causal，保留按层及模态生成 mask 的能力。
- prefill 以展开后的有效序列确定缓存位置。decode 不重复插入媒体，检查下一 token 的 position 与 KV 写入位置。逻辑位置不可随滑窗回收而回退。

## 5. P2　真实权重文本前向与验收

在模型目录新增 `gemma4_unified_attention.{hpp,cpp}`、`gemma4_unified_text.{hpp,cpp}`，由 conditional generation 包装并接入现有生成流程。按需增加模型内部缓存分配文件。先用 text-001 跑通一次 prefill 和一次带 cache 的 decode，再扩大用例。若自然结束过早，用固定后缀做强制输入测试，禁止改变正式 greedy 停止规则。

### 权重和计算校验

以下为未切分的线性权重 [out,in] 预期，实际以分片头核对。不要用 hidden 除以 Q 头数推算 D。

| 层 | Q | K | V | O |
|---|---|---|---|---|
| sliding | [4096,3840] | [2048,3840] | [2048,3840] | [3840,4096] |
| full | [8192,3840] | [512,3840] | 复用 K 原始投影 | [3840,8192] |

按参考核验 embedding 缩放、attention 前后及 FFN 前后四处 norm、残差加法位置、Q/K norm、无可学习缩放的 V norm、激活与门控、末层 norm、绑定输出头和 softcap。两类 RoPE 都比较旋转前后张量，尤其验证 proportional 频率排列。仅按比例截取连续通道可能产生错位。

### 实验矩阵

| ID | 操作与对照 | 判定及证据 |
|---|---|---|
| P2-01 单层重放 | 给 HF 和 C550 的第 0、5 层相同输入，依次比较 Q/K/V、RoPE、mask、attention 输出、FFN | shape、有效位置、可见性精确一致。记录浮点误差与首个偏离点 |
| P2-02 短文本 | 真实 checkpoint 跑完整 48 层，比较首层、首个 full、末层和最后有效位置 logits | 数据有限，首 token 一致，保存 top-5 和前两名分差 |
| P2-03 缓存对照 | 相同前缀后强制输入同一段 32 token。对照 HF 全前缀重算、候选全前缀重算、候选带 cache 三路 | 逐步比较 logits 和 top-1，核对每层逻辑长度、绝对位置、写入槽。若重算路径复用缓存则该对照无效 |
| P2-04 滑窗 | 以实际 token 长度 1023、1024、1025、2048 各连续 decode 4 步。另做单层合成输入，扰动窗口外和窗口内的 V | 位置 i 只允许 local 看到 [max(0,i−1023),i]，full 可见 [0,i]。设置等分注意力和可辨扰动，验证远端只影响 full。不能用整网输出推断单层遮挡 |
| P2-05 生命周期 | A→B→A 独立请求、清缓存后重放，比较单次 prefill 与分块 prefill（若支持）。用位置 262143 做 RoPE 单测 | 无跨请求污染，位置不截断。只声明 256K 配置解析和位置单测，未验证 256K 满长推理 |
| P2-06 固定集 | 直接在生成循环采集原始 token IDs，与 hf.jsonl 按 ID 连接。另跑官方聊天脚本 | 20 个唯一 ID 无缺失或重复，逐条新增 IDs 和停止原因一致。官方子串另计 20/20，均无请求异常 |
| P2-07 驻留 | 采集加载后初始化、embedding、两类 attention、RoPE、cache、MLP、输出头和采样的 provider、设备、stream 及复制记录 | 每类关键计算有 C550 证据，无中途回主机计算。测试注入缺失算子时显式失败 |
| P2-08 回归 | 格式化后重建，复跑上述测试和 P0 原有模型，同配置执行现有测试 | 无新增失败、无既有模型输出变化。模型级必测项跳过视作未验收 |

**判定纪律**　逐 token 一致性采用严格相等，不把解码文本重新分词。浮点诊断记录 max_abs、相对 L2（分母为 max(参考 L2,1e-12)）、非有限值数和 top-1。mask 的预期负无穷单独比较。P0 用同 dtype 的 HF 基准和高精度小样本校准各检查点容差，事先写入 `tolerances.json` 并冻结，未设限的数值项标为未判定。超限或 top-1 分歧时保存首个样本、层、位置和共同前缀，先检查模板和权重，再排查 RoPE、mask、cache 与数值精度。禁止通过放宽阈值消除固定集分歧。以上为团队内部验收约定。

**设备证据**　按请求和层关联算子与复制事件，逐条解释 D2H/H2D 的用途。允许输入上传、控制面、最终输出和显式调试导出。正式验收关闭张量导出，结合运行轨迹与代码检查排除 CPU 中转。仅检查最终张量 device 或服务启动日志不足以通过。

## 6. 执行入口

完成实现后在仓库根目录运行。先执行 `python scripts/format.py`，检查无无关改动，再按 P0 重新构建。以下测试目录由本里程碑新增，测试读取环境变量 MODEL_DIR、RUN 和 TP。权重或设备不可用时报告阻塞。

```bash
export MODEL_DIR RUN TP
python -m pytest -q test/models/gemma4_unified/ --junitxml="$RUN/models.xml"
python -m pytest -q test/llm/test_prompt_logprobs.py
git diff --check
python python/infinilm/server/inference_server.py --device metax \
  --model="$MODEL_DIR" --max-new-tokens=256 --max-batch-size=1 \
  --tp="$TP" --temperature=0 --top-k=1 --host=127.0.0.1 --port=8000
```

在另一终端设置同一 RUN 目录及服务实际注册名 SERVED_MODEL，执行原版评测脚本。

```bash
python gemma4_eval_package/scripts/run_text_correctness.py \
  --api-url http://127.0.0.1:8000/v1 --model "$SERVED_MODEL" \
  --prompts gemma4_eval_package/assets/text_prompts.json \
  --max-tokens 256 --temperature 0 --output "$RUN/official_text.json"
```

新增 `test_text_infer.py` 承担真实权重与 token 对照，`test_attention.py`、`test_cache.py` 和 `test_device.py` 分别覆盖分层、缓存与设备检查。随测试提供 HF 导出命令、依赖版本和比较命令，必须能够在无网络的权重目录重放。固定集脚本只做大小写不敏感的子串匹配。若 HF 自身未命中，保留两套结果和原始样例，提请主办方确认，不修改测试集。

## 7. 改动文档和提交要求

每个里程碑更新同一份[改动与验收记录](gemma4_unified_change_report.md)。PR 中链接该记录和可复现日志。每次复测使用新目录，保留旧失败记录，禁止提交权重、大型 tensor、令牌或个人路径。对公共文件逐项解释无法在模型目录内解决的原因、受影响模型、兼容性测试和撤销办法。

1. P0 提交参考版本、算子实测矩阵、缓存设计和未解决问题。P1 提交注册、配置、权重清单、processor 契约及负例。P2 提交实现、测试、验收记录和限制说明。按 [CONTRIBUTING](../CONTRIBUTING.md) 使用英文代码注释及错误信息，提交遵循 Conventional Commits。
2. 所有新增或扩展接口逐项列出上游固定文件路径、符号、参数顺序、dtype、布局、mask、position、输出、错误行为、差异、补偿方法和对应测试。组合算子逐步映射到 HF 操作。记录哪些现有接口直接复用。
3. 子模块如有改动，先查各自 README、CONTRIBUTING、格式化脚本及 CI。记录独立 commit、构建、格式化、测试命令和结果，并说明父仓库指针变化。无改动明确写无。
4. 结赛按通知 rebase 到指定主线，记录新旧 SHA，重新构建并复验相关用例。媒体投影、三模态验收和性能另行签收，P2 不申报整题入围。
