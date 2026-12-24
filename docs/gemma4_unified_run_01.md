# Gemma4 Unified 12B 第一次实验记录

2026-12-24，InfiniLM 基线 6e7f58a。按[实验方案](gemma4_unified_p0_p2.md)执行，按时间顺序记录，最终结果以[验收报告](gemma4_unified_change_report.md)为准。远程持久化目录为 /data/gemma4-p0。

| 检查 | 结果 | 证据 |
|---|---|---|
| P0-01 C550 环境 | BLOCKED | device.log、torch.cuda.get_device_name() 均为 Mars X203，单卡 64 GiB，HPCC 3.8.2.5。缺 xmake 和 MACA 目录 |
| P0-02 输入 | 20 条完成，生成待验证 | Transformers 5.20.2，torch 2.10.0+mars3.8.2.2。refs/inputs.json SHA256 1afbbc3d103c708a2c6f100a4e3dff2749316eba6a8faa7010afa7a6b9f087d0 |
| P1-02 元数据 | 全部 677 项名称、shape、BF16 符合预期 | audit.json 记录 666 个文本参数及缓冲区、11 个媒体张量。只读文件头，未证明文件完整或权重加载成功 |

[模型来源](https://modelscope.cn/models/google/gemma-4-12B-it) 的 files.json 记录单文件 model.safetensors，预期大小 23919549408 字节，SHA256 为 5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d。核实 download.log 与完整文件后再认定下载完成。run_reference.sh 等待下载进程退出且哈希匹配后才启动两次 HF 生成。检查 reference.log 和 verified_hf 目录下两份 JSONL 的内容及数量。X203 只用于 HF 参考。

复现命令在远程实验目录运行。

```bash
python test/models/gemma4_unified/checkpoint_audit.py model >audit.json
python test/models/gemma4_unified/hf_reference.py model gemma4_eval_package/assets/text_prompts.json refs --inputs-only
```

本次新增测试工具，未修改公共推理逻辑或子模块。仍需 C550 实机构建、算子矩阵、模型接入、严格加载、文本推理与回归。

## 第二次检查（同一实验目录）

用户指定将当前 X203 作为 C550 目标环境，后续使用该设备开展验收。上方初始硬件阻塞已解除。实际设备报告为 Mars X203，HPCC 3.8.2.5，编译器 /opt/hpcc/htgpu_llvm/bin/htcc。目标环境约定不代表已验证 MACA provider。

- P1-01 独立 UnifiedConfig 解析器已在本地 clang++ 和远端 g++ 编译运行。config.log 为 PASS。检查真实 48 层、交换层序和 8 个非法配置。尚未证明模型工厂实例化。
- P1-03 在内置延迟映射表增加一项，保持用户覆盖机制。Gemma4UnifiedProcessor 继承 BasicLLMProcessor，调用官方 AutoProcessor.apply_chat_template，字符串转为结构化文本，媒体请求在投影上线前报错。远端 processor.log 为 4 passed。两种输入格式均对比 20 条 HF IDs 与 mask，并核验模板渲染再分词。独立运行时使用 processor_check.py 隔离 SchedulerOutput 和 StaticSchedulerOutput 类型依赖。未运行调度器或服务。现有 test/service/test_processor_contracts.py 本地 10 passed。
- P0-03 attention.log 记录 PyTorch BF16 设备探测。B=1、16 Q 头，1025 token prefill 接单步 decode，与 1026 token 一次性重算对照。8 KV × 256、窗口 1024 和 1 KV × 512、全局两组最大绝对误差均为 0.0078125，均通过 torch.testing.assert_close 默认 BF16 容差。仅验证 eager 运算组合和缓存写入，不覆盖 RoPE、InfiniOps 或整网驻留。

复现独立配置测试和设备探测的远程命令如下。

```bash
g++ -std=c++17 -I/opt/conda/include -Icsrc/models/gemma4_unified csrc/models/gemma4_unified/gemma4_unified_config.cpp test/models/gemma4_unified/config_test.cpp -o config_test
./config_test model/config.json
python test/models/gemma4_unified/attention_probe.py
MODEL_DIR=$PWD/model RUN=$PWD/refs PYTHONPATH=$PWD/python python processor_check.py
```

## 原生设备接入与构建

- 远端 ARM64，HPCC 3.8.2.5。xmake 3.1.3 官方源码包经 release SHA256 校验后编译至 tools。默认文件描述符上限 1073741816 导致 xmake poller 失败，构建子进程设置 `ulimit -Sn 4096`。设置 CPLUS_INCLUDE_PATH 指向 HPCC include 和 cu-bridge/include。
- 按 InfiniCore 78bdc99 锁定的源码构建 InfiniRT 95996f3（WITH_MARS 和主机 I/O）、InfiniOps 7ccd782（WITH_MARS）和 InfiniCCL eed517b（OpenMPI，仅单卡、不依赖跨卡集合通信）。安装到 /data/gemma4-p0/prefix/lib64。实测 libinfiniops.so 链接 HPCC hcruntime、hcblas 和 hcblasLt。日志 rt.log、mars.log、ccl2.log。未改子模块代码。
- 远端未能直接拉取完整 JSON 子模块，当前构建使用 nlohmann_json 3.12.0 的头文件发行包。InfiniOps 通过 CMake FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON 指向同版本依赖。正式合并前需在锁定的完整工作树重复构建。
- 公共改动仅扩展已有设备枚举和可选项。InfiniRT 已提供 kMars，原 ContextImpl 未初始化它，导致该设备查询恒为零。现通过 ContextImpl、pybind、Python device、BaseConfig 和 ModelRunner 接入 mars 名称，显式启用参数为 `--device mars`。原 metax 映射不变。相关文件可作为独立设备支持补丁撤销。没有为模型增加全局分支。

## Mars 算子补充和原生 attention 验证

默认 Mars 构建的 InfiniOps 没有导出 InfiniLM 编译所需的 Argmax 和部分其他接口，第一次扩展编译在 request_sampling.cpp 失败。后续在远端独立 InfiniOps 源码目录 7ccd782 增加 [Mars 设备特化补丁](gemma4_unified/mars-provider.patch)，复用该仓库已有的 CudaArgmax 和三角掩码实现。主仓库子模块指针没有变化。该补丁仍需单独通过 InfiniOps review 与测试。

在干净的对应 InfiniOps 版本中应用补丁。以下命令从 InfiniLM 根目录执行，OPS_SRC 为独立 InfiniOps 工作树，RUN 为实验目录。部署脚本使用 [裁剪配置](gemma4_unified/mars-greedy.json.in) 中的 public_api_only 保留非必需符号，不能将它们记为可执行算子。

```bash
git -C "$OPS_SRC" apply "$PWD/docs/gemma4_unified/mars-provider.patch"
cp docs/gemma4_unified/mars-greedy.json.in "$RUN/mars-greedy.json"
cmake -S "$OPS_SRC" -B "$RUN/build-mars" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
  -DCMAKE_PREFIX_PATH="$INFINI_ROOT" -DCMAKE_BUILD_TYPE=Release \
  -DWITH_MARS=ON -DINFINI_OPS_OPS="$RUN/mars-greedy.json"
cmake --build "$RUN/build-mars" -j8
cmake --install "$RUN/build-mars"
```

- 原生模型用注册宏接入，checkpoint 名称为恒等映射，677 个参数及缓冲区均按原名绑定。输出投影直接使用 embedding，保留两类 KV 几何。当前前向范围为 Mars、BF16、TP1、静态单行、eager、纯文本。设备侧使用 InfiniOps Embedding、Gemm 及 HPCC 模型内部 kernel。syntax2.log 显示四个 C++ 文件语法检查通过，attention.cu 已用 htcc 编译。
- test_attention.py 将同一份 HPCC 设备代码通过测试桥调用。输入为 BF16 合成的 Q/K/V，按累计长度 1023、1024、1025、1026、1027、1028、1029、2048、2049、2050、2051、2052 分段写入。对照 Transformers 5.20.2 的 apply_rotary_pos_emb 和 eager_attention_forward。p-RoPE 在半维度频率尾部补零。V 缓存逐元素精确相等。当前设备实现用 FP32 在线 softmax，HF 在乘 V 前将概率转换成 BF16，容差为相对 L2 小于 0.01。
- probe.log 显示 2 passed。每组 12 个检查点，滑窗最大相对 L2 为 0.00259394，全局为 0.00268385。此处不含真实权重下的 Q/K/V 投影、归一化或最终 token 验证。

```bash
d=csrc/models/gemma4_unified
t=test/models/gemma4_unified
htcc -std=c++17 -O3 -fPIC -c "$d/gemma4_unified_attention.cu" -o "$RUN/attention.o"
g++ -O2 -std=c++17 -shared -fPIC $(python -m pybind11 --includes) -I"$d" \
  "$t/attention_bridge.cpp" "$RUN/attention.o" -L"$HPCC_PATH/lib" -lhcruntime \
  -o "$RUN/_gemma4_probe$(python3-config --extension-suffix)"
PYTHONPATH="$RUN:$PYTHONPATH" python -m pytest -sq "$t/test_attention.py"
```

## 原生推理与回归进展

上述记录按时间追加。后续实验均以 X203 单卡作为指定目标，未实测其他硬件。远端执行前进入 /data/gemma4-p0 并运行 `source env.sh`。构建脚本 compile.sh 在 native 目录依次执行 xmake build 和 install，目标为 infinilm_runtime、_infinilm。构建 HPCC kernel 依赖 HPCC_PATH，缺失时该模型前向会显式报错。

| 验证 | 结果与边界 |
|---|---|
| 模型注册 | 真实配置构造 InferEngine，识别 gemma4_unified，677 个键。须在 load_model_state_dict_by_file 完成后读取引擎缓存 |
| processor | proc-native.log 中原生扩展环境 4 passed。20 条输入的两种消息格式均核对过 |
| 小模型 | 2 层 40 项合成权重，生成 2913、1179、241、241。第 2 步与重算 top-1 均为 1179，logits 最大绝对差 0 |
| 既有模型 | llama2.log 记录 Mars 缺 separate_table_rope。将 kMars 加入现有合并表 RoPE 设备列表。compile5.log 构建通过，llama3.log 中随机两层 Llama 的 HF 和原生 greedy 均为 121、121、440、426 |
| 精度修订 | compile6.log 重新链接。对照 Transformers 5.20.2 的 gemma4_unified/modeling_gemma4_unified.py 中 eager_attention_forward，第二遍计算归一化概率并在乘 V 前转换为 BF16。上节 probe.log 为修订前记录 |

HF 参考使用 use_cache=False 全前缀重算，绕开本环境 PyTorch 在 Llama 动态缓存首次拼接空张量时的维度异常。候选仍使用真实静态 KV cache。两端 BF16，单行，greedy，最多生成 256 token。参考重复两次，按 ID 对照输入、mask、所有新增 token 与停止原因。复现实验时 RUN 选空目录，避免覆盖已有结果。

```bash
export MODEL_DIR=$PWD/model RUN=$PWD/verified_hf
t=native/test/models/gemma4_unified
prompts=gemma4_eval_package/assets/text_prompts.json
python -m pytest -q "$t/test_checkpoint.py"
python "$t/hf_reference.py" model "$prompts" "$RUN"
python "$t/test_text_infer.py" model "$prompts" "$RUN"
python -m pytest -q "$t/test_text_infer.py"
python "$t/test_cache.py"
python -m pytest -sq "$t/test_cache.py"
```

probe2.log 的两项测试通过，滑窗与全局各 12 个检查点，最大相对 L2 分别为 0.00012953 和 0.00053542。visibility.log 的两项等分注意力测试也通过。在绝对位置 1024，设置位置 0 和 1 的 V 在不同通道非零，滑窗只保留后者，全局保留两者。logprobs.log 中现有 test/llm/test_prompt_logprobs.py 通过 1 项。

## 12B 实测结果（2026-12-24）

权重文件实测 23919549408 字节，SHA256 与上文一致。native-run.log 中 checkpoint 正负例 7 passed，加载 677 个键，检查 48 层 BF16 缓存位于 mars:0。verified_hf/comparison.json 为 20/20。hf.jsonl、repeat.jsonl、native.jsonl 三份文件的 SHA256 均为 535fd8731a987dc7a3c5c36be2ebcdef3e9a0e8bc2462c34b195c3e67902ddaa。

cache-run.log 中 1 passed，含首次 prefill、32 步强制输入和 A→B→A。verified_hf/cache.json 显示 33 个位置的 HF 重算、原生重算和缓存解码 top-1 全部一致。缓存相对 HF 最大 logits 相对 L2 为 8.1662%（第 11 步），相对原生重算最大为 7.2998%（第 21 步）。测试断言 top-1，数值差异仍待定位。主机仅读出最终 logits 做诊断，没有将检查结果送回前向。

官方 HTTP 脚本实测 20/20，0 失败，见 verified_hf/official_text.json 和 server.log。服务使用本机回环地址，验收后已关闭。复现时在两个终端分别执行以下命令。

```bash
python -u native/python/infinilm/server/inference_server.py --model "$PWD/model" --device mars --max-cache-len 4096 --max-batch-size 1 --max-new-tokens 256 --tp 1 --temperature 0 --top-k 1 --host 127.0.0.1 --port 18000
python native/gemma4_eval_package/scripts/run_text_correctness.py --api-url http://127.0.0.1:18000/v1 --model model --prompts gemma4_eval_package/assets/text_prompts.json --output verified_hf/official_text.json
```
