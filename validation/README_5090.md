# RTX 5090 模型质量验证

目标是选择最终在 Mac Mini 64GB 上运行的 GGUF 模型。5090 只用于对比模型质量与
量化损失，不用它推断 Mac 上的实际速度。

## 候选与关键修正

`Qwen3.8-27B` 已在 Hugging Face 发布，bartowski GGUF 仓库提供单文件 Q4_K_M
（约 17.77GB）和 Q6_K（约 23.46GB）。四个模型会顺序加载到同一个端口，不会
同时占用显存：

1. Qwen3.8-27B Q4_K_M
2. Qwen3.8-27B Q6_K
3. Qwen3.6-35B-A3B Q4_K_M
4. Qwen3-14B Q4_K_M

首轮统一 8K context、temperature 0.15、top_p 0.85、seed 42、关闭 thinking。先比较
回答质量；长上下文和 thinking 模式应作为第二轮独立实验，不能混入首轮排名。

## 5090 环境

本次测试主机已配置为本机 SSH 别名 `rag5090`：

```bash
ssh rag5090
```

推荐 Ubuntu 24.04、NVIDIA 驱动和 CUDA 12.x。编译近期版本 llama.cpp：

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git libcurl4-openssl-dev
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DLLAMA_CURL=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release -j \
  --target llama-server llama-cli
export PATH="$PWD/llama.cpp/build/bin:$PATH"
```

同步本仓库到 5090 后：

```bash
uv sync
uv run python scripts/validate_5090.py check
nvidia-smi
```

模型由 `llama-server -hf ...` 首次运行时下载。四个量化文件合计约 73GB，请至少预留
100GB 磁盘和稳定网络；也可以提前设置 `HF_HOME` 到大容量磁盘。

云平台代理若不兼容 llama.cpp 内置下载器，可先将配置中的 `gguf_file` 下载到同一
目录，再加 `--model-dir` 从本地加载：

```bash
uv run python scripts/validate_5090.py run --model-dir /data/models
```

本次 SeeTacloud 主机使用国内镜像和数据盘下载：

```bash
cd /root/autodl-tmp/models
aria2c -c -x 16 -s 16 -k 1M --file-allocation=none \
  -o Qwen3.8-27B-Q4_K_M.gguf \
  'https://hf-mirror.com/bartowski/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-Q4_K_M.gguf?download=true'
```

直接以前台服务调用已下载的 GGUF：

```bash
export LD_LIBRARY_PATH=/root/autodl-tmp/cuda13/lib:/root/autodl-tmp/cuda13/lib64:/root/autodl-tmp/cuda13/targets/x86_64-linux/lib
/root/autodl-tmp/llama.cpp/build/bin/llama-server \
  --model /root/autodl-tmp/models/Qwen3.8-27B-Q4_K_M.gguf \
  --alias qwen3.8-27b-q4_k_m --host 127.0.0.1 --port 8080 \
  -ngl 999 --ctx-size 8192 --parallel 1 --metrics --reasoning off
```

另开一个 SSH 终端，通过 OpenAI 兼容接口请求：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b-q4_k_m","messages":[{"role":"user","content":"解释净息差下降对银行利润的影响。"}],"temperature":0.15,"max_tokens":512}'
```

## 执行

先跑小模型做冒烟测试：

```bash
uv run python scripts/validate_5090.py run --models qwen3-14b-q4_k_m
```

如只需验证下载、GPU offload 和接口，可把冒烟测试限制为一道题，并使用独立输出目录：

```bash
uv run python scripts/validate_5090.py run --models qwen3-14b-q4_k_m \
  --limit 1 --output validation_results/smoke
```

确认结果正常后运行全部候选：

```bash
uv run python scripts/validate_5090.py run
```

每道题完成后立即追加到 JSONL。中断后重新执行同一命令会跳过成功结果。失败题不会
标记为完成，因此会自动重试。服务器日志和结果位于 `validation_results/5090/`。

若 Q6 因 KV cache 触发 OOM，先保持量化不变，把该模型的 `context_size` 从 8192
降至 4096；不要通过减少 GPU offload 来伪装成同条件对比。

## 盲评

生成隐藏模型身份的评分表：

```bash
uv run python scripts/score_5090.py
```

用 Excel/Numbers 填写四项 1–5 分和幻觉标记：准确性、完整性、依据约束、表达清晰度，
以及 `hallucination_0_or_1`。评分时不要打开 `.mapping.json`。完成后汇总：

```bash
uv run python scripts/score_5090.py --summarize
```

推荐门槛：平均质量至少 4.0/5.0、幻觉率低于 10%。若 27B Q6 比 Q4 的平均质量提升
不足 5%，再结合 Mac 实测决定是否值得多占内存。

## 第二轮

首轮选出两个模型后再做：

- 对关键幻觉题运行 `--trials 3`，观察稳定性；
- 分别测 32K、64K context，记录 OOM 与信息召回；
- 在 Mac Mini 上复测 tok/s、首 token 延迟、内存压力和 swap。
