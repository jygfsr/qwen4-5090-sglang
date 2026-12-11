# 单张 RTX 5090 上把 Qwen4-35B-A3B-NVFP4 从 97 调到 164 tok/s

在 32GB 显存的 RTX 5090 上部署 `RadixArk/Qwen4-35B-A3B-NVFP4`，用 SGLang + NEXTN 投机解码，**保住 256K 上下文**的同时把中文单流解码从 97 提到 164 tok/s，并发 2 合计 392 tok/s。

方案源自社区项目 [Elise](https://github.com/Joshua8-AI/elise)（Apache-2.0），本仓库记录在本机的实测过程、中文场景的两处针对性修正，以及可直接复用的启动脚本与热词表。

## 硬件与软件

| 项目 | 配置 |
|---|---|
| GPU | RTX 5090 D，32GB，SM120 |
| 内存 / CPU | 96GB DDR5 / Ultra 7 265K |
| 驱动 / CUDA | 621.14 / CUDA 13.0 |
| 引擎 | SGLang `0.5.24.dev1+gcd1dc28`（`lmsysorg/sglang:qwen4`） |
| 权重 | `RadixArk/Qwen4-35B-A3B-NVFP4`，43.7GB |
| 操作系统 | Windows 11 + Docker Desktop（WSL2） |

## 结果

测试口径：中文随笔，2048 token，流式统计全程解码均值（不含首 token）。

| 配置 | 单流 tok/s | 接受长度 | KV 池 |
|---|---|---|---|
| 原始生产配置（无投机，mem-fraction 0.92） | 97.4 | — | 362,496 |
| + NEXTN 3/4 + 英文热词表（原镜像） | 120.3 | 1.275 | 105,984 |
| 换 Elise 镜像 + 3/4 + 英文表 | 146.9 | 1.30 | 262,144 |
| Elise 镜像 + 3/4 + **中文热词表** | 144.8 | 1.475 | 262,144 |
| Elise 镜像 + 3/2 + 中文表 | 154.7 | 1.35 | 262,144 |
| **Elise 镜像 + 2/1 + 中文表（最终）** | **164.4** | 1.35 | 262,144 |
| Elise 镜像 + 3/3 + 中文表 | 145.0 | — | 262,144 |
| `--fp4-gemm-backend flashinfer_cudnn` | 145.1 | — | 262,144 |

并发 2 合计从 168 → **391.9 tok/s**；启动 6.8 分钟；容器内存 32.7 → 29.95 GiB；空闲 CPU 从 111% → 1.5%。

## 五条关键结论

1. **投机深度越浅越快。** 直觉是 3 步草稿摊薄权重读，实测 2 token/1 步比 3/4 快 14%。原因是 30 层 Gated DeltaNet 的 verify 开销重，4 个 token 验证一步的成本超过了省下的一次权重读。
2. **热词表本身就是加速项。** 草稿头只对表内 32K token 打分，表内覆盖决定草稿成本。同一配置去掉热词表从 120 掉到 100。
3. **英文热词表在中文上几乎失效。** 原表 32,759 个 id 里只有 323 个（1.0%）含汉字，`解码`、`上下文`、`容器` 全在表外。重建后语料覆盖率 48.8% → 87%，接受长度 1.30 → 1.475。
4. **换镜像值 26%。** 上游两个 PR（SM120 NVFP4 解码内核、精简权重加载）加 5 个内存补丁，把视觉塔权重、token embedding、MTP 头约 2.8GB 挪到主机内存，KV 池从被压到 200,960 恢复到 262,144。构建只需 10 秒，无编译。
5. **中文接受长度天花板约 1.5，英文 2.075。** 这是模型对中文的预测难度决定的，不是配置问题，不要再往这里投入。

## 复现

```powershell
# 1. 构建镜像（在原版镜像上打上游补丁 + 覆盖 5 个 py 文件）
docker build -t sglang-qwen4:p2 --build-arg WITH_55317=1 build
docker build -f build/Dockerfile.elise -t sglang-qwen4:elise12 build

# 2. 启动
.\scripts\start-qwen4-nextn.ps1 start -Elise -MemFraction 0.97 `
  -TokenMap /frspec/frspec_zh32k.pt -DraftTokens 2 -NumSteps 1 -TokW 2

# 3. 测速
.\scripts\stream-bench.ps1 -Port 30001 -MaxTokens 2048 -Thinking:$false

# 4. OCR（多模态只用于文字识别）
.\scripts\ocr.ps1 -Path D:\扫描\a.png
```

`build/` 里的两个 Dockerfile 依赖上游 [elise](https://github.com/Joshua8-AI/elise) 仓库的 `patches/` 与 `elise/` 目录，请一并取用。

## 中文热词表

热词表是 32,768 项的 token id 列表，由 `tools/build_frspec_zh.py` 生成：

- 基础：原英文表的 32,759 条中的绝大部分（保留 99.8%，确保 ASCII、代码、JSON、工具调用结构 token 不丢）
- 新增：从语料里按频次取的中文高频 token

仓库里放的是 `frspec/frspec_zh_sample.pt`，**用仓库自带的 `corpus/sample-zh.txt`（约 1,400 token 的中性演示语料）生成**，仅为证明流程可跑通：新增 88 条中文 token，覆盖率 35.5% → 61.0%。

实测 164 tok/s 那次用的是另一张表：语料约 3.3 万 token，新增 1,535 条中文 token，覆盖率 48.8% → 87.0%，接受长度 1.30 → 1.475。那张表由作者用自己的中文材料生成，**不随仓库发布**——热词表反查可还原出高频用词，会暴露语料的题材与领域。

所以正确用法是自己生成一张：

```bash
python tools/build_frspec_zh.py /models/Qwen4-35B-A3B-NVFP4 你的语料.txt frspec/frspec_32k.pt frspec/frspec_zh32k.pt
```

脚本会打印新旧两版表在语料上的覆盖率，覆盖率越高、接受长度越长。语料换成你真实写作与提问的文字，10 万字以上更稳。英文任务为主时改回 `-TokenMap /frspec/frspec_32k.pt`。

## 两个已验证的结论

- **官方 12-07 的 MTP 更新已经在权重里。** 官方 README 说 MTP 模块更新过、主干未变；逐分片哈希比对确认本地 NVFP4 包就是 12-07 版，且包里 31 个 `mtp.*` 张量是 BF16 原样拷贝，与官方 BF16 仓库逐张量 `torch.equal` 全等。所以那档预期收益已含在 164 tok/s 里，不存在"再拼一次"的动作。
- **16.8MP 大图不 OOM。** 原版镜像 8MP 以上会炸，Elise 镜像的开图切片补丁把这个问题解决了：4096×4096（16.8MP）冷态 15.9 s、热态 2.1 s，显存峰值 29.6/32 GB；超上限的 25.2MP、33.6MP 自动降采样后仍正确识别。A3 300dpi 扫描件（约 17.4MP）可直接送。

## 已知未做

- **Triton fused MoE 仍报 `Using default MoE kernel config`**：SM120 专用调优表缺失，属内核层，命令行无解。

## 附带的两个运维修正

- `--sleep-on-idle`：调度器空闲时不再忙轮询，CPU 从 111% 降到 1.5%。
- `--watchdog-timeout 1800`：默认 300 秒会在长 prefill 时误杀服务。

## 致谢与许可

思路与补丁来自 [Jim Smith 的 Elise](https://joshua8.ai/qwen4-elise-rtx-5090/)、[John Pezzulli 的 Penny Royal](https://github.com/jpezzulli/sglang-rtxpro6000) 与 [Elsa](https://github.com/jhsmith409/sglang-elsa)。本仓库的脚本、热词表构建工具与实验记录以 Apache-2.0 发布；`build/` 下的 Dockerfile 与上游补丁遵循其原作者许可。