# ============================================================
#  Qwen4-35B-A3B-NVFP4  /  SGLang  /  RTX 5090 D 32GB
#  定档（2026-12-10 傍晚，按 SGLang 官方 cookbook 配方校准）
#    prefill 2638 tok/s（33K 输入） · 解码 89 tok/s · KV 池 377,280 token
#    关键：--qsa-indexer-dtype fp8_e4m3 把 KV 池从 287K 抬到 377K，
#          两条 170K 会话终于能并发。
#
#  用法：
#    .\start-qwen4.ps1 start     # 定档配置（官方配方内核，推荐）
#    .\start-qwen4.ps1 triton    # 回退：纯 Triton 内核（老配置，出问题时的保险）
#    .\start-qwen4.ps1 dflash    # DFlash2 投机（解码约 +18%，并发只剩 1、显存零余量）
#    .\start-qwen4.ps1 stop      # 停止
#    .\start-qwen4.ps1 status    # 看状态与 KV 池
#    .\start-qwen4.ps1 bench     # 跑一次测速
#    .\start-qwen4.ps1 vllm      # 回滚到 Qwen3.8-27B (vLLM, 30000)
# ============================================================
param(
  [ValidateSet('start','triton','dflash','stop','status','bench','vllm')]
  [string]$Action = 'status',
  [int]$ContextLength = 262144,
  [double]$MemFraction = 0.92,
  [int]$MaxRunningRequests = 2,
  [int]$ChunkedPrefill = 4096
)

$Container  = 'sglang-qwen4'
$Port       = 30001
$Model      = 'Qwen4-35B-A3B'
$DflashPath = '/models/Qwen4-35B-A3B-DFlash2'

function Get-DockerPath {
  $p = 'C:\Program Files\Docker\Docker\resources\bin\docker.exe'
  if (Test-Path $p) { return $p }
  return 'docker'
}

function Wait-Ready([int]$TimeoutSec = 1200) {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
    try { $null = Invoke-WebRequest "http://127.0.0.1:$Port/v1/models" -UseBasicParsing -TimeoutSec 3; return $true } catch { Start-Sleep -Seconds 10 }
  }
  return $false
}

function Invoke-Launch([string[]]$ExtraArgs, [double]$Mem) {
  $docker = Get-DockerPath
  & $docker rm -f $Container 2>$null | Out-Null
  $base = @(
    'run','-d','--name',$Container,'--gpus','all','--ipc=host','--shm-size','16g',
    '-p',"${Port}:30000",'-v','D:\ai\models:/models',
    # 关键：持久化 FlashInfer autotune 结果 + Triton 编译内核。
    # 没有这个目录时每次重建都重新调优（4 分钟），且调优受测量噪声影响，
    # 会随机选到不同的内核配置 —— 这就是同一配置跑出 122/87/66/14.8 的真因。
    # 用命名卷而不是 Windows 目录绑定：投机树的 JIT 编译要做"目录原子改名"，
    # 9p/virtiofs 绑定挂载会报 PermissionError，命名卷（仍在 D 盘 vhdx 里）不会。
    '-v','qwen4-sglang-cache:/root/.cache/sglang','--restart','unless-stopped',
    'lmsysorg/sglang:qwen4','python3','-m','sglang.launch_server',
    '--model-path','/models/Qwen4-35B-A3B-NVFP4','--served-model-name',$Model,
    '--host','0.0.0.0','--port','30000','--trust-remote-code',
    '--context-length',"$ContextLength",
    '--ple-offload-embedding','--ple-offload-backend','pinned',
    '--mem-fraction-static',"$Mem",
    '--max-running-requests',"$MaxRunningRequests",
    '--tool-call-parser','qwen4','--reasoning-parser','qwen4',
    '--tokenizer-worker-num','4','--detokenizer-worker-num','4',
    '--chunked-prefill-size',"$ChunkedPrefill"
  )
  & $docker @base @ExtraArgs | Out-Null
  "容器已创建，等待加载（约 11-13 分钟）..."
  if (Wait-Ready) {
    (& $docker logs $Container 2>&1 | ForEach-Object { "$_" } |
      Select-String 'KV Cache is allocated|GDN kernel dispatcher' | Select-Object -Last 2 | ForEach-Object { $_.Line -replace '\s+',' ' })
    "就绪：http://127.0.0.1:$Port/v1"
  } else {
    "超时未就绪，执行 .\start-qwen4.ps1 status 查日志"
  }
}

$docker = Get-DockerPath

# 官方 cookbook 的快速线性注意力内核组合。
# 注意：必须 prefill / decode 分开指定，不能只写 --linear-attn-backend，
# 否则会走 no_buffer 分支并撞上 "page_size=1 vs QSA 强制 64" 的断言。
$cookbookKernels = @(
  '--qsa-indexer-dtype','fp8_e4m3',
  '--linear-attn-prefill-backend','flashinfer',
  '--linear-attn-decode-backend','flashinfer',
  '--mamba-ssm-dtype','bfloat16'
)

switch ($Action) {

  'start' {
    Invoke-Launch $cookbookKernels $MemFraction
  }

  'triton' {
    Invoke-Launch @() 0.89
  }

  'dflash' {
    # 坑：草稿占 1.29GB，Mamba 状态缓存会被压到只剩 1 个请求额度而崩溃，
    # 必须带 --mamba-ssm-dtype bfloat16 把状态减半。
    $spec = $cookbookKernels + @(
      '--speculative-algorithm','DFLASH',
      '--speculative-draft-model-path',$DflashPath,
      '--speculative-dflash-block-size','8',
      '--speculative-draft-kv-cache-dtype','bf16',
      '--speculative-use-block-verification'
    )
    Invoke-Launch $spec 0.88
  }

  'stop' { & $docker stop $Container | Out-Null; "已停止 $Container" }

  'status' {
    & $docker ps -a --filter "name=$Container" --format "{{.Names}}  {{.Status}}"
    & $docker logs $Container 2>&1 | ForEach-Object { "$_" } |
      Select-String -Pattern 'KV Cache is allocated|GDN kernel dispatcher|not enough memory|capped to 0' |
      Select-Object -Last 2 | ForEach-Object { $_.Line -replace '\s+',' ' }
    try { (Invoke-RestMethod "http://127.0.0.1:$Port/v1/models" -TimeoutSec 3).data.id } catch { "（服务未响应）" }
  }

  'bench' {
    # 必须直接计时 256 token 单次请求。
    # 早期用"640 减 64 差分"算速度，一旦长请求被 max_tokens 提前截断就会虚高。
    $u = @(@{role='user'; content='请连续输出数字，从1开始，用空格分隔。'})
    function Gen($n) {
      $b = @{model=$Model; messages=$u; max_tokens=$n; stream=$false; temperature=0.1} | ConvertTo-Json -Depth 6
      $t0 = Get-Date
      $r = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Body $b -ContentType 'application/json' -TimeoutSec 300
      @{ tok = $r.usage.completion_tokens; t = ((Get-Date) - $t0).TotalSeconds }
    }
    $null = Gen 32
    $v = 1..3 | ForEach-Object { $x = Gen 256; $x.tok / $x.t }
    ($v | ForEach-Object { "{0:N1}" -f $_ }) -join ' / '
    "纯解码 ≈ {0:N1} tok/s" -f ($v | Measure-Object -Average).Average
  }

  'vllm' {
    & $docker stop $Container 2>$null | Out-Null
    & $docker start vllm-qwen38-256k | Out-Null
    "已切回 vLLM / Qwen3.8-27B（端口 30000）"
  }
}