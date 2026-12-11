<#
  生产启动脚本（Elise 配方）：Qwen4-35B-A3B-NVFP4 + NEXTN 投机解码 + FR-Spec 32K 热词表
  参考 Joshua8-AI/elise 1.2 在单张 5090 上的配置，按本机 256K 上下文 / 并发 2 收窄。

  用法：
    .\start-qwen4-nextn.ps1 start      # 启动（约 8-10 分钟，首次含 JIT 编译）
    .\start-qwen4-nextn.ps1 stop
    .\start-qwen4-nextn.ps1 status
    .\start-qwen4-nextn.ps1 bench      # 2048 token 流式测速 + 投机接受率
    .\start-qwen4-nextn.ps1 rollback   # 退回旧配置 D:\qwen4\start-qwen4.ps1
#>
param(
  [ValidateSet('start','stop','status','bench','logs','rollback')]
  [string]$Action = 'start',
  [int]$ContextLength = 262144,
  [double]$MemFraction = 0.95,
  [int]$MaxRunningRequests = 2,
  [int]$MaxTotalTokens = 262144,
  [int]$ChunkedPrefill = 4096,
  [switch]$NoTokenMap,
  [switch]$NoSpec,
  [switch]$Elise,
  [string]$Image = '',
  [string]$TokenMap = '/frspec/frspec_32k.pt',
  [string]$Fp4 = '',
  [int]$DraftTokens = 4,
  [int]$NumSteps = 3,
  [int]$TokW = 4
)

$docker    = 'C:\Program Files\Docker\Docker\resources\bin\docker.exe'
$nvidiaSmi = 'C:\Windows\System32\nvidia-smi.exe'
$name      = 'sglang-qwen4'
$modelDir  = '/models/Qwen4-35B-A3B-NVFP4'

function Test-Ready {
  try {
    $null = Invoke-RestMethod 'http://127.0.0.1:30001/v1/models' -TimeoutSec 5
    return $true
  } catch { return $false }
}

switch ($Action) {

  'start' {
    $running = & $docker ps -q --filter "name=^$name$"
    if ($running) {
      Write-Host "容器已在运行，先停止..." -ForegroundColor Yellow
      & $docker rm -f $name | Out-Null
    }
    $existing = & $docker ps -aq --filter "name=^$name$"
    if ($existing) { & $docker rm -f $name | Out-Null }

    $mambaSlots = $MaxRunningRequests * 3
    $img = if ($Image) { $Image } elseif ($Elise) { 'sglang-qwen4:elise12' } else { 'lmsysorg/sglang:qwen4' }

    $extraEnv = @()
    if ($Elise) {
      $extraEnv = @(
        '-e','SGLANG_VIT_LEAN_MIN_PATCHES=16384',
        '-e','SGLANG_QWEN4_OFFLOAD_TOKEN_EMBED=1',
        '-e','SGLANG_MTP_DROP_OWN_HEAD=1',
        '-e','SGLANG_VIT_STREAM_WEIGHTS=1',
        '-e','SGLANG_ELISE_TRIM_ROPE=1',
        '-e','MAX_JOBS=8'
      )
    }

    $runArgs = @(
      'run','-d','--name',$name,
      '--gpus','all','--ipc=host','--shm-size','16g',
      '-p','30001:30000',
      '-v','D:\ai\models:/models',
      '-v','D:\qwen4\frspec:/frspec:ro',
      '-v','qwen4-sglang-cache:/root/.cache/sglang',
      '-e','SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1',
      '-e','NUMPY_MADVISE_HUGEPAGE=0',
      '-e','SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0',
      '-e','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
      '--restart','unless-stopped',
      $img,
      'python3','-m','sglang.launch_server',
      "--model-path=$modelDir",
      '--served-model-name','Qwen4-35B-A3B',
      '--host','0.0.0.0','--port','30000',
      '--trust-remote-code',
      "--context-length=$ContextLength",
      "--max-total-tokens=$MaxTotalTokens",
      '--qsa-indexer-dtype','fp8_e4m3',
      '--linear-attn-prefill-backend','flashinfer',
      '--linear-attn-decode-backend','flashinfer',
      '--mamba-ssm-dtype','bfloat16',
      '--ple-offload-embedding','--ple-offload-backend','pinned',
      "--mem-fraction-static=$MemFraction",
      "--max-running-requests=$MaxRunningRequests",
      "--chunked-prefill-size=$ChunkedPrefill",
      '--speculative-algorithm','NEXTN',
      '--speculative-num-steps',"$NumSteps",
      '--speculative-eagle-topk','1',
      '--speculative-num-draft-tokens',"$DraftTokens",
      '--speculative-token-map',$TokenMap,
      '--enable-linear-replayssm-spec',
      '--mamba-radix-cache-strategy','extra_buffer_lazy',
      "--max-mamba-cache-size=$mambaSlots",
      '--disable-prefill-cuda-graph',
      '--image-processor-backend','pil',
      '--mm-attention-backend','fa4',
      '--sleep-on-idle',
      '--watchdog-timeout','1800',
      '--enable-metrics',
      '--tokenizer-worker-num',"$TokW",'--detokenizer-worker-num',"$TokW",
      '--tool-call-parser','qwen4','--reasoning-parser','qwen4',
      '--default-chat-template-kwargs={"enable_thinking": false}'
    )
    function Remove-Arg([string[]]$arr, [string]$name, [switch]$Pair) {
      $i = [array]::IndexOf($arr, $name)
      if ($i -lt 0) { return $arr }
      $n = if ($Pair) { 2 } else { 1 }
      return @($arr[0..($i-1)]) + @($arr[($i+$n)..($arr.Count-1)])
    }
    if ($extraEnv.Count -gt 0) {
      $i = [array]::IndexOf($runArgs, $img)
      $runArgs = @($runArgs[0..($i-1)]) + $extraEnv + @($runArgs[$i..($runArgs.Count-1)])
    }
    if ($Fp4) { $runArgs = $runArgs + @('--fp4-gemm-backend', $Fp4) }
    if ($NoTokenMap) { $runArgs = Remove-Arg $runArgs '--speculative-token-map' -Pair }
    if ($NoSpec) {
      foreach ($p in '--speculative-algorithm','--speculative-num-steps','--speculative-eagle-topk','--speculative-num-draft-tokens') {
        $runArgs = Remove-Arg $runArgs $p -Pair
      }
      $runArgs = Remove-Arg $runArgs '--enable-linear-replayssm-spec'
    }

    & $docker @runArgs
    Write-Host "已启动，等待就绪（首次含 JIT，可能 10 分钟以上）..." -ForegroundColor Cyan
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalMinutes -lt 25) {
      Start-Sleep -Seconds 15
      $st = & $docker inspect -f '{{.State.Status}}' $name
      if ($st -ne 'running') {
        Write-Host "容器已退出（$st），看日志：" -ForegroundColor Red
        & $docker logs --tail 40 $name
        return
      }
      if (Test-Ready) {
        Write-Host ("就绪，用时 {0:N1} 分钟" -f $sw.Elapsed.TotalMinutes) -ForegroundColor Green
        & $nvidiaSmi --query-gpu=memory.used --format=csv,noheader
        return
      }
    }
    Write-Host "超时未就绪，日志尾部：" -ForegroundColor Yellow
    & $docker logs --tail 30 $name
  }

  'stop' { & $docker rm -f $name | Out-Null; Write-Host '已停止并删除容器' }

  'rollback' {
    & $docker rm -f $name | Out-Null
    Write-Host '已删除新配置容器，用旧脚本启动：D:\qwen4\start-qwen4.ps1 start' -ForegroundColor Yellow
  }

  'status' {
    & $docker ps -a --filter "name=^$name$" --format "{{.Names}}  {{.Status}}  {{.Ports}}"
    '就绪: ' + (Test-Ready)
    & $nvidiaSmi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
  }

  'logs' { & $docker logs --tail 60 $name }

  'bench' {
    $body = @{
      model='Qwen4-35B-A3B'
      messages=@(@{role='user'; content='写一篇关于黄河流域生态保护的随笔，要求语句连贯、有具体细节，不要标题。'})
      max_tokens=2048; temperature=0.7
      chat_template_kwargs=@{enable_thinking=$false}
      stream=$true
    } | ConvertTo-Json -Depth 8 -Compress

    $sw=[Diagnostics.Stopwatch]::StartNew()
    $resp = Invoke-WebRequest 'http://127.0.0.1:30001/v1/chat/completions' -Method Post `
      -Body $body -ContentType 'application/json' -TimeoutSec 600
    $lines = $resp.Content -split "`n" | Where-Object { $_ -match '^data: ' }
    $tokens = 0; $first = $null; $chunks = 0
    foreach ($l in $lines) {
      $payload = $l -replace '^data: ',''
      if ($payload.Trim() -eq '[DONE]') { continue }
      try { $o = $payload | ConvertFrom-Json } catch { continue }
      $d = $o.choices[0].delta.content
      if ($d) {
        if (-not $first) { $first = $sw.Elapsed.TotalSeconds }
        $tokens++; $chunks++
      }
    }
    $total = $sw.Elapsed.TotalSeconds
    'chunk 数 {0}  首字 {1:N2}s  总 {2:N2}s  约 {3:N1} tok/s' -f $chunks,$first,$total,(($chunks-1)/[math]::Max(0.01,$total-$first))

    try {
      $m = Invoke-WebRequest 'http://127.0.0.1:30001/metrics' -TimeoutSec 10 -UseBasicParsing
      ($m.Content -split "`n" | Select-String 'spec_accept|spec_verify|num_running_reqs ') | ForEach-Object { $_.Line.Trim() } | Select-Object -First 6
    } catch { 'metrics 不可用' }
  }
}



