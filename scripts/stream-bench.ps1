# ============================================================
#  流式长文本测速
#  为什么要有这个：用"输出256个数字"测速会把首token、预填充、CUDA Graph 预热
#  全部平摊进平均值，长文本生成的真实速度要看逐窗曲线。
#
#  用法：
#    .\stream-bench.ps1                       # 默认 2048 token 随笔
#    .\stream-bench.ps1 -MaxTokens 4096
#    .\stream-bench.ps1 -Thinking             # 打开思考链再测（对照用）
# ============================================================
param(
  [int]$MaxTokens = 2048,
  [int]$Port = 30001,
  [double]$Temperature = 0.7,
  [switch]$Thinking,
  [string]$Prompt = '请写一篇关于西北戈壁风电场的随笔，写风机检修工人的一天，要求连续成文，不要小标题、不要列表、不要分点。'
)

$ErrorActionPreference = 'Stop'
$url = "http://127.0.0.1:$Port/v1/chat/completions"

$payload = @{
  model    = 'Qwen4-35B-A3B'
  messages = @(@{ role = 'user'; content = $Prompt })
  max_tokens = $MaxTokens
  temperature = $Temperature
  stream   = $true
  chat_template_kwargs = @{ enable_thinking = [bool]$Thinking }
} | ConvertTo-Json -Depth 6 -Compress

$client  = [System.Net.Http.HttpClient]::new()
$client.Timeout = [TimeSpan]::FromMinutes(20)
$content = [System.Net.Http.StringContent]::new($payload, [System.Text.Encoding]::UTF8, 'application/json')
$req     = [System.Net.Http.HttpRequestMessage]::new([System.Net.Http.HttpMethod]::Post, $url)
$req.Content = $content

$sw = [Diagnostics.Stopwatch]::StartNew()
$resp   = $client.SendAsync($req, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result
$stream = $resp.Content.ReadAsStreamAsync().Result
$reader = [System.IO.StreamReader]::new($stream)

# 每个 SSE data 块 ≈ 1 个 token（含 content 或 reasoning_content）
$stamps = [System.Collections.Generic.List[double]]::new()
$firstTokenAt = -1.0
$chars = 0

while (-not $reader.EndOfStream) {
  $line = $reader.ReadLine()
  if (-not $line -or -not $line.StartsWith('data: ')) { continue }
  $data = $line.Substring(6)
  if ($data -eq '[DONE]') { break }
  try { $j = $data | ConvertFrom-Json } catch { continue }
  $d = $j.choices[0].delta
  if ($null -eq $d) { continue }
  $piece = $d.content
  if (-not $piece) { $piece = $d.reasoning_content }
  if ($piece) {
    $t = $sw.Elapsed.TotalSeconds
    if ($firstTokenAt -lt 0) { $firstTokenAt = $t }
    $stamps.Add($t)
    $chars += $piece.Length
  }
}
$reader.Dispose(); $client.Dispose()

$n = $stamps.Count
""
"总 token {0}，用时 {1:N1} s，首 token {2:N2} s，{3} 字" -f $n, $sw.Elapsed.TotalSeconds, $firstTokenAt, $chars
""
'窗口(每256token)  该窗tok/s'
$win = 256
for ($i = 0; $i -lt $n; $i += $win) {
  $end = [Math]::Min($i + $win, $n) - 1
  $t0 = if ($i -eq 0) { $firstTokenAt } else { $stamps[$i - 1] }
  $dt = $stamps[$end] - $t0
  $cnt = $end - $i + 1
  "{0,4}-{1,-4}        {2,6:N1}" -f ($i + 1), ($end + 1), ($cnt / [Math]::Max($dt, 1e-6))
}
$dur = $sw.Elapsed.TotalSeconds - $firstTokenAt
""
"全程解码均值 {0:N1} tok/s（扣除首token）" -f (($n - 1) / [Math]::Max($dur, 1e-6))