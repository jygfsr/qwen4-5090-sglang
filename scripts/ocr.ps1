<#
  本地 Qwen4 OCR —— 把图片/文件夹丢给 sglang-qwen4 识别文字
  用法：
    .\ocr.ps1 -Path D:\扫描\a.png
    .\ocr.ps1 -Path D:\扫描 -OutFile D:\扫描\结果.txt
    .\ocr.ps1 -Path D:\扫描\a.jpg -Scale 2        # 小字糊时放大 2 倍再送
    .\ocr.ps1 -Path D:\扫描\a.png -Thinking        # 需要它先推理再给结果时
#>
param(
  [Parameter(Mandatory)][string]$Path,
  [int]$Port = 30001,
  [double]$Scale = 1,
  [switch]$Thinking,
  [int]$MaxTokens = 4096,
  [string]$Prompt = '逐行读出图中所有文字和数字，按阅读顺序原样输出，不要解释、不要补充、不要翻译。',
  [string]$OutFile
)

Add-Type -AssemblyName System.Drawing

function Get-B64([string]$file) {
  if ($Scale -eq 1) {
    return [Convert]::ToBase64String([IO.File]::ReadAllBytes($file))
  }
  $img = [System.Drawing.Image]::FromFile($file)
  $w = [int]($img.Width * $Scale); $h = [int]($img.Height * $Scale)
  $bmp = New-Object System.Drawing.Bitmap($w, $h)
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $g.InterpolationMode = 'HighQualityBicubic'
  $g.DrawImage($img, 0, 0, $w, $h)
  $ms = New-Object IO.MemoryStream
  $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
  $g.Dispose(); $bmp.Dispose(); $img.Dispose()
  return [Convert]::ToBase64String($ms.ToArray())
}

$files = if (Test-Path -LiteralPath $Path -PathType Container) {
  Get-ChildItem -LiteralPath $Path -File |
    Where-Object { $_.Extension -match '^\.(png|jpg|jpeg|bmp|webp)$' } | Sort-Object Name
} else {
  Get-Item -LiteralPath $Path
}
if (-not $files) { throw "没找到图片：$Path" }

$sw = [Diagnostics.Stopwatch]::StartNew()
foreach ($f in $files) {
  $b64 = Get-B64 $f.FullName
  $body = @{
    model               = 'Qwen4-35B-A3B'
    messages            = @(@{ role = 'user'; content = @(
      @{ type = 'image_url'; image_url = @{ url = "data:image/png;base64,$b64" } },
      @{ type = 'text'; text = $Prompt }
    ) })
    max_tokens          = $MaxTokens
    temperature         = 0.1
    chat_template_kwargs = @{ enable_thinking = [bool]$Thinking }
  } | ConvertTo-Json -Depth 10 -Compress

  $t = [Diagnostics.Stopwatch]::StartNew()
  try {
    $r = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post `
      -Body $body -ContentType 'application/json' -TimeoutSec 600
  } catch {
    Write-Host "[失败] $($f.Name)：$($_.Exception.Message)" -ForegroundColor Red
    continue
  }
  $txt = $r.choices[0].message.content
  $head = "===== $($f.Name) | 图 $($r.usage.prompt_tokens) tok | 出 $($r.usage.completion_tokens) tok | $([math]::Round($t.Elapsed.TotalSeconds,2))s ====="

  if ($OutFile) {
    Add-Content -LiteralPath $OutFile -Value $head, $txt, '' -Encoding UTF8
    Write-Host $head -ForegroundColor Cyan
  } else {
    Write-Host $head -ForegroundColor Cyan
    Write-Host $txt
    Write-Host ''
  }
}
Write-Host ("共 {0} 张，总耗时 {1:N1}s" -f $files.Count, $sw.Elapsed.TotalSeconds) -ForegroundColor Green