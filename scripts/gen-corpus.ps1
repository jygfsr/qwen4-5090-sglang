<#
  生成中文语料，用于重建 FR-Spec 热词表
  思路：用本机模型按「与你日常工作相近的文体」批量生成中文材料，再按频次取前 32K token 建表。
  下面的选题表是通用示例，请替换成你自己真实会写的文体与题材——语料越贴近实际，热词表越准。

  用法：
    .\gen-corpus.ps1 -OutFile D:\qwen4\corpus\zh.txt -PerSample 900 -ExtraDir D:\你的文档目录
#>
param(
  [string]$OutFile = 'D:\qwen4\corpus\zh.txt',
  [int]$PerSample = 900,
  [string]$ExtraDir = ''
)

$dir = Split-Path $OutFile -Parent
New-Item -ItemType Directory -Force -Path $dir | Out-Null
if (Test-Path $OutFile) { Remove-Item $OutFile }

# 可选：把已有的中文文档（你的历史材料）并进去，比模型生成的更贴近真实用词
if ($ExtraDir -and (Test-Path $ExtraDir)) {
  Get-ChildItem $ExtraDir -Include '*.md','*.txt','*.docx' -Recurse -ErrorAction SilentlyContinue |
    ForEach-Object { Add-Content -LiteralPath $OutFile -Value (Get-Content $_.FullName -Raw) -Encoding UTF8 }
}

# 通用选题：覆盖公文、报告、方案、说明、讲话、纪要等文体，不含任何特定行业或地方信息
$topics = @(
  '年度工作总结与下一年度工作安排',
  '关于开展专项调研的通知',
  '某项重点工作的调研报告',
  '年度部门预算执行情况分析',
  '关于优化办事流程、压缩办理时限的实施意见',
  '某项行政审批事项的办理流程说明',
  '对下属单位年度工作的评审反馈意见',
  '突发事件信息报送与舆情应对工作规范',
  '关于加强队伍能力建设的年度工作要点',
  '专项检查情况通报',
  '一起责任事件的调查处理报告',
  '基层治理能力建设的短板与对策',
  '某项普查成果的推广应用方案',
  '业务人员资格复审要点讲解',
  '关于推进政务服务一网通办的说明',
  '建设项目联合验收审查要点',
  '冬季民生保障宣传稿',
  '重点领域双重预防机制建设指引',
  '单位更名后相关证照变更的办理经过',
  '公平竞争审查制度落实情况自查报告',
  '重点场所专项检查记录',
  '主题宣传活动启动仪式的讲话稿',
  '关于规范行政裁量权基准的通知',
  '信息化平台建设需求说明',
  '内设机构年度履职考核办法',
  '公共区域秩序整治的建议',
  '特殊作业审批与监护要求',
  '关于做好节日期间有关工作的紧急通知'
)

$i = 0
foreach ($t in $topics) {
  $i++
  $body = @{
    model = 'Qwen4-35B-A3B'
    messages = @(@{ role='user'; content = ('请围绕「{0}」写一篇中文材料正文，约 {1} 字，语言正式、具体，包含必要的分点和数据表述，不要写标题。' -f $t, $PerSample) })
    max_tokens = [int]($PerSample * 1.35)
    temperature = 0.9
    top_p = 0.95
    chat_template_kwargs = @{ enable_thinking = $false }
  } | ConvertTo-Json -Depth 8 -Compress

  try {
    $r = Invoke-RestMethod 'http://127.0.0.1:30001/v1/chat/completions' -Method Post `
      -Body $body -ContentType 'application/json' -TimeoutSec 300
    $txt = $r.choices[0].message.content
    Add-Content -LiteralPath $OutFile -Value $txt -Encoding UTF8
    '{0,2}/{1}  {2} 字' -f $i, $topics.Count, $txt.Length
  } catch {
    "第 $i 条失败: $($_.Exception.Message)"
  }
}

$size = (Get-Item $OutFile).Length
'语料完成：{0:N1} KB' -f ($size / 1KB)