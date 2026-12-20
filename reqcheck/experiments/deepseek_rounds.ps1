# 跑指定轮次的 DeepSeek 评估（两种模式 × 三个数据集）；余额低于 1.5 元时停止。
param([int[]]$Rounds)
$env:DEEPSEEK_API_KEY = [Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY', 'User')
$env:PYTHONPATH = 'src'; $env:PYTHONUTF8 = '1'
$log = Join-Path $env:TEMP 'reqcheck-rounds'; New-Item -ItemType Directory -Force $log | Out-Null
function Get-Balance { [double](Invoke-RestMethod -Uri 'https://api.deepseek.com/user/balance' -Headers @{Authorization = "Bearer $env:DEEPSEEK_API_KEY" }).balance_infos[0].total_balance }
$base = 'reqcheck,reqcheck-enum,sat-only,solver-on-gold,llm-doc,ablate-noterms,ablate-smt'
foreach ($r in $Rounds) {
    foreach ($t in '', '-thinking') {
        $b = Get-Balance; "round $r$t start, balance $b"
        if ($b -lt 1.5) { 'balance too low, stopped'; exit 1 }
        $sys = if ($t) { $base } else { "$base,llm-pair" }
        $ps = foreach ($d in 'v1', 'v2', 'pure') {
            $a = @('experiments\deepseek_run.py', $d, $sys, "rounds\$d-deepseek-flash$t-r$r", '--round', $r, '--rules', 'old'); if ($t) { $a += '--thinking' }
            Start-Process .venv\Scripts\python.exe -ArgumentList $a -PassThru -NoNewWindow -RedirectStandardOutput "$log\$d$t-$r.txt" -RedirectStandardError "$log\$d$t-$r.err"
        }
        $ps | Wait-Process
        foreach ($d in 'v1', 'v2', 'pure') { "$d$t r$r " + ((Get-Content -Encoding UTF8 "$log\$d$t-$r.txt" | Select-Object -Last 1)) }
    }
}
"end, balance $(Get-Balance)"
