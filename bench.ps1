<#
 bench.ps1 - chạy đo hiệu năng CPU (seq / omp / pthread) và tùy chọn CUDA

 Mỗi cấu hình: chạy nháp 1 lần (không ghi), sau đó chạy $Runs lần và ghi vào CSV.
 Kết quả:
   results\raw_<thời gian>.csv      mỗi lần chạy 1 dòng
   results\summary_<thời gian>.csv  trung vị theo cấu hình + Speedup + Efficiency + kiểm tra đúng sai

 Ví dụ:
   .\bench.ps1                                   # chạy đầy đủ
   .\bench.ps1 -Models stories15M -Runs 2        # chạy thử nhanh
   .\bench.ps1 -Cuda -Threads 4,8 -OmpSchedules static -Runs 5 -Steps 128
   .\bench.ps1 -SummarizeFrom results\raw_xxx.csv  # chỉ tính lại summary từ file raw có sẵn
#>
param(
    [string[]]$Models       = @('stories15M', 'stories42M', 'stories110M'),
    [int[]]   $Threads      = @(1, 2, 4, 8),
    [string[]]$OmpSchedules = @('static', 'dynamic,16', 'guided'),
    [int]     $Runs         = 5,
    [int]     $Steps        = 256,
    [string]  $Prompt       = 'Once upon a time',
    [string]  $SummarizeFrom = '',
    [switch]  $Cuda
)

$root   = $PSScriptRoot
$bin    = Join-Path $root 'bin'
$tok    = Join-Path $root 'third_party\llama2.c\tokenizer.bin'
$resDir = Join-Path $root 'results'
$inv    = [Globalization.CultureInfo]::InvariantCulture
New-Item -ItemType Directory -Force $resDir | Out-Null

function Get-Median([double[]]$values) {
    $s = @($values | Sort-Object)
    $n = $s.Count
    if ($n -eq 0) { return 0.0 }
    if ($n % 2 -eq 1) { return $s[[int](($n - 1) / 2)] }
    return ($s[$n / 2 - 1] + $s[$n / 2]) / 2.0
}

function Format-Num($x, [string]$fmt = '0.###') {
    return ([double]$x).ToString($fmt, $inv)
}

function Invoke-BenchRun($config, [int]$run) {
    $env:OMP_SCHEDULE = if ($config.Ver -eq 'omp') { $config.Sched } else { $null }
    $exe = Join-Path $bin "llama_$($config.Ver).exe"
    $arguments = @((Join-Path $root "models\$($config.Model).bin"), '-z', $tok, '-t', '0',
                   '-n', $Steps, '-i', $Prompt, '-q', '1', '-T', $config.T, '-r', $run)
    if ($run -gt 0) { $arguments += @('-o', $raw) }
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Loi khi chay $exe (exit $LASTEXITCODE)"
    }
}

# ---------------------------------------------------------------------------
# Chạy đo

if ($SummarizeFrom) {
    $raw = (Resolve-Path $SummarizeFrom).Path
    $summary = $raw -replace 'raw_', 'summary_'
    if ($summary -eq $raw) { $summary = [IO.Path]::ChangeExtension($raw, '.summary.csv') }
} else {
    $stamp   = Get-Date -Format 'yyyyMMdd_HHmmss'
    if ($Cuda) { $stamp = "cuda_$stamp" }
    $raw     = Join-Path $resDir "raw_$stamp.csv"
    $summary = Join-Path $resDir "summary_$stamp.csv"

    $versions = @('seq', 'omp', 'pthread')
    if ($Cuda) { $versions += 'cuda' }
    foreach ($v in $versions) {
        if (-not (Test-Path (Join-Path $bin "llama_$v.exe"))) {
            Write-Host "Thieu bin\llama_$v.exe, chay .\build.ps1 truoc" -ForegroundColor Red
            exit 1
        }
    }
    foreach ($m in $Models) {
        if (-not (Test-Path (Join-Path $root "models\$m.bin"))) {
            Write-Host "Thieu models\$m.bin" -ForegroundColor Red
            exit 1
        }
    }

    $configs = @()
    foreach ($m in $Models) {
        $configs += [pscustomobject]@{ Ver = 'seq'; Model = $m; T = 1; Sched = '' }
        foreach ($t in $Threads) {
            foreach ($s in $OmpSchedules) {
                $configs += [pscustomobject]@{ Ver = 'omp'; Model = $m; T = $t; Sched = $s }
            }
            $configs += [pscustomobject]@{ Ver = 'pthread'; Model = $m; T = $t; Sched = '' }
        }
        if ($Cuda) {
            $configs += [pscustomobject]@{ Ver = 'cuda'; Model = $m; T = 1; Sched = '' }
        }
    }

    $previousSchedule = $env:OMP_SCHEDULE
    try {
        if ($Cuda) {
            # Đo các backend xen kẽ trên cùng mô hình. Xoay thứ tự giữa các lượt.
            foreach ($model in ($configs | Group-Object model)) {
                $group = $model.Group
                for ($r = 0; $r -le $Runs; $r++) {
                    Write-Host "$($model.Name) - luot $r/$Runs" -ForegroundColor Cyan
                    for ($i = 0; $i -lt $group.Count; $i++) {
                        Invoke-BenchRun $group[(($i + $r) % $group.Count)] $r
                    }
                }
            }
        } else {
            $i = 0
            foreach ($c in $configs) {
                $i++
                Write-Host ("[{0}/{1}] {2} {3} T={4} {5}" -f $i, $configs.Count, $c.Ver, $c.Model, $c.T, $c.Sched) -ForegroundColor Cyan
                for ($r = 0; $r -le $Runs; $r++) {
                    Invoke-BenchRun $c $r
                }
            }
        }
    } finally {
        $env:OMP_SCHEDULE = $previousSchedule
    }
}

# ---------------------------------------------------------------------------
# Tổng hợp: trung vị, Speedup = T_seq / T, Efficiency = Speedup / số luồng

$rows = Import-Csv $raw
$baseMs   = @{}
$baseHash = @{}
foreach ($g in ($rows | Where-Object { $_.version -eq 'seq' } | Group-Object model)) {
    $baseMs[$g.Name]   = Get-Median ($g.Group | ForEach-Object { [double]$_.total_ms })
    $baseHash[$g.Name] = $g.Group[0].out_hash
}

$out = foreach ($g in ($rows | Group-Object version, model, threads, schedule)) {
    $f = $g.Group[0]
    $nThr    = [int]$f.threads
    $totalMs = Get-Median ($g.Group | ForEach-Object { [double]$_.total_ms })
    $matmul  = Get-Median ($g.Group | ForEach-Object { [double]$_.matmul_ms })
    $attn    = Get-Median ($g.Group | ForEach-Object { [double]$_.attn_ms })
    $other   = Get-Median ($g.Group | ForEach-Object { [double]$_.other_ms })
    $speedup = if ($baseMs.ContainsKey($f.model) -and $totalMs -gt 0) { $baseMs[$f.model] / $totalMs } else { 0.0 }
    $hashOk  = if ($baseHash.ContainsKey($f.model)) {
                   @($g.Group | Where-Object { $_.out_hash -ne $baseHash[$f.model] }).Count -eq 0
               } else { $false }

    [pscustomobject][ordered]@{
        version        = $f.version
        model          = $f.model
        threads        = $nThr
        schedule       = $f.schedule
        runs           = $g.Count
        total_ms       = Format-Num $totalMs '0.0'
        prefill_ms     = Format-Num (Get-Median ($g.Group | ForEach-Object { [double]$_.prefill_ms })) '0.0'
        decode_tok_s   = Format-Num (Get-Median ($g.Group | ForEach-Object { [double]$_.decode_tok_s })) '0.00'
        total_tok_s    = Format-Num (Get-Median ($g.Group | ForEach-Object { [double]$_.total_tok_s })) '0.00'
        speedup        = Format-Num $speedup '0.00'
        efficiency     = if ($f.version -eq 'cuda') { $null } else { Format-Num ($speedup / $nThr) '0.00' }
        matmul_pct     = Format-Num ($matmul / $totalMs * 100) '0.0'
        attn_pct       = Format-Num ($attn / $totalMs * 100) '0.0'
        other_pct      = Format-Num ($other / $totalMs * 100) '0.0'
        cpu_avg_cores  = Format-Num (Get-Median ($g.Group | ForEach-Object { [double]$_.cpu_avg_cores })) '0.00'
        cpu_util_pct   = Format-Num (Get-Median ($g.Group | ForEach-Object { [double]$_.cpu_util_pct })) '0.0'
        peak_ws_mb     = Format-Num (($g.Group | ForEach-Object { [double]$_.peak_ws_mb } | Measure-Object -Maximum).Maximum) '0.0'
        output_matches_seq = $hashOk
    }
}

$out = $out | Sort-Object model, version, schedule, threads
$out | Export-Csv -Path $summary -NoTypeInformation -Encoding UTF8
$out | Format-Table version, model, threads, schedule, total_ms, decode_tok_s, speedup, efficiency, cpu_avg_cores, peak_ws_mb, output_matches_seq -AutoSize

Write-Host "Raw:     $raw"
Write-Host "Summary: $summary"
if (@($out | Where-Object { -not $_.output_matches_seq }).Count -gt 0) {
    Write-Host 'CANH BAO: co cau hinh cho ket qua khac ban seq!' -ForegroundColor Yellow
}
