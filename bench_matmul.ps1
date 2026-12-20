<#
 bench_matmul.ps1 - measure the project's Pthreads matvec at 1, 2, 4, 8 threads.
 Raw times and medians are in results\raw_matmul_*.csv and summary_matmul_*.csv.
 To use a different compiler, pass the full path with -Gcc.
#>
param(
    [string]$Gcc = 'D:\msys64\ucrt64\bin\gcc.exe',
    [int[]]$Rows = @(32, 128, 288, 1152, 4608, 18432),
    [ValidateRange(1, 8192)][int]$Columns = 288,
    [ValidateRange(3, 31)][int]$Runs = 7,
    [ValidateRange(30, 2000)][int]$SampleMs = 180
)

$ErrorActionPreference = 'Stop'
$threadCounts = @(1, 2, 4, 8)
$Rows = @($Rows | Sort-Object -Unique)
if (!$Rows.Count -or $Rows[0] -lt 8 -or $Rows[-1] -gt 262144 -or
    [long]$Rows[-1] * $Columns -gt 64 * 1024 * 1024) {
    throw 'Use 8 to 262144 rows and at most 256 MiB of weights per matrix.'
}

$compiler = (Get-Command $Gcc -CommandType Application -ErrorAction Stop).Source
$src = Join-Path $PSScriptRoot 'src'
$resultDir = Join-Path $PSScriptRoot 'results'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$rawPath = Join-Path $resultDir "raw_matmul_$stamp.csv"
$summaryPath = Join-Path $resultDir "summary_matmul_$stamp.csv"
$binary = Join-Path ([IO.Path]::GetTempPath()) "llama_matmul_$([Guid]::NewGuid().ToString('N')).exe"
$culture = [Globalization.CultureInfo]::InvariantCulture
$previousPath = $env:PATH

function Get-Median([double[]]$Values) {
    $sorted = @($Values | Sort-Object)
    $middle = [int][Math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2) { return $sorted[$middle] }
    return ($sorted[$middle - 1] + $sorted[$middle]) / 2
}

$measurements = [Collections.Generic.List[object]]::new()
try {
    $env:PATH = (Split-Path $compiler) + ';' + $previousPath
    & $compiler -O3 '-march=native' '-std=gnu11' -Wall -Wextra -static -pthread `
        -o $binary (Join-Path $src 'bench_matmul.c') (Join-Path $src 'backend_pthread.c') -lm -lsynchronization
    if ($LASTEXITCODE -ne 0) { throw "Matmul benchmark build failed ($LASTEXITCODE)." }

    for ($run = 0; $run -lt $Runs; $run++) {
        for ($rowOffset = 0; $rowOffset -lt $Rows.Count; $rowOffset++) {
            $rowIndex = ($rowOffset + $run) % $Rows.Count
            $count = $Rows[$rowIndex]
            for ($threadOffset = 0; $threadOffset -lt $threadCounts.Count; $threadOffset++) {
                $threads = $threadCounts[($threadOffset + $rowIndex + $run) % $threadCounts.Count]
                $output = & $binary $count $Columns $threads $SampleMs
                if ($LASTEXITCODE -ne 0) { throw "Benchmark failed at $count rows and $threads threads." }
                $sample = $output | ConvertFrom-Csv -Header calls, elapsed_us, us_per_call, affinity, cores, matches_t1
                if ($sample.matches_t1 -ne 'true') { throw 'Missing or invalid benchmark output.' }
                $measurements.Add([pscustomobject]@{
                    run = $run + 1
                    order = $measurements.Count + 1
                    rows = $count
                    columns = $Columns
                    products = [long]$count * $Columns
                    threads = $threads
                    physical_cores = $sample.cores
                    affinity_mask = $sample.affinity
                    calls = $sample.calls
                    elapsed_us = $sample.elapsed_us
                    us_per_call = $sample.us_per_call
                    matches_t1 = $sample.matches_t1
                })
            }
        }
        Write-Host "Matmul run $($run + 1)/$Runs complete."
    }
} finally {
    $env:PATH = $previousPath
    if (Test-Path -LiteralPath $binary) { Remove-Item -LiteralPath $binary }
}

$summary = foreach ($count in $Rows) {
    $samplesOfSize = $measurements | Where-Object { $_.rows -eq $count }
    $baseline = Get-Median @($samplesOfSize | Where-Object { $_.threads -eq 1 } | ForEach-Object {
        [double]::Parse($_.us_per_call, $culture)
    })
    foreach ($threads in $threadCounts) {
        $samples = @($samplesOfSize | Where-Object { $_.threads -eq $threads })
        $times = @($samples | ForEach-Object { [double]::Parse($_.us_per_call, $culture) })
        $median = Get-Median $times
        $range = $times | Measure-Object -Minimum -Maximum
        [pscustomobject]@{
            rows = $count
            columns = $Columns
            products = $samples[0].products
            threads = $threads
            physical_cores = $samples[0].physical_cores
            runs = $samples.Count
            median_us = $median.ToString('0.000', $culture)
            min_us = $range.Minimum.ToString('0.000', $culture)
            max_us = $range.Maximum.ToString('0.000', $culture)
            speedup = ($baseline / $median).ToString('0.000', $culture)
            matches_t1 = 'true'
        }
    }
}

New-Item -ItemType Directory -Force -Path $resultDir | Out-Null
$measurements | Export-Csv -LiteralPath $rawPath -NoTypeInformation -Encoding utf8
$summary | Export-Csv -LiteralPath $summaryPath -NoTypeInformation -Encoding utf8
$summary | Format-Table rows, threads, physical_cores, median_us, speedup -AutoSize
Write-Host "Raw samples: $rawPath"
Write-Host "Summary: $summaryPath"
