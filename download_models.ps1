<#
 download_models.ps1 - tải 3 model stories (kiến trúc Llama 2) của llama2.c vào thư mục models\
   stories15M.bin   ~58MB
   stories42M.bin   ~159MB
   stories110M.bin  ~418MB
 Nguồn: https://huggingface.co/karpathy/tinyllamas
 File nào đã có thì bỏ qua.
#>
param(
    [string[]]$Models = @('stories15M', 'stories42M', 'stories110M')
)

$root = $PSScriptRoot
$dir = Join-Path $root 'models'
New-Item -ItemType Directory -Force $dir | Out-Null

$failed = $false
foreach ($m in $Models) {
    $out = Join-Path $dir "$m.bin"
    if (Test-Path $out) {
        Write-Host "Da co $m.bin, bo qua"
        continue
    }
    Write-Host "Dang tai $m.bin ..."
    $tmp = "$out.part"
    curl.exe -L --fail -o $tmp "https://huggingface.co/karpathy/tinyllamas/resolve/main/$m.bin"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  LOI khi tai $m.bin" -ForegroundColor Red
        Remove-Item $tmp -ErrorAction SilentlyContinue
        $failed = $true
        continue
    }
    Move-Item $tmp $out
}
if ($failed) { exit 1 }
Get-ChildItem $dir -Filter *.bin | Select-Object Name, @{ n = 'MB'; e = { [math]::Round($_.Length / 1MB, 1) } } | Format-Table -AutoSize
Write-Host 'Xong.' -ForegroundColor Green
