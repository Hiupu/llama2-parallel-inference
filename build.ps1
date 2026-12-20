<#
 build.ps1 - biên dịch ra thư mục bin\
   bin\llama_seq.exe      tuần tự
   bin\llama_omp.exe      OpenMP
   bin\llama_pthread.exe  Pthreads
   bin\llama_cuda.exe     CUDA (chỉ khi truyền -Cuda)
 Cần gcc của MSYS2 (gói mingw-w64-ucrt-x86_64-gcc).
#>
param(
    [string]$Gcc = 'D:\msys64\ucrt64\bin\gcc.exe',
    [switch]$Cuda
)

$root = $PSScriptRoot
if (-not (Test-Path $Gcc)) {
    Write-Host "Khong tim thay gcc: $Gcc" -ForegroundColor Red
    exit 1
}
# gcc cần thư mục của nó trong PATH để gọi as/ld
$env:PATH = (Split-Path $Gcc) + ';' + $env:PATH

$src = Join-Path $root 'src'
$bin = Join-Path $root 'bin'
New-Item -ItemType Directory -Force $bin | Out-Null

# -O3 -march=native: tối ưu phần chạy trên CPU
# -static: không phụ thuộc DLL của MSYS2 khi chạy
$common = @('-O3', '-march=native', '-std=gnu11', '-Wall', '-static', "-I$src")

$targets = @(
    @{ Name = 'llama_seq';     Backend = 'backend_seq.c';     Extra = @() },
    @{ Name = 'llama_omp';     Backend = 'backend_omp.c';     Extra = @('-fopenmp') },
    @{ Name = 'llama_pthread'; Backend = 'backend_pthread.c'; Extra = @('-pthread'); Libraries = @('-lsynchronization') }
)
if ($Cuda) {
    $targets += @{
        Name = 'llama_cuda'
        Backend = 'backend_cuda.c'
        Extra = @('-DLLAMA_CUDA', '-Xassembler', '-I', '-Xassembler', $src)
    }
}

$failed = $false
foreach ($t in $targets) {
    $out = Join-Path $bin ($t.Name + '.exe')
    Write-Host "Build $($t.Name) ..."
    & $Gcc @common @($t.Extra) -o $out (Join-Path $src 'core.c') (Join-Path $src $t.Backend) -lm -lpsapi @($t.Libraries)
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  LOI khi build $($t.Name)" -ForegroundColor Red
        $failed = $true
    }
}
if ($failed) { exit 1 }
Write-Host 'Xong.' -ForegroundColor Green
