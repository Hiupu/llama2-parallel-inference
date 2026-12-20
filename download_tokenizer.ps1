$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'third_party/llama2.c/tokenizer.bin'
$expected = '50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361'
if (Test-Path -LiteralPath $target) {
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $expected) { throw 'Existing tokenizer has a different hash; inspect it before replacing.' }
    Write-Output 'Tokenizer already present and verified.'; return
}
$tmp = Join-Path (Split-Path -Parent $target) ('tokenizer-' + [Guid]::NewGuid() + '.part')
try {
    Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin' -UseBasicParsing -OutFile $tmp
    if ((Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $expected) { throw 'Tokenizer hash mismatch; no file installed.' }
    Move-Item -LiteralPath $tmp -Destination $target
    Write-Output 'Verified tokenizer installed.'
} finally { if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp } }
