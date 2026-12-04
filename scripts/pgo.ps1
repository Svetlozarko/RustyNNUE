# Optional profile-guided optimisation (PGO) build for Windows PowerShell; same steps as
# scripts/pgo.sh. The plain `cargo build --release` needs none of this; PGO only reorders /
# inlines code, so node counts stay identical (checked at the end against a plain build).
#
#   powershell -ExecutionPolicy Bypass -File scripts\pgo.ps1 [-Nets net1.bin,net2.bin] [-Features net512]
#                                                           [-Flags "-C target-cpu=native"] [-Nodes 100000]
#
# 1. instrumented build -> target\pgo-gen; 2. profile run in an empty directory: `bench`
# (classical) and `speedtest` with each network in -Nets (default: a random net of the default
# architecture from `randnet`); 3. optimised build -> target\pgo\release\rusty.exe.
# Requires llvm-profdata: `rustup component add llvm-tools-preview`.
param(
    [string[]]$Nets = @(),
    [string]$Features = "",
    [string]$Flags = "-C target-cpu=native",
    [int]$Nodes = 100000
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$HostTriple = (rustc -vV | Select-String '^host: (.*)$').Matches[0].Groups[1].Value
$ProfData = Join-Path (rustc --print sysroot) "lib\rustlib\$HostTriple\bin\llvm-profdata.exe"
if (-not (Test-Path $ProfData)) { throw "llvm-profdata not found ($ProfData): run 'rustup component add llvm-tools-preview'" }
$FeatArgs = @()
if ($Features -ne "") { $FeatArgs = @("--features", $Features) }

function Invoke-Checked([scriptblock]$Block) {
    & $Block
    if ($LASTEXITCODE -ne 0) { throw "command failed with exit code $LASTEXITCODE" }
}

$Prof = Join-Path $Root "target\pgo-profiles"
if (Test-Path $Prof) { Remove-Item -Recurse -Force $Prof }
New-Item -ItemType Directory -Force $Prof | Out-Null
$ProfFwd = $Prof -replace '\\', '/'

Write-Host "== 1/3 instrumented build"
$env:RUSTFLAGS = "$Flags -Cprofile-generate=$ProfFwd"
Invoke-Checked { cargo build --release --target-dir target/pgo-gen @FeatArgs }
$Gen = Join-Path $Root "target\pgo-gen\release\rusty.exe"

Write-Host "== 2/3 profile run"
$Work = Join-Path ([System.IO.Path]::GetTempPath()) ("rusty_pgo_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $Work | Out-Null
Push-Location $Work
try {
    Invoke-Checked { & $Gen bench | Out-Null }
    $Profile = @($Nets | ForEach-Object { (Resolve-Path (Join-Path $Root $_)).Path })
    if ($Profile.Count -eq 0) {
        Invoke-Checked { & $Gen randnet pgo_default.bin | Out-Null }
        $Profile = @((Join-Path $Work "pgo_default.bin"))
    }
    foreach ($n in $Profile) {
        Write-Host "   speedtest net=$n"
        & $Gen speedtest "nodes=$Nodes" runs=1 "net=$n" | Select-String "signature"
        if ($LASTEXITCODE -ne 0) { throw "speedtest failed" }
    }
} finally {
    Pop-Location
    Remove-Item -Recurse -Force $Work
}
Invoke-Checked { & $ProfData merge -o (Join-Path $Prof "merged.profdata") $Prof }

Write-Host "== 3/3 optimised build"
$env:RUSTFLAGS = "$Flags -Cprofile-use=$ProfFwd/merged.profdata"
Invoke-Checked { cargo build --release --target-dir target/pgo @FeatArgs }
$Out = Join-Path $Root "target\pgo\release\rusty.exe"

Write-Host "== bench signature check (classical, empty directory)"
$env:RUSTFLAGS = $Flags
Invoke-Checked { cargo build --release --target-dir target/pgo-ref @FeatArgs }
$Ref = Join-Path $Root "target\pgo-ref\release\rusty.exe"
Remove-Item Env:\RUSTFLAGS
$Chk = Join-Path ([System.IO.Path]::GetTempPath()) ("rusty_pgo_chk_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $Chk | Out-Null
Push-Location $Chk
try {
    $A = (& $Ref bench | Select-String "Nodes searched").Line
    $B = (& $Out bench | Select-String "Nodes searched").Line
} finally {
    Pop-Location
    Remove-Item -Recurse -Force $Chk
}
Write-Host "plain: $A"
Write-Host "pgo  : $B"
if ($A -ne $B) { throw "bench signatures differ: do not use this binary" }
Write-Host "PGO binary: $Out"
