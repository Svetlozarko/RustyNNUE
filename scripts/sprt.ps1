# SPRT runner for RustyNNUE on fastchess (Windows PowerShell version of scripts/sprt.sh; same
# modes, bounds and fastchess options).
#
#   powershell -ExecutionPolicy Bypass -File scripts\sprt.ps1 <mode> <new.exe> <base.exe> [extra fastchess -engine options for NEW...]
#
# Modes (normalized Elo, alpha = beta = 0.05):
#   stc         8+0.08, 1 thread,  Hash 16   SPRT [0, 2]          gainers
#   ltc         40+0.4, 1 thread,  Hash 64   SPRT [0.5, 2.5]      gainers that passed STC
#   ablate      8+0.08, 1 thread,  Hash 16   SPRT [-1.75, 0.25]   non-regression / simplification
#   smp         5+0.05, 4 threads, Hash 64   SPRT [0, 2]          Lazy SMP changes
#   smp-ablate  as smp,                      SPRT [-1.75, 0.25]   SMP non-regression
#
# Examples:
#   scripts\sprt.ps1 ablate .\rusty.exe .\rusty.exe option.cuckoo=0
#   scripts\sprt.ps1 stc .\rusty.exe .\rusty.exe -NewNet nets\gen4.bin -BaseNet nets\gen3.bin
#
# Parameters (environment variables with the same names as sprt.sh are used as defaults):
#   -Fastchess (FASTCHESS)  -Book (BOOK)  -Concurrency (CONCURRENCY)  -Rounds (ROUNDS)  -Pgn (PGN)
#   -BaseOpts (BASE_OPTS, space separated)  -NewNet / -BaseNet (EvalFile of each side)
#   -Nodes N: fixed nodes per move instead of the mode's clock (a 60+1 clock stays as a safety
#     net). A screening test for pure search changes: no timing noise or time losses and several
#     times the games per hour of 8+0.08, but blind to speed differences, so confirm winners with
#     a clock-based SPRT. Concurrency may then use every logical core.
param(
    [Parameter(Mandatory = $true, Position = 0)][ValidateSet("stc", "ltc", "ablate", "smp", "smp-ablate")][string]$Mode,
    [Parameter(Mandatory = $true, Position = 1)][string]$New,
    [Parameter(Mandatory = $true, Position = 2)][string]$Base,
    [string]$Fastchess = $(if ($env:FASTCHESS) { $env:FASTCHESS } else { "fastchess" }),
    [string]$Book = $(if ($env:BOOK) { $env:BOOK } else { "UHO_Lichess_4852_v1.epd" }),
    [int]$Concurrency = $(if ($env:CONCURRENCY) { [int]$env:CONCURRENCY } else { 0 }),
    [int]$Rounds = $(if ($env:ROUNDS) { [int]$env:ROUNDS } else { 40000 }),
    [string]$Pgn = $env:PGN,
    [string]$BaseOpts = $env:BASE_OPTS,
    [string]$NewNet = "",
    [string]$BaseNet = "",
    [int]$Nodes = 0,
    # Override the mode's SPRT bounds, e.g. -SprtLow 0 -SprtHigh 5 for a quicker screening of
    # candidates (detects only gains of several Elo; confirm with the mode's own bounds).
    [double]$SprtLow = [double]::NaN,
    [double]$SprtHigh = [double]::NaN,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Extra = @()
)
$ErrorActionPreference = "Stop"

$threads = 1
switch ($Mode) {
    "stc" { $tc = "8+0.08"; $hash = 16; $elo0 = 0; $elo1 = 2 }
    "ltc" { $tc = "40+0.4"; $hash = 64; $elo0 = 0.5; $elo1 = 2.5 }
    "ablate" { $tc = "8+0.08"; $hash = 16; $elo0 = -1.75; $elo1 = 0.25 }
    "smp" { $tc = "5+0.05"; $hash = 64; $elo0 = 0; $elo1 = 2; $threads = 4 }
    "smp-ablate" { $tc = "5+0.05"; $hash = 64; $elo0 = -1.75; $elo1 = 0.25; $threads = 4 }
}
# Default concurrency counts physical cores: two games on the hyperthreads of one core run
# slower and with noisy timing, which costs time losses at 8+0.08.
$cores = 0
try { $cores = [int](Get-CimInstance Win32_Processor -ErrorAction Stop | Measure-Object -Property NumberOfCores -Sum).Sum } catch { $cores = 0 }
if ($cores -le 0) { $cores = [Math]::Max(1, [int][Math]::Floor([Environment]::ProcessorCount / 2)) }
if ($Concurrency -le 0) {
    $Concurrency = if ($threads -gt 1) { [Math]::Max(1, [Math]::Floor($cores / $threads)) } else { [Math]::Max(1, $cores - 1) }
}
if (-not $Pgn) { $Pgn = "sprt_{0}_{1}.pgn" -f $Mode, (Get-Date -Format "yyyyMMdd_HHmmss") }
foreach ($f in @($New, $Base)) { if (-not (Test-Path $f)) { throw "engine not found: $f" } }
# PowerShell never runs a program from the current directory by bare name: fall back to the
# fastchess.exe in the repository root when it is not on PATH.
if (-not (Get-Command $Fastchess -ErrorAction SilentlyContinue)) {
    $local = Join-Path (Split-Path -Parent $PSScriptRoot) "fastchess.exe"
    if (Test-Path $local) { $Fastchess = $local } else { throw "fastchess not found (PATH, FASTCHESS or $local)" }
}
if (-not (Test-Path $Book)) { throw "opening book not found: $Book (use -Book or BOOK=...)" }

$newExtra = @($Extra)
$baseExtra = @()
if ($BaseOpts) { $baseExtra = @($BaseOpts -split '\s+' | Where-Object { $_ -ne "" }) }
if ($NewNet) { $newExtra += "option.EvalFile=$NewNet" }
if ($BaseNet) { $baseExtra += "option.EvalFile=$BaseNet" }
if ($Nodes -gt 0) {
    $tc = "60+1"
    $newExtra += "nodes=$Nodes"
    $baseExtra += "nodes=$Nodes"
}
if (-not [double]::IsNaN($SprtLow)) { $elo0 = $SprtLow }
if (-not [double]::IsNaN($SprtHigh)) { $elo1 = $SprtHigh }

# Bench signatures of both binaries, as OpenBench records them.
Write-Host ("bench new : " + (& $New bench | Select-String "Nodes searched").Line)
Write-Host ("bench base: " + (& $Base bench | Select-String "Nodes searched").Line)
Write-Host "mode ${Mode}: tc $tc$(if ($Nodes -gt 0) { " with $Nodes nodes per move" }), threads $threads, hash $hash, SPRT [$elo0, $elo1], concurrency $Concurrency"

# args=--tune: the engine lists its search parameters as UCI options only in Tune mode, and
# fastchess drops `option.<name>=` settings the engine did not list (it only warns).
$fcArgs = @("-engine", "cmd=$New", "name=new", "args=--tune") + $newExtra +
    @("-engine", "cmd=$Base", "name=base", "args=--tune") + $baseExtra +
    @("-each", "proto=uci", "tc=$tc", "option.Threads=$threads", "option.Hash=$hash", "option.OwnBook=false",
      "-openings", "file=$Book", "format=epd", "order=random",
      "-rounds", "$Rounds", "-games", "2", "-repeat", "-recover",
      "-concurrency", "$Concurrency",
      "-draw", "movenumber=40", "movecount=8", "score=10",
      "-resign", "movecount=3", "score=600",
      "-sprt", "elo0=$elo0", "elo1=$elo1", "alpha=0.05", "beta=0.05", "model=normalized",
      "-ratinginterval", "50",
      "-pgnout", "file=$Pgn")
& $Fastchess @fcArgs
exit $LASTEXITCODE
