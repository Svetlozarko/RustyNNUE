# Clock-handling check for repeating time controls (CCRL 40/15 is "40 moves in 15 minutes,
# repeating", sent as `go wtime .. btime .. movestogo N` without increments): self-play games at
# a much faster repeating control, then a count of time forfeits and of games won or lost by
# the clock in any other way. Not an Elo test: both sides are the same engine.
#
#   powershell -ExecutionPolicy Bypass -File scripts\timecheck.ps1 [-Engine target\release\rusty.exe]
#              [-Tc 40/20] [-Games 200] [-Concurrency 0] [-Net brain.bin] [-Overhead 0]
#
# -Tc uses fastchess's moves/seconds form (40/20 = 40 moves in 20 s). -Overhead > 0 sets the
# engine's Move Overhead (ms), otherwise its default is kept. Exit code 1 if any game was lost
# on time.
param(
    [string]$Engine = "target\release\rusty.exe",
    [string]$Tc = "40/20",
    [int]$Games = 200,
    [int]$Concurrency = 0,
    [string]$Net = "brain.bin",
    [int]$Overhead = 0,
    [string]$Fastchess = $(if ($env:FASTCHESS) { $env:FASTCHESS } else { "fastchess" }),
    [string]$Book = $(if ($env:BOOK) { $env:BOOK } else { "UHO_Lichess_4852_v1.epd" })
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Get-Command $Fastchess -ErrorAction SilentlyContinue) -and (Test-Path "fastchess.exe")) { $Fastchess = ".\fastchess.exe" }
foreach ($f in @($Engine, $Book)) { if (-not (Test-Path $f)) { throw "not found: $f" } }
$Engine = (Resolve-Path $Engine).Path
$opts = @("option.Threads=1", "option.Hash=64", "option.OwnBook=false")
if ($Net) {
    if (-not (Test-Path $Net)) { throw "network not found: $Net" }
    $opts += "option.EvalFile=$((Resolve-Path $Net).Path)"
}
if ($Overhead -gt 0) { $opts += "option.Move Overhead=$Overhead" }
if ($Concurrency -le 0) {
    $cores = [int](Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
    $Concurrency = [Math]::Max(1, $cores - 1)
}
$pgn = Join-Path ([System.IO.Path]::GetTempPath()) ("timecheck_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".pgn")
Write-Host "timecheck: $Engine, tc $Tc, $Games games, concurrency $Concurrency, pgn $pgn"
$fcArgs = @("-engine", "cmd=$Engine", "name=a", "-engine", "cmd=$Engine", "name=b",
    "-each", "proto=uci", "tc=$Tc") + $opts + @(
    "-openings", "file=$Book", "format=epd", "order=random",
    "-rounds", [string][Math]::Ceiling($Games / 2), "-games", "2", "-repeat", "-recover",
    "-concurrency", "$Concurrency", "-pgnout", "file=$pgn")
& $Fastchess @fcArgs | Select-String -Pattern 'Results of|Games:|Elo:|Ptnml|loses on time|timeout|disconnect|crash' | ForEach-Object { $_.Line }
if (-not (Test-Path $pgn)) { throw "fastchess wrote no PGN" }
$text = Get-Content -Raw $pgn
$played = ([regex]::Matches($text, '\[Result "(1-0|0-1|1/2-1/2)"\]')).Count
$forfeits = ([regex]::Matches($text, '(?i)\[Termination "time forfeit"\]')).Count
$other = ([regex]::Matches($text, '(?i)\[Termination "(abandoned|illegal move|stalled connection|unterminated)"\]')).Count
Write-Host ("games {0}, time forfeits {1}, other abnormal endings {2}" -f $played, $forfeits, $other)
if ($forfeits -gt 0 -or $other -gt 0) { exit 1 }
exit 0
