# Rating estimate against engines with known CCRL ratings (fastchess gauntlet): RustyNNUE plays
# every opponent, then the script solves for the rating R at which the expected score against the
# opponents' ratings equals the score actually made (each game weighted equally).
#
#   powershell -ExecutionPolicy Bypass -File scripts\gauntlet.ps1 -Opponents opponents.csv
#              [-Engine target\release\rusty.exe] [-Net nets\net1.bin] [-Tc 80+0.7]
#              [-Rounds 100] [-Concurrency 0] [-Book UHO_Lichess_4852_v1.epd]
#   ... -Pgn gauntlet_x.pgn -ReportOnly   (results so far of a running or finished gauntlet)
#   ... -Adjudicate                       (resign at 800 cp for 3 moves on both sides, draw
#                                          from move 40 after 8 moves within 10 cp)
#   ... -SyzygyPath syzygy                (tablebases for RustyNNUE; give opponents theirs with
#                                          "option.SyzygyPath=..." in opponents.csv, as CCRL does)
#   ... -TimeMargin 100                   (ms an engine may overrun its clock: some engines spend
#                                          the last move before the control to the last millisecond)
#
# Book: the rating lists play balanced openings. Unbalanced test books such as UHO make far
# more games decisive and so stretch every Elo gap, which skews a rating estimate; use a
# balanced set, e.g. one from `rusty genopenings balanced.epd` (ECO lines plus plausible plies,
# within +-50 cp).
#
# opponents.csv (header line required; options are extra fastchess engine arguments, e.g.
# "option.Hash=64"):
#   name,cmd,rating,options
#   EngineA 3.1,C:\engines\enginea.exe,3105,
#   EngineB 12,C:\engines\engineb.exe,3240,option.Hash=64
#
# -Tc: CCRL Blitz is 2'+1" on an Intel i7-4770K; one Ryzen 7 5800H core is about 1.5 times as
# fast, so 80+0.7 is roughly the same search per move here. CCRL 40/15 is far longer; the
# shorter control ranks engines similarly but stretches the gaps somewhat. Pick opponents within
# about 200 Elo of the expected result: lopsided pairings say little. -Rounds game pairs per
# opponent (each opening with both colours). One thread and 64 MB hash for everyone, as on CCRL
# (they use 256 MB at longer controls).
param(
    [Parameter(Mandatory = $true)][string]$Opponents,
    [string]$Engine = "target\release\rusty.exe",
    [string]$Net = "",
    [string]$Tc = "80+0.7",
    [int]$Rounds = 100,
    [int]$Concurrency = 0,
    [string]$Book = $(if ($env:BOOK) { $env:BOOK } else { "UHO_Lichess_4852_v1.epd" }),
    [string]$Fastchess = $(if ($env:FASTCHESS) { $env:FASTCHESS } else { "fastchess" }),
    [string]$Pgn = "",
    [switch]$ReportOnly,
    [switch]$Adjudicate,
    [string]$SyzygyPath = "",
    [int]$TimeMargin = 0
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Get-Command $Fastchess -ErrorAction SilentlyContinue) -and (Test-Path "fastchess.exe")) { $Fastchess = ".\fastchess.exe" }
if ($ReportOnly) {
    if (-not $Pgn -or -not (Test-Path $Pgn)) { throw "-ReportOnly needs the -Pgn of a gauntlet" }
} else {
    foreach ($f in @($Engine, $Book, $Opponents)) { if (-not (Test-Path $f)) { throw "not found: $f" } }
    $Engine = (Resolve-Path $Engine).Path
}
$opps = @(Import-Csv $Opponents)
if ($opps.Count -eq 0) { throw "no opponents in $Opponents" }
foreach ($o in $opps) {
    if (-not $o.name -or -not $o.cmd -or -not $o.rating) { throw "every opponent needs name, cmd and rating" }
    if (-not (Test-Path $o.cmd)) { throw "opponent engine not found: $($o.cmd)" }
}
if (-not $ReportOnly) {
    if ($Concurrency -le 0) {
        $cores = [int](Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
        $Concurrency = [Math]::Max(1, $cores - 1)
    }
    if (-not $Pgn) { $Pgn = "gauntlet_{0}.pgn" -f (Get-Date -Format "yyyyMMdd_HHmmss") }

    $me = @("-engine", "cmd=$Engine", "name=RustyNNUE")
    if ($Net) { $me += "option.EvalFile=$((Resolve-Path $Net).Path)" }
    if ($SyzygyPath) { $me += "option.SyzygyPath=$((Resolve-Path $SyzygyPath).Path)" }
    $fcArgs = $me
    foreach ($o in $opps) {
        $fcArgs += @("-engine", "cmd=$((Resolve-Path $o.cmd).Path)", "name=$($o.name)")
        if ($o.options) { $fcArgs += @($o.options -split '\s+' | Where-Object { $_ }) }
    }
    # fastchess loads only -rounds openings and deals them out by game-pair number, while the
    # opponent is the pair number modulo the opponent count. When the two share a factor, each
    # opponent sees only a few openings over and over (72 rounds against 9 opponents: 8 openings
    # each). The next round count coprime to the opponent count gives every opponent all of them.
    $gcd = { param($x, $y) while ($y -ne 0) { $x, $y = $y, ($x % $y) }; $x }
    $asked = $Rounds
    while ((& $gcd $Rounds $opps.Count) -ne 1) { $Rounds++ }
    if ($Rounds -ne $asked) { Write-Host "rounds: $asked shares a factor with $($opps.Count) opponents, using $Rounds so every opponent gets every opening" }
    $each = @("-each", "proto=uci", "tc=$Tc", "option.Threads=1", "option.Hash=64")
    if ($TimeMargin -gt 0) { $each += "timemargin=$TimeMargin" }
    $fcArgs += $each + @(
        "-tournament", "gauntlet", "-seeds", "1",
        "-openings", "file=$Book", "format=epd", "order=random",
        "-rounds", "$Rounds", "-games", "2", "-repeat", "-recover",
        "-concurrency", "$Concurrency", "-ratinginterval", "100000",
        "-pgnout", "file=$Pgn")
    if ($Adjudicate) {
        $fcArgs += @("-resign", "movecount=3", "score=800", "twosided=true", "-draw", "movenumber=40", "movecount=8", "score=10")
    }
    Write-Host "gauntlet: $($opps.Count) opponents x $Rounds pairs at $Tc, concurrency $Concurrency, pgn $Pgn"
    # fastchess output is passed through (redirect it to follow the games). PowerShell 5.1 turns
    # every stderr line of a native program into an error record, which "Stop" would make fatal.
    $ErrorActionPreference = "Continue"
    & $Fastchess @fcArgs 2>&1 | ForEach-Object { "$_" }
    $ErrorActionPreference = "Stop"
}

# Per-opponent results from the PGN (robust against output format changes).
# Abandoned games (an engine that failed to start or answer; fastchess scores them as a loss for
# it) say nothing about strength and are left out.
$all = @((Get-Content -Raw $Pgn) -split '(?=\[Event )' | Where-Object { $_ -match '\[Result ' })
$games = @($all | Where-Object { $_ -notmatch '\[Termination "abandoned"\]' })
if ($games.Count -lt $all.Count) { Write-Host ("{0} abandoned games left out" -f ($all.Count - $games.Count)) }
$rows = @()
foreach ($o in $opps) {
    $w = 0; $l = 0; $d = 0
    foreach ($g in $games) {
        $white = ([regex]::Match($g, '\[White "([^"]+)"\]')).Groups[1].Value
        $black = ([regex]::Match($g, '\[Black "([^"]+)"\]')).Groups[1].Value
        if (-not (($white -eq "RustyNNUE" -and $black -eq $o.name) -or ($black -eq "RustyNNUE" -and $white -eq $o.name))) { continue }
        $res = ([regex]::Match($g, '\[Result "([^"]+)"\]')).Groups[1].Value
        $meWhite = $white -eq "RustyNNUE"
        switch ($res) {
            "1-0" { if ($meWhite) { $w++ } else { $l++ } }
            "0-1" { if ($meWhite) { $l++ } else { $w++ } }
            "1/2-1/2" { $d++ }
        }
    }
    $rows += [pscustomobject]@{ Opponent = $o.name; Rating = [double]$o.rating; Games = $w + $l + $d; W = $w; L = $l; D = $d; Score = $w + $d / 2 }
}
$rows | Format-Table Opponent, Rating, Games, W, L, D, @{ n = "Score %"; e = { if ($_.Games) { [math]::Round(100 * $_.Score / $_.Games, 1) } } } -AutoSize | Out-String | Write-Host

# Rating R with sum over games of 1 / (1 + 10^((R_opp - R) / 400)) = total score (bisection).
$total = ($rows | Measure-Object Score -Sum).Sum
$n = ($rows | Measure-Object Games -Sum).Sum
if ($n -eq 0) { throw "no games finished" }
if ($total -le 0 -or $total -ge $n) { Write-Host ("score {0} / {1}: a 0 % or 100 % result gives no rating; choose closer opponents" -f $total, $n); exit 1 }
function Get-Expected([double]$r) { ($rows | ForEach-Object { $_.Games / (1 + [math]::Pow(10, ($_.Rating - $r) / 400)) } | Measure-Object -Sum).Sum }
$lo = 0.0; $hi = 5000.0
for ($i = 0; $i -lt 60; $i++) { $mid = ($lo + $hi) / 2; if ((Get-Expected $mid) -lt $total) { $lo = $mid } else { $hi = $mid } }
$p = $total / $n
$se = 400 / [math]::Log(10) / [math]::Sqrt($n * $p * (1 - $p))
Write-Host ("estimate: {0:N0} +- {1:N0} (CCRL scale of the opponents' ratings, {2} games, score {3:N1} %)" -f $lo, (1.96 * $se), $n, (100 * $p))
