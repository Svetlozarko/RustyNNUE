# Screening queue: one fixed-node SPRT per candidate (each switched on in the new engine, the base
# at defaults), run one after another, each capped at -MaxGames, the final line of every test
# appended to a summary file. Fast and free of clock noise, but blind to speed costs: confirm
# every winner with a clock-based SPRT (scripts\sprt.ps1 stc / ltc).
#
#   powershell -ExecutionPolicy Bypass -File scripts\screen.ps1 -Engine bin\rusty.exe -Net nets\net2.bin `
#       -Candidates "fh_damp=1;hist_ed_w=20;qs_move_limit=2;cont_split=1 fpc_depth=6"
#
# Candidates are separated by ';' (with -File an array argument does not survive, so one string
# is the reliable form); each is a space-separated list of option=value settings for the new
# engine.
param(
    [Parameter(Mandatory = $true)][string]$Engine,
    [Parameter(Mandatory = $true)][string]$Net,
    [Parameter(Mandatory = $true)][string[]]$Candidates,
    [int]$Nodes = 40000,
    [double]$SprtLow = 0,
    [double]$SprtHigh = 5,
    [int]$MaxGames = 8000,
    [int]$Concurrency = 0,
    [string]$Summary = "logs\screen-summary.txt",
    [int]$HangSec = 150,
    # Another machine (a cloud VM) can take a test off this queue: a line of this file equal to
    # the candidate string makes this queue skip it (read just before each test starts).
    [string]$SkipFile = "logs\screen-skip.txt"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Candidates = @($Candidates | ForEach-Object { $_ -split ';' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($Candidates.Count -eq 0) { throw "no candidates" }
if ($Concurrency -le 0) { $Concurrency = [Math]::Max(1, [Environment]::ProcessorCount - 1) }
New-Item -ItemType Directory -Force (Split-Path -Parent $Summary) | Out-Null
# Another program reading the summary at the same moment (a tail or grep watching it) makes
# Add-Content fail, which ended the whole queue once: retry for up to 10 s, never stop the queue.
function Add-Summary([string]$Line) {
    for ($i = 0; $i -lt 50; $i++) {
        try { Add-Content -Path $Summary -Value $Line -ErrorAction Stop; return } catch { Start-Sleep -Milliseconds 200 }
    }
    Write-Warning "could not write to ${Summary}: $Line"
}
# Stops a process and all its descendants (the SPRT script, fastchess, the engines).
function Stop-Tree([int]$Id) {
    Get-CimInstance Win32_Process -Filter "ParentProcessId=$Id" -ErrorAction SilentlyContinue | ForEach-Object { Stop-Tree $_.ProcessId }
    Stop-Process -Id $Id -Force -ErrorAction SilentlyContinue
}
# True when the skip file lists the candidate. The file is read with sharing (the other machine's
# controller may be appending to it) and retried for up to 5 s.
function Test-Skipped([string]$Cand) {
    if (-not (Test-Path -LiteralPath $SkipFile)) { return $false }
    for ($i = 0; $i -lt 25; $i++) {
        try {
            $fs = [System.IO.FileStream]::new((Resolve-Path -LiteralPath $SkipFile).Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]'ReadWrite, Delete')
            try { $text = (New-Object System.IO.StreamReader($fs)).ReadToEnd() } finally { $fs.Dispose() }
            return @($text -split "`r?`n" | ForEach-Object { $_.Trim() }) -contains $Cand
        } catch { Start-Sleep -Milliseconds 200 }
    }
    Write-Warning "could not read ${SkipFile}: running '$Cand' here"
    return $false
}
# One argument quoted for a Windows command line.
function Format-Arg([string]$A) {
    if ($A -match '[\s"]') { return '"' + ($A -replace '"', '\"') + '"' }
    return $A
}
foreach ($c in $Candidates) {
    if (Test-Skipped $c) {
        Add-Summary ("{0}  skip  {1}: taken by another machine ({2})" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $c, $SkipFile)
        continue
    }
    $opts = @($c -split '\s+' | Where-Object { $_ } | ForEach-Object { "option.$_" })
    $tag = ($c -replace '[^\w=.-]+', '_')
    # A file name stops at 255 characters (a path at 260 without long-path support): a long list
    # (a prefix of settings that every candidate shares) keeps its last 70 characters, where the
    # candidate itself is, plus a hash of the whole list.
    if ($tag.Length -gt 100) {
        $sha = [System.Security.Cryptography.SHA1]::Create()
        $hash = -join ($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($c))[0..3] | ForEach-Object { $_.ToString("x2") })
        $tag = $tag.Substring($tag.Length - 70) + "_" + $hash
    }
    $log = "logs\screen_{0}_{1}.log" -f $tag, (Get-Date -Format "yyyyMMdd_HHmmss")
    Add-Summary ("{0}  start {1}: {2} nodes, SPRT [{3}, {4}], at most {5} games" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $c, $Nodes, $SprtLow, $SprtHigh, $MaxGames)
    $args2 = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts\sprt.ps1", "stc", $Engine, $Engine,
        "-NewNet", $Net, "-BaseNet", $Net, "-Nodes", "$Nodes", "-SprtLow", "$SprtLow", "-SprtHigh", "$SprtHigh",
        "-Concurrency", "$Concurrency", "-Rounds", "$([Math]::Ceiling($MaxGames / 2))", "-Pgn", "NUL") + $opts
    # The test runs as a child process watched by this loop (a failing test never stops the
    # queue). fastchess 1.8.3 sometimes hangs after an SPRT verdict, engines idle and no more
    # output: once the log holds the verdict and has not grown for -HangSec seconds, the test's
    # own process tree is stopped and the queue moves on.
    $argLine = ($args2 | ForEach-Object { Format-Arg $_ }) -join ' '
    $child = Start-Process -FilePath "powershell.exe" -ArgumentList $argLine -RedirectStandardOutput $log `
        -RedirectStandardError "$log.err" -NoNewWindow -PassThru
    $size = -1; $still = Get-Date
    while (-not $child.HasExited) {
        Start-Sleep -Seconds 15
        $now = (Get-Item $log -ErrorAction SilentlyContinue).Length
        if ($now -ne $size) { $size = $now; $still = Get-Date; continue }
        $done = Select-String -Path $log -Pattern 'SPRT \(\[.*\]\) completed' -Quiet -ErrorAction SilentlyContinue
        if ($done -and ((Get-Date) - $still).TotalSeconds -ge $HangSec) {
            Write-Warning "fastchess idle $HangSec s after the verdict: stopping the test's processes"
            Stop-Tree $child.Id
            break
        }
    }
    $res = Select-String -Path $log -Pattern '^(Elo:|LLR:|Games:)' | Select-Object -Last 3 | ForEach-Object { $_.Line.Trim() }
    $verdict = Select-String -Path $log -Pattern 'H0 was accepted|H1 was accepted|SPRT.*(accepted|rejected)' | Select-Object -Last 1 | ForEach-Object { $_.Line.Trim() }
    Add-Summary ("{0}  done  {1}: {2} | {3}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $c, ($res -join " | "), $(if ($verdict) { $verdict } else { "no SPRT decision (game cap)" }))
}
