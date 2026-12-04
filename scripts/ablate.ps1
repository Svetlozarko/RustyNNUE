# Ablation / candidate series for Windows PowerShell via scripts\sprt.ps1. Both lists are read from
# scripts/ablate.sh, so the two scripts always run the same SPRTs:
#   FEATURES   (default)        each feature switched OFF, non-regression SPRT [-1.75, 0.25]
#                               ("smp:" entries in smp-ablate mode)
#   CANDIDATES (-Candidates)    each off-by-default feature switched ON, gainer SPRT [0, 2] in stc
#                               mode ("smp:" entries in smp mode)
#
#   powershell -ExecutionPolicy Bypass -File scripts\ablate.ps1 <rusty.exe> [name ...]
#   powershell -ExecutionPolicy Bypass -File scripts\ablate.ps1 <rusty.exe> -Candidates [name ...]
#
# Without names every entry of the chosen list is run in order. Fastchess / book / concurrency /
# net settings come from the same environment variables as sprt.ps1 (FASTCHESS, BOOK,
# CONCURRENCY, ROUNDS, BASE_OPTS); evaluation candidates need a network (brain.bin or BASE_OPTS).
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Bin,
    [switch]$Candidates,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Want = @()
)
$ErrorActionPreference = "Stop"
$src = Get-Content (Join-Path $PSScriptRoot "ablate.sh")
$listName = if ($Candidates) { "CANDIDATES" } else { "FEATURES" }
$inList = $false
$entries = @()
foreach ($line in $src) {
    if ($line -match "^$listName=\(") { $inList = $true; continue }
    if ($inList -and $line -match '^\)') { break }
    if ($inList -and $line -match '^\s*"([^"|]+)\|([^"]*)"') { $entries += , @($Matches[1], $Matches[2]) }
}
if ($entries.Count -eq 0) { throw "no $listName found in ablate.sh" }
$tag = if ($Candidates) { "candidate" } else { "ablate" }
foreach ($f in $entries) {
    $name = $f[0]; $opts = @($f[1] -split '\s+' | Where-Object { $_ -ne "" })
    $mode = if ($Candidates) { "stc" } else { "ablate" }
    if ($name.StartsWith("smp:")) { $mode = if ($Candidates) { "smp" } else { "smp-ablate" }; $name = $name.Substring(4) }
    if ($Want.Count -gt 0 -and -not ($Want -contains $name)) { continue }
    Write-Host "=== ${tag}: $name ($($f[1]), mode $mode)"
    $env:PGN = "${tag}_$name.pgn"
    # One failed run (missing book, fastchess error) must not end the series, as in ablate.sh.
    try {
        & (Join-Path $PSScriptRoot "sprt.ps1") $mode $Bin $Bin @opts 2>&1 | Tee-Object -FilePath "${tag}_$name.log"
    } catch {
        Write-Host "$tag $name failed: $_"
    }
}
Remove-Item Env:\PGN -ErrorAction SilentlyContinue
