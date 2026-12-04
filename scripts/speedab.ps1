# Interleaved A/B speed comparison with `speedtest` (PowerShell version of scripts/speedab.sh):
# runs A, B, A, B, ... N times each (one pass per run, same options) and prints the median, best
# and spread of each, the median ratio B / A, and whether the node signatures agree.
#
#   powershell -ExecutionPolicy Bypass -File scripts\speedab.ps1 <binary-A> <binary-B> [-N 5] [speedtest options...]
#   e.g. scripts\speedab.ps1 .\old\rusty.exe .\target\release\rusty.exe -N 7 nodes=200000 net=nets\gen3.bin
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$A,
    [Parameter(Mandatory = $true, Position = 1)][string]$B,
    [int]$N = 5,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Opts = @()
)
$ErrorActionPreference = "Stop"

function Invoke-Pass([string]$Bin) {
    $line = (& $Bin speedtest runs=1 @Opts | Select-String 'speedtest pass').Line
    if ($line -notmatch 'nodes (\d+) time .* nps (\d+)') { throw "unexpected speedtest output from ${Bin}: $line" }
    return @([long]$Matches[1], [double]$Matches[2])
}
function Get-Stats([double[]]$v) {
    $s = $v | Sort-Object
    $n = $s.Count
    $med = if ($n % 2) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 }
    return @($med, $s[$n - 1], ($s[$n - 1] - $s[0]) * 100 / $med)
}

$na = @(); $nb = @(); $sa = 0; $sb = 0
for ($i = 1; $i -le $N; $i++) {
    $ra = Invoke-Pass $A; $rb = Invoke-Pass $B
    $sa = $ra[0]; $sb = $rb[0]; $na += $ra[1]; $nb += $rb[1]
    Write-Host ("round {0}: A {1:N0} nps | B {2:N0} nps" -f $i, $ra[1], $rb[1])
}
$ta = Get-Stats $na; $tb = Get-Stats $nb
Write-Host ("A ({0}): median {1:N0} best {2:N0} spread {3:N1} % | signature {4}" -f $A, $ta[0], $ta[1], $ta[2], $sa)
Write-Host ("B ({0}): median {1:N0} best {2:N0} spread {3:N1} % | signature {4}" -f $B, $tb[0], $tb[1], $tb[2], $sb)
Write-Host ("median B / A = {0:N4} ({1:+0.0;-0.0} %)" -f ($tb[0] / $ta[0]), (($tb[0] / $ta[0] - 1) * 100))
if ($sa -ne $sb) { Write-Host "node signatures differ ($sa vs $sb): not a pure speed change" }
