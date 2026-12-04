# Watches a RunPod datagen pod (see README.md here): when its datagen has finished (DONE), downloads
# the pod's work/gen1_pod.bin to -Out, checks the SHA-256 against the pod's, copies the pod's logs
# into -LogDir and terminates the pod from inside (pod-finish.sh). Writes watch[-Tag].done (or
# .failed) into -LogDir; a finished watcher exits at once, so it can be started again safely (from
# Task Scheduler at logon, for example, to survive a reboot).
#
#   powershell -ExecutionPolicy Bypass -File scripts\pod\pod-watch.ps1 -PodHost 1.2.3.4 -Port 12345 `
#       -Out data\gen2_pod1.bin -Tag pod1
param(
    [Parameter(Mandatory = $true)][string]$PodHost,
    [Parameter(Mandatory = $true)][int]$Port,
    [string]$Repo = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [int]$PollSeconds = 120,
    [int]$MaxFailMinutes = 45,
    [datetime]$GiveUpAt = (Get-Date).AddHours(12),
    [string]$Out = "data\gen1_pod.bin",
    [string]$Tag = "",
    [string]$LogDir = "logs\pod",
    [string]$Key = (Join-Path $env:USERPROFILE ".ssh\runpod_rusty")
)
$ErrorActionPreference = "Continue"
$dir = if ([System.IO.Path]::IsPathRooted($LogDir)) { $LogDir } else { Join-Path $Repo $LogDir }
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$sfx = if ($Tag) { "-$Tag" } else { "" }
$log = Join-Path $dir "watch$sfx.log"
$doneMarker = Join-Path $dir "watch$sfx.done"
$failMarker = Join-Path $dir "watch$sfx.failed"
$out = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $Repo $Out }
$key = $Key
$kh = Join-Path $dir "known_hosts"
$opts = @("-i", $key, "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=$kh",
          "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30")

function Write-WatchLog([string]$m) {
    $l = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $log -Value $l -Encoding UTF8
}
function Invoke-Pod([string]$cmd) {
    $o = & ssh.exe @opts -n -p $Port "root@$PodHost" $cmd 2>&1
    return [pscustomobject]@{ ok = ($LASTEXITCODE -eq 0); out = (($o | ForEach-Object { "$_" }) -join "`n").Trim() }
}
function Exit-Failed([string]$why) {
    Write-WatchLog "FAILED: $why (the pod may still be running and billing)"
    Set-Content -Path $failMarker -Value ("{0}  {1}" -f (Get-Date -Format s), $why) -Encoding UTF8
    exit 1
}

if (Test-Path $doneMarker) { exit 0 }
Remove-Item -Force -ErrorAction SilentlyContinue $failMarker
Write-WatchLog "watcher start: pod root@${PodHost}:$Port, poll every $PollSeconds s, give up at $($GiveUpAt.ToString('HH:mm'))"

# ---- wait for DONE ----
$lastOk = Get-Date
$polls = 0
$status = $null
while ($true) {
    $r = Invoke-Pod "bash /root/gen/pod-status.sh"
    if ($r.ok) {
        $lastOk = Get-Date
        $first = ($r.out -split "`n")[0]
        if ($first -like "DONE *") { $status = $first; Write-WatchLog "pod finished: $($r.out -replace "`n", ' | ')"; break }
        if ($polls % 5 -eq 0) { Write-WatchLog ("pod: " + ($r.out -replace ' \| last.*', '')) }
    } elseif (((Get-Date) - $lastOk).TotalMinutes -ge $MaxFailMinutes) {
        Exit-Failed "no SSH contact with the pod for $MaxFailMinutes min (last error: $($r.out))"
    }
    if ((Get-Date) -ge $GiveUpAt) { Exit-Failed "the pod had not finished by $($GiveUpAt.ToString('HH:mm'))" }
    $polls++
    Start-Sleep -Seconds $PollSeconds
}

# ---- download and verify ----
$parts = $status -split ' '
$expected = $parts[1].ToLower()
$bytes = [long]$parts[2]
$ok = $false
for ($try = 1; $try -le 3 -and -not $ok; $try++) {
    $t0 = Get-Date
    & scp.exe @opts -P $Port "root@${PodHost}:/root/gen/work/gen1_pod.bin" "$out.part" 2>&1 | Out-Null
    if ((Test-Path "$out.part") -and (Get-Item "$out.part").Length -eq $bytes) {
        $h = (Get-FileHash "$out.part" -Algorithm SHA256).Hash.ToLower()
        if ($h -eq $expected) { $ok = $true }
        Write-WatchLog ("download {0}: {1:N0} bytes in {2:N0} s, sha256 {3}" -f $try, $bytes, ((Get-Date) - $t0).TotalSeconds, $(if ($ok) { "matches" } else { "MISMATCH" }))
    } else {
        Write-WatchLog "download $try failed or incomplete"
    }
}
if (-not $ok) { Exit-Failed "could not download a verified gen1_pod.bin" }
Move-Item -Force "$out.part" $out
& scp.exe @opts -P $Port "root@${PodHost}:/root/gen/work/datagen.log" (Join-Path $dir "datagen$sfx.log") 2>&1 | Out-Null
& scp.exe @opts -P $Port "root@${PodHost}:/root/gen/work/run.log" (Join-Path $dir "run$sfx.log") 2>&1 | Out-Null
$summary = Select-String -Path (Join-Path $dir "datagen$sfx.log") -Pattern '^\[DATAGEN\] (stopped|done): .*' -ErrorAction SilentlyContinue | Select-Object -Last 1
Write-WatchLog ("saved {0}; {1}" -f $out, $(if ($summary) { $summary.Line } else { "no final summary line" }))

# ---- terminate the pod ----
$t = Invoke-Pod "touch /root/gen/work/DOWNLOADED; bash /root/gen/pod-finish.sh"
Write-WatchLog "terminate: $($t.out)"
$terminated = $t.out -match '"podTerminate"'
Set-Content -Path $doneMarker -Encoding UTF8 -Value ("{0}  {1:N0} bytes, sha256 {2}, pod terminated: {3}" -f (Get-Date -Format s), $bytes, $expected, $terminated)
Write-WatchLog "watcher done (pod terminated: $terminated)"
exit 0
