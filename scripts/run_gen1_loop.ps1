# Time-boxed self-play generation loop for RustyNNUE (Windows PowerShell 5.1 or later).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_gen1_loop.ps1 [options]
#
# Runs `rusty datagen` in sessions of -RunHours (default 4), then stops it cleanly with the STOP
# file and pauses -PauseHours (default 1), until -Games games (default 1 000 000) are in -Out or
# a STOP_LOOP file appears in the working directory. Every session appends to the same file
# (`resume`).
#
# Two things the plain `datagen ... resume` command line does not do, and this runner does:
#   - Game total across sessions. `datagen N ... resume` plays N more games on every start, so
#     the runner keeps the total in <Out>.runner.json (games per session, parsed from each
#     session's log) and passes only the games still missing.
#   - A new seed per session (-Seed, -Seed + 1, ...). With one fixed seed every session would
#     replay the same game sequence, and the duplicate filter would throw most of it away.
#
# Safe to kill at any point (power loss, crash, Task Manager): datagen flushes every 30 s and
# trims a torn final record when it appends, and the next runner start first stops a datagen
# left running by a killed runner, removes a stale STOP and counts that session from its log
# (games after its last 1000-game progress line are not counted, so the total errs low).
#
# Options:
#   -Games 1000000 -Nodes 5000 -Threads 12 -Out data\gen1.bin -Seed 101 -Format v4
#   -Net nets\net1.bin        promoted to brain.bin in -WorkDir first (an older, different
#                             brain.bin is kept as brain.bin.bak-<time>); '' leaves brain.bin as is
#   -RunHours 4 -PauseHours 1
#                             session length and the pause after it; -RunHours 0 runs with no
#                             session breaks (until the target, a scheduled pause, battery or STOP_LOOP)
#   -PauseAt 2026-11-26T11:00 -ResumeAt 2026-11-26T18:00
#                             one scheduled pause, in local time (yyyy-MM-ddTHH:mm[:ss], or with a
#                             space instead of the T): the session running at -PauseAt stops cleanly,
#                             the runner waits with the CPU idle (it never suspends the PC for this)
#                             and starts a new session at -ResumeAt. A runner started inside the
#                             window waits for -ResumeAt; a window in the past changes nothing.
#   -PauseMode Idle|Sleep|Hibernate
#                             Idle (default): wait with the CPU idle. Sleep / Hibernate: register a
#                             one-time wake task (WakeToRun) for the end of the pause and suspend.
#                             Waking needs "Allow wake timers" enabled for the active power plan
#                             (Hibernate also needs `powercfg /hibernate on`). Windows can wake
#                             from Sleep or Hibernate but never powers on from a full shutdown;
#                             if wake fails, the pause ends whenever the machine resumes.
#   -RequireAC                pause generation while the laptop runs on battery (default on;
#                             -RequireAC:$false to disable)
#   -Priority BelowNormal     process priority of rusty.exe (keeps the desktop responsive)
#   -WorkDir <repo root>      where rusty runs: brain.bin, STOP and STOP_LOOP live here
#   -Exe target\release\rusty.exe
#   -LogDir logs\gen1         one log per session plus runner.log
#
# Stop for good: create STOP_LOOP in the working directory (New-Item STOP_LOOP). The current
# session stops cleanly within about a minute and the runner exits; it refuses to start again
# until STOP_LOOP is deleted. Restart after a reboot: scripts\install_gen1_task.ps1.

param(
    [long]$Games = 1000000,
    [int]$Nodes = 5000,
    [int]$Threads = 12,
    [string]$Out = "data\gen1.bin",
    [long]$Seed = 101,
    [ValidateSet("v3", "v4")][string]$Format = "v4",
    [string]$Net = "nets\net1.bin",
    [double]$RunHours = 4,
    [double]$PauseHours = 1,
    [string]$PauseAt = "",
    [string]$ResumeAt = "",
    [ValidateSet("Idle", "Sleep", "Hibernate")][string]$PauseMode = "Idle",
    [switch]$RequireAC = $true,
    [ValidateSet("Idle", "BelowNormal", "Normal")][string]$Priority = "BelowNormal",
    [string]$WorkDir = "",
    [string]$Exe = "",
    [string]$LogDir = "",
    [int]$StopTimeoutMinutes = 15
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $WorkDir) { $WorkDir = $repo }
$WorkDir = (Resolve-Path $WorkDir).Path
function Resolve-Under([string]$base, [string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return [System.IO.Path]::GetFullPath((Join-Path $base $p))
}
if (-not $Exe) { $Exe = Join-Path $repo "target\release\rusty.exe" }
$Exe = Resolve-Under $repo $Exe
$OutPath = Resolve-Under $WorkDir $Out
if ($Net) { $NetPath = Resolve-Under $WorkDir $Net } else { $NetPath = "" }
if (-not $LogDir) { $LogDir = Join-Path $WorkDir ("logs\" + [System.IO.Path]::GetFileNameWithoutExtension($OutPath)) }
$LogDir = Resolve-Under $WorkDir $LogDir
$StopFile = Join-Path $WorkDir "STOP"
$StopLoop = Join-Path $WorkDir "STOP_LOOP"
$StatePath = "$OutPath.runner.json"
$DoneMarker = "$OutPath.done"
$WakeTask = "RustyNNUE datagen wake ($([System.IO.Path]::GetFileNameWithoutExtension($OutPath)))"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutPath) | Out-Null
$RunnerLog = Join-Path $LogDir "runner.log"

function Write-Log([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $RunnerLog -Value $line -Encoding UTF8
}

# ---- scheduled pause (-PauseAt / -ResumeAt) ----
function ConvertTo-LocalTime([string]$s, [string]$name) {
    $formats = [string[]]@("yyyy-MM-ddTHH:mm", "yyyy-MM-ddTHH:mm:ss", "yyyy-MM-dd HH:mm", "yyyy-MM-dd HH:mm:ss")
    $t = [datetime]::MinValue
    if (-not [datetime]::TryParseExact($s.Trim(), $formats, [System.Globalization.CultureInfo]::InvariantCulture,
            [System.Globalization.DateTimeStyles]::AssumeLocal, [ref]$t)) {
        Write-Log "bad $name '$s': use a local date and time like 2026-11-26T11:00"
        throw "bad $name '$s': use a local date and time like 2026-11-26T11:00"
    }
    return $t
}
$pauseStart = $null
$pauseEnd = $null
if ($PauseAt -or $ResumeAt) {
    if (-not ($PauseAt -and $ResumeAt)) { Write-Log "-PauseAt and -ResumeAt go together"; throw "-PauseAt and -ResumeAt go together" }
    $pauseStart = ConvertTo-LocalTime $PauseAt "-PauseAt"
    $pauseEnd = ConvertTo-LocalTime $ResumeAt "-ResumeAt"
    if ($pauseEnd -le $pauseStart) { Write-Log "-ResumeAt must be later than -PauseAt"; throw "-ResumeAt must be later than -PauseAt" }
}

# ---- single instance (the Task Scheduler helper starts the runner every 15 minutes) ----
$mutexName = "Local\RustyNNUE_datagen_" + ([System.BitConverter]::ToString(
    [System.Security.Cryptography.SHA1]::Create().ComputeHash([System.Text.Encoding]::UTF8.GetBytes($OutPath.ToLowerInvariant())))).Replace("-", "").Substring(0, 16)
$mutex = New-Object System.Threading.Mutex($false, $mutexName)
$owned = $false
try { $owned = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $owned = $true }
if (-not $owned) {
    Write-Host "another runner for $OutPath is already active; exiting"
    exit 0
}

try {
    if (Test-Path $StopLoop) {
        Write-Log "STOP_LOOP exists in $WorkDir; delete it to let the runner continue"
        exit 0
    }
    if (Test-Path $DoneMarker) {
        Write-Log "$OutPath is complete ($DoneMarker exists); nothing to do"
        exit 0
    }
    if (-not (Test-Path $Exe)) { throw "engine not found: $Exe (build it with cargo build --release)" }

    # ---- state: one entry per session (seed, log, games once counted) ----
    function Read-State {
        if (Test-Path $StatePath) {
            $s = Get-Content -Raw -Path $StatePath | ConvertFrom-Json
            return @{ target = [long]$s.target; base_seed = [long]$s.base_seed; sessions = @($s.sessions | Where-Object { $_ -ne $null }) }
        }
        return @{ target = $Games; base_seed = $Seed; sessions = @() }
    }
    function Save-State($st) {
        $obj = [ordered]@{ out = $OutPath; target = $st.target; base_seed = $st.base_seed; sessions = @($st.sessions) }
        $tmp = "$StatePath.tmp"
        ($obj | ConvertTo-Json -Depth 5) | Set-Content -Path $tmp -Encoding UTF8
        Move-Item -Force -Path $tmp -Destination $StatePath
    }
    function Get-LogGames([string]$log) {
        # Final summary if the session ended normally, else its last progress line.
        if (-not (Test-Path $log)) { return 0 }
        $text = Get-Content -Raw -Path $log
        if (-not $text) { return 0 }
        $m = [regex]::Matches($text, '\[DATAGEN\] (?:stopped|done): (\d+) games')
        if ($m.Count -gt 0) { return [long]$m[$m.Count - 1].Groups[1].Value }
        $m = [regex]::Matches($text, '\[DATAGEN\] (\d+)/\d+ games')
        if ($m.Count -gt 0) { return [long]$m[$m.Count - 1].Groups[1].Value }
        return 0
    }
    function Get-Total($st) {
        $t = [long]0
        foreach ($s in $st.sessions) { if ($null -ne $s.games) { $t += [long]$s.games } }
        return $t
    }
    function Get-OurDatagen {
        $leaf = [System.IO.Path]::GetFileName($OutPath)
        @(Get-CimInstance Win32_Process -Filter "Name = 'rusty.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -and $_.CommandLine -match 'datagen' -and $_.CommandLine -match [regex]::Escape($leaf) })
    }
    function Test-OnBattery {
        try {
            Add-Type -AssemblyName System.Windows.Forms
            return ([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq [System.Windows.Forms.PowerLineStatus]::Offline)
        } catch { return $false }
    }
    function Stop-Datagen([int[]]$ids, [string]$why) {
        Write-Log "stopping datagen ($why): creating STOP"
        New-Item -ItemType File -Force -Path $StopFile | Out-Null
        $deadline = (Get-Date).AddMinutes($StopTimeoutMinutes)
        while ((Get-Date) -lt $deadline) {
            $alive = @($ids | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
            if ($alive.Count -eq 0) { break }
            Start-Sleep -Seconds 5
        }
        $alive = @($ids | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
        if ($alive.Count -gt 0) {
            Write-Log "datagen did not exit within $StopTimeoutMinutes min; killing it (the data file stays valid)"
            $alive | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 2
        }
        Remove-Item -Force -ErrorAction SilentlyContinue $StopFile
    }
    function Wait-Until([datetime]$until, [string]$what) {
        # Wall-clock wait in short steps, so a sleep / hibernate in between simply ends it early.
        while ((Get-Date) -lt $until) {
            if (Test-Path $StopLoop) { return $false }
            Start-Sleep -Seconds 20
        }
        return $true
    }
    function Invoke-Suspend([datetime]$wakeAt) {
        $hib = ($PauseMode -eq "Hibernate")
        try {
            $action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c exit 0"
            $trigger = New-ScheduledTaskTrigger -Once -At $wakeAt
            $settings = New-ScheduledTaskSettingsSet -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
            Register-ScheduledTask -TaskName $WakeTask -Action $action -Trigger $trigger -Settings $settings -Description "Wakes the PC at the end of a RustyNNUE datagen pause" -Force | Out-Null
            Write-Log ("wake timer set for {0:HH:mm}; suspending ({1})" -f $wakeAt, $PauseMode)
        } catch {
            Write-Log "could not register the wake task ($($_.Exception.Message)); pausing idle instead"
            return
        }
        Add-Type -AssemblyName System.Windows.Forms
        $state = if ($hib) { [System.Windows.Forms.PowerState]::Hibernate } else { [System.Windows.Forms.PowerState]::Suspend }
        $ok = [System.Windows.Forms.Application]::SetSuspendState($state, $false, $false)
        if (-not $ok) { Write-Log "$PauseMode was refused by Windows (for Hibernate: powercfg /hibernate on); pausing idle instead" }
        else { Write-Log "resumed from $PauseMode" }
    }
    function Remove-WakeTask {
        Unregister-ScheduledTask -TaskName $WakeTask -Confirm:$false -ErrorAction SilentlyContinue
    }

    $plan = if ($RunHours -gt 0) { "sessions of $RunHours h, pauses of $PauseHours h ($PauseMode)" } else { "no session breaks" }
    if ($pauseStart) { $plan += " | scheduled pause {0:yyyy-MM-dd HH:mm} to {1:yyyy-MM-dd HH:mm}" -f $pauseStart, $pauseEnd }
    Write-Log "runner start: $OutPath | target $Games games | $Threads threads, $Nodes nodes | $plan"

    # ---- a datagen left running by a killed runner, and a stale STOP ----
    # @() matters: a single CimInstance has no usable .Count.
    $orphans = @(Get-OurDatagen)
    if ($orphans.Count -gt 0) {
        Stop-Datagen ($orphans | ForEach-Object { [int]$_.ProcessId }) "left running by an earlier runner"
    }
    if (Test-Path $StopFile) {
        Write-Log "removing a stale STOP file"
        Remove-Item -Force $StopFile
    }

    # ---- promote the net ----
    $brain = Join-Path $WorkDir "brain.bin"
    if ($NetPath) {
        if (-not (Test-Path $NetPath)) { throw "net not found: $NetPath" }
        $same = (Test-Path $brain) -and ((Get-FileHash $brain -Algorithm SHA256).Hash -eq (Get-FileHash $NetPath -Algorithm SHA256).Hash)
        if (-not $same) {
            if (Test-Path $brain) {
                $bak = "$brain.bak-" + (Get-Date -Format "yyyyMMdd-HHmmss")
                Move-Item -Path $brain -Destination $bak
                Write-Log "kept the previous brain.bin as $bak"
            }
            Copy-Item -Path $NetPath -Destination $brain
            Write-Log "promoted $NetPath to brain.bin"
        }
    }

    $st = Read-State
    if ($st.target -ne $Games) { Write-Log "target changed from $($st.target) to $Games games"; $st.target = $Games }
    $quickFails = 0
    while ($true) {
        # Count sessions that ended without being counted (crash, kill, power loss).
        foreach ($s in $st.sessions) {
            if ($null -eq $s.games) { $s.games = Get-LogGames $s.log; Write-Log "counted session $($s.n) from its log: $($s.games) games" }
        }
        Save-State $st
        $total = Get-Total $st
        if ($total -ge $st.target) {
            Set-Content -Path $DoneMarker -Value ("{0} games in {1} sessions, finished {2}" -f $total, $st.sessions.Count, (Get-Date -Format s))
            Write-Log "done: $total of $($st.target) games in $OutPath"
            break
        }
        if (Test-Path $StopLoop) { Write-Log "STOP_LOOP found; exiting"; break }
        if ($pauseStart -and (Get-Date) -ge $pauseStart -and (Get-Date) -lt $pauseEnd) {
            Write-Log ("scheduled pause until {0:yyyy-MM-dd HH:mm}" -f $pauseEnd)
            if (-not (Wait-Until $pauseEnd "scheduled pause")) { Write-Log "STOP_LOOP found during the scheduled pause; exiting"; break }
            Write-Log "scheduled pause over"
            continue
        }
        if ($RequireAC -and (Test-OnBattery)) {
            Write-Log "on battery: waiting for AC power"
            while ((Test-OnBattery) -and -not (Test-Path $StopLoop)) { Start-Sleep -Seconds 30 }
            continue
        }

        # Never two writers on one file: stop any other datagen on it first.
        $others = @(Get-OurDatagen)
        if ($others.Count -gt 0) {
            Stop-Datagen ($others | ForEach-Object { [int]$_.ProcessId }) "another datagen is writing $OutPath"
            continue
        }
        $n = $st.sessions.Count + 1
        $seed = $st.base_seed + $st.sessions.Count
        $remaining = $st.target - $total
        $log = Join-Path $LogDir ("session{0:D3}_{1}.log" -f $n, (Get-Date -Format "yyyyMMdd-HHmmss"))
        $outArg = "out=$OutPath"
        if ($outArg -match '\s') { $outArg = '"' + $outArg + '"' }
        $argList = @("datagen", "$remaining", "$Nodes", "$Threads", $outArg, "seed=$seed", "format=$Format", "resume")
        $session = [pscustomobject]@{ n = $n; seed = $seed; log = $log; started = (Get-Date -Format s); games = $null }
        $st.sessions = @($st.sessions) + $session
        Save-State $st
        Write-Log ("session {0}: {1} of {2} games done, {3} to go | seed {4} | log {5}" -f $n, $total, $st.target, $remaining, $seed, $log)
        $p = Start-Process -FilePath $Exe -ArgumentList $argList -WorkingDirectory $WorkDir -NoNewWindow -PassThru `
            -RedirectStandardOutput $log -RedirectStandardError "$log.err"
        $null = $p.Handle
        try { $p.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::$Priority } catch { }
        $sessionStart = Get-Date
        $deadline = if ($RunHours -gt 0) { $sessionStart.AddHours($RunHours) } else { [datetime]::MaxValue }
        $deadlineReason = "$RunHours h session over"
        # A session that would run into the scheduled pause ends when the pause begins. Comparing
        # with the window's end also catches a session that began just after -PauseAt: it stops at once.
        if ($pauseStart -and $sessionStart -lt $pauseEnd -and $pauseStart -lt $deadline) {
            $deadline = $pauseStart
            $deadlineReason = "scheduled pause"
        }
        $reason = ""
        $netChecked = (-not $NetPath)
        $lastReport = Get-Date
        while ($true) {
            if ($p.HasExited) { break }
            if (-not $netChecked -and (Test-Path $log)) {
                $head = Get-Content -Path $log -TotalCount 12 -ErrorAction SilentlyContinue | Out-String
                if ($head -match 'loaded .*brain\.bin') { $netChecked = $true; Write-Log ("net: " + ([regex]::Match($head, 'loaded brain\.bin[^\r\n]*')).Value) }
                elseif ($head -match 'classical evaluation|brain\.bin not used') {
                    $reason = "brain.bin did not load (see $log)"
                    Stop-Datagen @($p.Id) $reason
                    break
                }
            }
            if (Test-Path $StopLoop) { $reason = "STOP_LOOP"; Stop-Datagen @($p.Id) $reason; break }
            if ($RequireAC -and (Test-OnBattery)) { $reason = "on battery"; Stop-Datagen @($p.Id) $reason; break }
            if ((Get-Date) -ge $deadline) { $reason = $deadlineReason; Stop-Datagen @($p.Id) $reason; break }
            if (((Get-Date) - $lastReport).TotalMinutes -ge 10) {
                $lastReport = Get-Date
                $last = Get-Content -Path $log -Tail 3 -ErrorAction SilentlyContinue | Where-Object { $_ -match '^\[DATAGEN\] \d+/' } | Select-Object -Last 1
                if ($last) { Write-Log ($last -replace ' \| skipped.*', '') }
            }
            Start-Sleep -Seconds 15
        }
        $p.WaitForExit()
        $session.games = Get-LogGames $log
        $session | Add-Member -NotePropertyName ended -NotePropertyValue (Get-Date -Format s) -Force
        Save-State $st
        $mins = ((Get-Date) - $sessionStart).TotalMinutes
        $total = Get-Total $st
        Write-Log ("session {0} ended ({1}): {2} games in {3:N0} min, total {4} of {5} ({6:N1} %)" -f $n, $(if ($reason) { $reason } else { "datagen exited, code $($p.ExitCode)" }), $session.games, $mins, $total, $st.target, (100.0 * $total / $st.target))
        if ($reason -like "brain.bin did not load*") { throw $reason }
        if ($reason -eq "STOP_LOOP") { Write-Log "STOP_LOOP found; exiting"; break }
        if ($total -ge $st.target) { continue }
        if (-not $reason) {
            # datagen exited on its own before the target: a crash or an error.
            if ($mins -lt 5) { $quickFails++ } else { $quickFails = 0 }
            if ($quickFails -ge 3) { throw "datagen exited early three times in a row; see $log and $log.err" }
            Write-Log "datagen exited early; restarting in 1 min"
            Start-Sleep -Seconds 60
            continue
        }
        $quickFails = 0
        # The top of the loop waits out a scheduled pause (and waits for AC power).
        if ($reason -eq "on battery" -or $reason -eq "scheduled pause") { continue }

        # ---- pause ----
        $until = (Get-Date).AddHours($PauseHours)
        Write-Log ("pause until {0:HH:mm} ({1})" -f $until, $PauseMode)
        if ($PauseMode -ne "Idle" -and $PauseHours -gt 0) {
            Invoke-Suspend $until
        }
        $completed = Wait-Until $until "pause"
        Remove-WakeTask
        if (-not $completed) { Write-Log "STOP_LOOP found during the pause; exiting"; break }
    }
}
finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $StopFile
    if ($owned) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
