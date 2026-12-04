# Registers (or removes) a Windows Task Scheduler task that keeps scripts\run_gen1_loop.ps1 going
# across reboots, crashes, sleep and hibernation (Windows PowerShell 5.1 or later; no admin
# rights needed for a task that runs as you while you are logged on).
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_gen1_task.ps1 [-RunnerArgs "..."]
#   powershell -ExecutionPolicy Bypass -File scripts\install_gen1_task.ps1 -Uninstall
#
# The task starts the runner when you log on and every 15 minutes after that. A second copy of
# the runner exits at once (one runner per output file), and a finished run (<out>.done) or a
# STOP_LOOP file makes it exit too, so the repeats are harmless: they only matter when the
# runner died (crash, Task Manager, a power cut, a reboot). After a reboot the task starts at
# your next logon: Windows never powers a machine on from a full shutdown, and a task that runs
# while nobody is logged on would need your password stored in Task Scheduler.
#
# -RunnerArgs is passed to the runner unchanged, e.g. -RunnerArgs "-Threads 10 -PauseMode Hibernate".
# The task does not start or keep running on battery on its own terms: it is allowed to (so it
# is never killed halfway through a session), and the runner itself pauses generation while the
# laptop is on battery (its -RequireAC default).

param(
    [string]$TaskName = "RustyNNUE gen1 datagen",
    [string]$RunnerArgs = "",
    [int]$EveryMinutes = 15,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $PSScriptRoot "run_gen1_loop.ps1"

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "removed task '$TaskName' (if it existed); a runner that is already going keeps running until STOP_LOOP or the end"
    exit 0
}
if (-not (Test-Path $runner)) { throw "runner not found: $runner" }

$psArgs = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Minimized -File `"$runner`""
if ($RunnerArgs) { $psArgs += " $RunnerArgs" }
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $psArgs -WorkingDirectory $repo
$user = "$env:USERDOMAIN\$env:USERNAME"
$atLogon = New-ScheduledTaskTrigger -AtLogOn -User $user
$repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes $EveryMinutes) -RepetitionDuration (New-TimeSpan -Days 3650)
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger @($atLogon, $repeat) -Settings $settings -Principal $principal `
    -Description "Keeps scripts\run_gen1_loop.ps1 (RustyNNUE self-play generation) running; remove with install_gen1_task.ps1 -Uninstall" -Force | Out-Null
Write-Host "registered task '$TaskName':"
Write-Host "  powershell.exe $psArgs"
Write-Host "  at logon of $user and every $EveryMinutes min; the first start is within a minute"
Write-Host "check it with: Get-ScheduledTask -TaskName '$TaskName' | Get-ScheduledTaskInfo"
