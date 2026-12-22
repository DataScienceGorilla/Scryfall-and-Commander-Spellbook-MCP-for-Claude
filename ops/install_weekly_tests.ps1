# Registers (or removes) the "MTG Advisor Weekly Tests" scheduled task: runs run_weekly_tests.ps1
# every Sunday at 10:00 (or at the next logon if the PC was off). Current user only; no admin.
#
#   powershell -ExecutionPolicy Bypass -File ops\install_weekly_tests.ps1
#   powershell -ExecutionPolicy Bypass -File ops\install_weekly_tests.ps1 -Uninstall
param([switch]$Uninstall, [string]$Day = "Sunday", [string]$At = "10:00")

$TaskName = "MTG Advisor Weekly Tests"

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "Removed scheduled task '$TaskName'."
    exit 0
}

$script = Join-Path $PSScriptRoot "run_weekly_tests.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`"" `
    -WorkingDirectory (Split-Path $PSScriptRoot -Parent)
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $Day -At $At
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Weekly regression tests for the MTG Deckbuilding Advisor (results in weekly_tests.log)." -Force | Out-Null
Write-Output "Installed '$TaskName' ($Day $At). Results: weekly_tests.log"
