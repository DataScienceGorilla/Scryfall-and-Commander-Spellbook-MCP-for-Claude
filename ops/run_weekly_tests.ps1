# Weekly regression run: the unit tests (tests/) plus the pre-deploy smoke test, with the SAME
# Python the advisor server runs on, so a dependency drift (e.g. a ChromaDB that can't read the
# corpus) shows up here instead of as a silently failing search. Free - no Anthropic calls.
#
# Appends a summary to weekly_tests.log (full output of the last run in weekly_tests.last.log)
# and pops a Windows notification when anything fails. Run by the "MTG Advisor Weekly Tests"
# scheduled task (install_weekly_tests.ps1), or by hand:
#
#   powershell -ExecutionPolicy Bypass -File ops\run_weekly_tests.ps1
param(
    [string]$Python = $(if ($env:ADVISOR_PYTHON) { $env:ADVISOR_PYTHON } else { "python" })
)
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Log = Join-Path $Root "weekly_tests.log"
$Last = Join-Path $Root "weekly_tests.last.log"
$env:PYTHONIOENCODING = "utf-8"

function Run-Step($label, [string[]]$pyArgs) {
    "===== $label =====" | Out-File $Last -Append -Encoding utf8
    $out = & $Python @pyArgs 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $out | Where-Object { $_ -notmatch "Failed to send telemetry" } | Out-File $Last -Append -Encoding utf8
    return @{ ok = ($code -eq 0); out = $out }
}

"Weekly tests {0:yyyy-MM-dd HH:mm}" -f (Get-Date) | Out-File $Last -Encoding utf8
$unit = Run-Step "unit tests" @("-m", "unittest", "discover", "-s", "tests", "-v")
$smoke = Run-Step "smoke test" @("tests\smoke_test.py")

$unitSummary = ($unit.out | Where-Object { $_ -match "^(Ran |OK|FAILED)" }) -join " "
$smokeSummary = ($smoke.out | Where-Object { $_ -match "SMOKE TEST" }) -join " "
$ok = $unit.ok -and $smoke.ok
$line = "{0:yyyy-MM-dd HH:mm} | {1} | unit: {2} | smoke: {3}" -f (Get-Date), ($(if ($ok) { "PASS" } else { "FAIL" })), $unitSummary, $smokeSummary
Add-Content -Path $Log -Value $line -Encoding utf8

if (-not $ok) {
    try {
        [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
        [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
        $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
        $xml.LoadXml("<toast><visual><binding template='ToastGeneric'><text>MTG Advisor: weekly tests FAILED</text><text>See weekly_tests.last.log in the advisor folder.</text></binding></visual></toast>")
        $appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show(
            [Windows.UI.Notifications.ToastNotification]::new($xml))
    } catch {}
    exit 1
}
exit 0
