param([int]$Minutes = 5, [string]$Out = "c:\My_Practice\AISwapCore\research\soak_result.txt")
# Drives the real WPF app through UI Automation with a looping test video as the "camera", sampling resource use.
$ErrorActionPreference = 'Stop'
$root = "c:\My_Practice\AISwapCore"
$appData = "$env:APPDATA\HyperSwapStudio"; $local = "$env:LOCALAPPDATA\HyperSwapStudio"
$bak = $null; if (Test-Path "$appData\settings.json") { $bak = "$appData\settings.json.bak-soak"; Copy-Item "$appData\settings.json" $bak -Force }
New-Item -ItemType Directory -Force $appData, "$local\FaceProfiles\Lena" | Out-Null
Copy-Item "$root\research\images\lena.jpg" "$local\FaceProfiles\Lena\source.jpg" -Force
'{"name":"Lena","createdUtc":"2026-12-08T00:00:00Z"}' | Set-Content "$local\FaceProfiles\Lena\metadata.json"
@{ CameraFilePath = "$root\research\images\astronaut_moving.avi"; ActiveProfile = 'Lena'; ResponsibleUseAccepted = $true; ModelDirectory = "$root\research\models"; InputWidth = 512; InputHeight = 512; InputFps = 15; OutputWidth = 512; OutputHeight = 512; OutputFps = 30; ProcessingMaxWidth = 512; InferenceMode = 'Cpu' } | ConvertTo-Json | Set-Content "$appData\settings.json"
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
function Find($r, $name) { $c = New-Object System.Windows.Automation.AndCondition((New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::NameProperty, $name)), (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Button))); $r.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $c) }
function Click($el) { $el.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke() }
$lines = @()
try {
    $p = Start-Process "$root\src\HyperSwapStudio.WPF\bin\Debug\net10.0-windows\win-x64\HyperSwapStudio.WPF.exe" -PassThru
    Start-Sleep 7; $p.Refresh()
    $win = [System.Windows.Automation.AutomationElement]::FromHandle($p.MainWindowHandle)
    Click (Find $win '▶ Start processing')
    Start-Sleep 20
    $end = (Get-Date).AddMinutes($Minutes); $i = 0
    while ((Get-Date) -lt $end) {
        $p.Refresh()
        $lines += "{0:HH:mm:ss}  t+{1,3}s  WS={2,5} MB  Private={3,5} MB  Handles={4,5}  Threads={5,3}  Responding={6}" -f (Get-Date), ($i * 30), [int]($p.WorkingSet64 / 1MB), [int]($p.PrivateMemorySize64 / 1MB), $p.HandleCount, $p.Threads.Count, $p.Responding
        $lines[-1] | Out-File $Out -Append -Encoding utf8
        Start-Sleep 30; $i++
    }
    Click (Find $win '■ Stop'); Start-Sleep 3; $p.Refresh()
    "after stop: WS=$([int]($p.WorkingSet64/1MB)) MB Private=$([int]($p.PrivateMemorySize64/1MB)) MB Handles=$($p.HandleCount) Threads=$($p.Threads.Count)" | Out-File $Out -Append -Encoding utf8
    [void]$p.CloseMainWindow(); $sw = [Diagnostics.Stopwatch]::StartNew(); while (-not $p.HasExited -and $sw.Elapsed.TotalSeconds -lt 20) { Start-Sleep -Milliseconds 200 }
    "exited cleanly: $($p.HasExited)" | Out-File $Out -Append -Encoding utf8
}
finally {
    Get-Process HyperSwapStudio.WPF -ErrorAction SilentlyContinue | Stop-Process -Force
    if ($bak) { Move-Item $bak "$appData\settings.json" -Force } else { Remove-Item "$appData\settings.json" -ErrorAction SilentlyContinue }
    Remove-Item "$local\FaceProfiles\Lena" -Recurse -Force -ErrorAction SilentlyContinue
    "DONE" | Out-File $Out -Append -Encoding utf8
}
