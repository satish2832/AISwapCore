$ErrorActionPreference = 'Stop'
$root = "c:\My_Practice\AISwapCore"; $appData = "$env:APPDATA\HyperSwapStudio"; $local = "$env:LOCALAPPDATA\HyperSwapStudio"
$bak = $null; if (Test-Path "$appData\settings.json") { $bak = "$appData\settings.json.bak-chk"; Copy-Item "$appData\settings.json" $bak -Force }
New-Item -ItemType Directory -Force $appData, "$local\FaceProfiles\Lena" | Out-Null
Copy-Item "$root\research\images\lena.jpg" "$local\FaceProfiles\Lena\source.jpg" -Force
'{"name":"Lena","createdUtc":"2026-12-08T00:00:00Z"}' | Set-Content "$local\FaceProfiles\Lena\metadata.json"
@{ CameraFilePath = "$root\research\images\astronaut_moving.avi"; ActiveProfile = 'Lena'; ResponsibleUseAccepted = $true; InputWidth = 512; InputHeight = 512; InputFps = 15; OutputWidth = 512; OutputHeight = 512; ProcessingMaxWidth = 512; InferenceMode = 'Cpu' } | ConvertTo-Json | Set-Content "$appData\settings.json"
Add-Type -AssemblyName System.Drawing, UIAutomationClient, UIAutomationTypes
Add-Type @'
using System; using System.Runtime.InteropServices;
public static class W4 { [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
 [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
 [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
 [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint f); }
'@
[void][W4]::SetProcessDPIAware()
function Shot($hwnd, $path) { $r = New-Object W4+RECT; [void][W4]::GetWindowRect($hwnd, [ref]$r); $w = $r.R - $r.L; $h = $r.B - $r.T; $b = New-Object System.Drawing.Bitmap $w, $h; $g = [System.Drawing.Graphics]::FromImage($b); $dc = $g.GetHdc(); [void][W4]::PrintWindow($hwnd, $dc, 2); $g.ReleaseHdc($dc); $g.Dispose(); $b.Save($path); $b.Dispose() }
$AE = [System.Windows.Automation.AutomationElement]; $TS = [System.Windows.Automation.TreeScope]
function ByName($r, $n) { $r.FindFirst($TS::Descendants, (New-Object System.Windows.Automation.PropertyCondition($AE::NameProperty, $n))) }
function GoPage($win, $title) {
    $t = ByName $win $title; if (-not $t) { return "NOT FOUND: $title" }
    $walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker; $e = $t
    while ($e -and $e.Current.ControlType -ne [System.Windows.Automation.ControlType]::ListItem) { $e = $walker.GetParent($e) }
    $e.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select(); Start-Sleep -Milliseconds 900; return "ok"
}
try {
    $p = Start-Process "$root\src\HyperSwapStudio.WPF\bin\Debug\net10.0-windows\win-x64\HyperSwapStudio.WPF.exe" -PassThru -Environment @{ HYPERSWAP_MODEL_DIR = "$root\research\models" } -ErrorAction SilentlyContinue
    if (-not $p) { $env:HYPERSWAP_MODEL_DIR = "$root\research\models"; $p = Start-Process "$root\src\HyperSwapStudio.WPF\bin\Debug\net10.0-windows\win-x64\HyperSwapStudio.WPF.exe" -PassThru }
    $sw = [Diagnostics.Stopwatch]::StartNew(); while ($sw.Elapsed.TotalSeconds -lt 30) { $p.Refresh(); if ($p.MainWindowHandle -ne [IntPtr]::Zero) { break }; Start-Sleep -Milliseconds 300 }
    Start-Sleep 3
    $win = $AE::FromHandle($p.MainWindowHandle)
    foreach ($pg in 'Face Profiles', 'AI Models', 'Camera Settings', 'Video Settings', 'Inference Settings', 'OBS Integration', 'Performance Monitor', 'Application Settings', 'Logs', 'Dashboard') {
        $r = GoPage $win $pg; $p.Refresh()
        "{0,-22} {1}  alive={2} responding={3}" -f $pg, $r, (-not $p.HasExited), $p.Responding
        if ($pg -in 'AI Models', 'Inference Settings', 'OBS Integration') { Shot $p.MainWindowHandle "$root\research\images\gui2_$($pg -replace ' ','_').png" }
    }
    $start = ByName $win '▶ Start processing'; $start.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
    Start-Sleep 35
    Shot $p.MainWindowHandle "$root\research\images\gui2_running.png"
    $stop = ByName $win '■ Stop'; $stop.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke(); Start-Sleep 2
    [void]$p.CloseMainWindow(); $s2 = [Diagnostics.Stopwatch]::StartNew(); while (-not $p.HasExited -and $s2.Elapsed.TotalSeconds -lt 20) { Start-Sleep -Milliseconds 200 }
    "exited cleanly: $($p.HasExited)"
}
finally {
    Get-Process HyperSwapStudio.WPF -ErrorAction SilentlyContinue | Stop-Process -Force
    if ($bak) { Move-Item $bak "$appData\settings.json" -Force } else { Remove-Item "$appData\settings.json" -ErrorAction SilentlyContinue }
    Remove-Item "$local\FaceProfiles\Lena" -Recurse -Force -ErrorAction SilentlyContinue
}
Get-Content "$local\Logs\*.log" -Tail 40 | Select-String 'ERR|WRN|exception|Optional|landmark' | % { $_.Line.Substring(0, [Math]::Min(250, $_.Line.Length)) } | Select -Last 8
