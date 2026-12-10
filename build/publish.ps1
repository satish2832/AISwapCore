<#
.SYNOPSIS  Publishes HyperSwap Studio (self-contained, win-x64) and zips it.
.PARAMETER Flavor  Cpu (default), DirectMl (any DX12 GPU: Intel/AMD/NVIDIA), or Gpu (NVIDIA CUDA).
.EXAMPLE   pwsh build\publish.ps1 -Flavor DirectMl
#>
param([ValidateSet('Cpu','DirectMl','Gpu')][string]$Flavor = 'DirectMl', [string]$Configuration = 'Release')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$out  = Join-Path $root "artifacts\publish-$($Flavor.ToLower())"
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
dotnet publish "$root\src\HyperSwapStudio.WPF\HyperSwapStudio.WPF.csproj" -c $Configuration -r win-x64 --self-contained true `
    -p:OnnxRuntimeFlavor=$Flavor -p:DebugType=none -o $out
if ($LASTEXITCODE -ne 0) { throw "publish failed" }
$zip = Join-Path $root "artifacts\HyperSwapStudio-$($Flavor.ToLower())-win-x64.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path "$out\*" -DestinationPath $zip
$size = [math]::Round((Get-Item $zip).Length / 1MB, 1)
"Published: $out"
"Zip:       $zip ($size MB)"
"SHA256:    $((Get-FileHash $zip -Algorithm SHA256).Hash)"
