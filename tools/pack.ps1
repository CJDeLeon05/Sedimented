# Builds the Thunderstore zip: dist/bigbootyteam-<name>-<version>.zip (same layout as the team's other mods:
# manifest, README, CHANGELOG and icon at the root; the DLL, the asset bundle and the sounds under plugins/).
# Run `dotnet build -c Release` first.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$manifest = Get-Content "$root/package/manifest.json" -Raw | ConvertFrom-Json
$name = $manifest.name; $ver = $manifest.version_number
$dll = "$root/bin/Release/netstandard2.1/$name.dll"
if (!(Test-Path $dll)) { throw "$dll not found: run dotnet build -c Release first" }
$stage = "$root/obj/pack"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory "$stage/plugins/sounds" -Force | Out-Null
foreach ($f in "manifest.json", "README.md", "CHANGELOG.md", "icon.png") { Copy-Item "$root/package/$f" $stage }
Copy-Item $dll "$stage/plugins"
Copy-Item "$root/model/bundle/sedimented" "$stage/plugins"
Copy-Item "$root/package/sounds/*.ogg" "$stage/plugins/sounds"
New-Item -ItemType Directory "$root/dist" -Force | Out-Null
$zip = "$root/dist/bigbootyteam-$name-$ver.zip"
if (Test-Path $zip) { Remove-Item $zip }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($stage, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $false)
Remove-Item -Recurse -Force $stage
Write-Host "packed $zip ($([math]::Round((Get-Item $zip).Length / 1MB, 1)) MB)"
