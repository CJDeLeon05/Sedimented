# Full rebuild: body -> Blender import + AO bake -> texture -> renders -> GLBs -> Unity bundle -> plugin install.
#   pwsh -File tools/build_all.ps1 [-NoUnity] [-NoRender] [-From "<step name>"]   (From: skip the steps before it)
# Each step's output is filtered to its result line; the full logs stay in model/*.log.
param([switch]$NoUnity, [switch]$NoRender, [string]$From = "")
$ErrorActionPreference = "Stop"; $script:started = $false
$root = Split-Path $PSScriptRoot -Parent; Set-Location $root
$blender = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
function Step($name, $script, $ok) {
    if ($From -and $name -ne $From -and -not $script:started) { Write-Host "-- $name (skipped)"; return }
    $script:started = $true
    $t = Get-Date; Write-Host "== $name" -ForegroundColor Cyan
    $out = & $script 2>&1 | Out-String
    $out | Out-File (Join-Path $root "model\build_$($name -replace '\W','_').log")
    if ($out -notmatch "(?m)$ok") { Write-Host $out; throw "$name failed (no '$ok' in its output)" }
    Write-Host ("   {0}  ({1:n0} s)" -f (($out -split "`n" | Select-String "(?m)$ok" | Select-Object -First 1).ToString().Trim(), ((Get-Date) - $t).TotalSeconds))
}
Step "body"       { python tools/build_body.py }                                             "wrote sedimented_model_v2.json"
Step "blender import" { & $blender -b -P blender/sedimented_blender.py -- import2 checker }  "^v2:"
Step "bake ao"    { & $blender -b -P blender/sedimented_blender.py -- bake_ao 2048 }         "baked AO"
Step "texture"    { python tools/build_texture.py }                                          "wrote"
if (-not $NoRender) { Step "renders" { & $blender -b -P blender/sedimented_blender.py -- all2 tex } "rendered" }
Step "glb"        { python tools/export_glb.py }                                             "wrote .*sedimented.glb"
Step "glb view"   { python tools/export_glb.py --view }                                      "wrote .*sedimented_view.glb"
if (-not $NoUnity) {
    Step "unity"  { powershell -NoProfile -ExecutionPolicy Bypass -File tools/unity_build.ps1 v2; Get-Content model/unity_build.log } "bundle written"
    Step "plugin" { dotnet build -c Release }                                                "Build succeeded"
}
Write-Host "done" -ForegroundColor Green
