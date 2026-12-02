# Rebuilds the prefab + asset bundle + previews from model/ using the game's exact Unity version.
$unity = "Z:\Unity\Hub\Editor\6000.3.28f1\Editor\Unity.exe"
$proj  = "Z:\UnityProjects\SedimentedModel"
$model = Join-Path (Split-Path $PSScriptRoot -Parent) "model"
$log   = Join-Path $model "unity_build.log"
if (Test-Path $log) { Remove-Item $log }
$variant = if ($args.Count -gt 0) { $args[0] } else { "" }
$args = @("-batchmode","-projectPath","`"$proj`"","-executeMethod","SedimentedImporter.BuildAll","-quit","-logFile","`"$log`"","-modelDir","`"$model`"","-modelVariant","`"$variant`"")
$p = Start-Process -FilePath $unity -ArgumentList $args -Wait -PassThru
Write-Host "exit $($p.ExitCode)"
Get-Content $log | Select-String -Pattern "\[Sedimented\]|error CS|Exception|Failed|Aborting" | Select-Object -First 30
