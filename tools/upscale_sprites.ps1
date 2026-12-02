# Re-run the Real-ESRGAN anime model on sprites/ -> sprites_x4/ (4x).  Tool lives in Z:\Tools\realesrgan.
$root = Split-Path $PSScriptRoot -Parent
& "Z:\Tools\realesrgan\realesrgan-ncnn-vulkan.exe" -i (Join-Path $root "sprites") -o (Join-Path $root "sprites_x4") -n realesrgan-x4plus-anime -s 4 -f png
