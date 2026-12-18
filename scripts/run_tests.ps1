param(
    [switch]$BuildExtension
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$TestScript = Join-Path $RepoRoot "poly_gone\tests\run_tests.py"

$Blenders = @(
    "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe",
    "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
)

foreach ($exe in $Blenders) {
    if (-not (Test-Path $exe)) {
        Write-Warning "Skipping missing Blender executable: $exe"
        continue
    }
    Write-Host "=== Running Poly Gone tests on $exe ===" -ForegroundColor Cyan
    & $exe --factory-startup -b --python $TestScript
    if ($LASTEXITCODE -ne 0) {
        throw "Tests failed on $exe with exit code $LASTEXITCODE"
    }
}

if ($BuildExtension) {
    $OutDir = Join-Path $RepoRoot "dist"
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    & "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --factory-startup --command extension build `
        --source-dir (Join-Path $RepoRoot "poly_gone") `
        --output-dir $OutDir
    if ($LASTEXITCODE -ne 0) {
        throw "Extension build failed with exit code $LASTEXITCODE"
    }
}
