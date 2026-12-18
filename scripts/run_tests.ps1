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

    $StageDir = Join-Path $env:TEMP ("poly_gone_stage_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
    try {
        Copy-Item -Path (Join-Path $RepoRoot "poly_gone\*") -Destination $StageDir -Recurse -Force
        Remove-Item -Path (Join-Path $StageDir "tests") -Recurse -Force -ErrorAction SilentlyContinue
        Get-ChildItem -Path $StageDir -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

        & "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --factory-startup --command extension build `
            --source-dir $StageDir `
            --output-dir $OutDir
        if ($LASTEXITCODE -ne 0) {
            throw "Extension build failed with exit code $LASTEXITCODE"
        }
    } finally {
        if (Test-Path $StageDir) {
            Remove-Item -Path $StageDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}
