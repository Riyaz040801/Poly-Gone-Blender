param(
    [switch]$ExtractDev
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$WheelsDir = Join-Path $RepoRoot "poly_gone\wheels"
New-Item -ItemType Directory -Force -Path $WheelsDir | Out-Null

$Wheels = @(
    @{
        Name = "manifold3d-4.0.0-cp311-cp311-win_amd64.whl"
        Url  = "https://files.pythonhosted.org/packages/d3/1c/0628dd35b5c777eecf0ac0c4e7df6d5ac9a6eb9fe7f803302fd52f204330/manifold3d-4.0.0-cp311-cp311-win_amd64.whl"
        PyTag = "311"
    },
    @{
        Name = "manifold3d-4.0.0-cp313-cp313-win_amd64.whl"
        Url  = "https://files.pythonhosted.org/packages/53/45/40aa35698e47ebef0711200922ec58fbe54e578e70fa2f50fbd42d890e74/manifold3d-4.0.0-cp313-cp313-win_amd64.whl"
        PyTag = "313"
    },
    @{
        Name = "fast_simplification-0.2.0-cp311-cp311-win_amd64.whl"
        Url  = "https://files.pythonhosted.org/packages/83/d4/a5604279d507b3cb9f06868f2bb49b8d7d8fc9de197c624bc165222a8589/fast_simplification-0.2.0-cp311-cp311-win_amd64.whl"
        PyTag = "311"
    },
    @{
        Name = "fast_simplification-0.2.0-cp313-cp313-win_amd64.whl"
        Url  = "https://files.pythonhosted.org/packages/9b/bb/93f22f95086c6a74072420aa6220912f124699a78c682e54e35cf0b7a66b/fast_simplification-0.2.0-cp313-cp313-win_amd64.whl"
        PyTag = "313"
    }
)

foreach ($w in $Wheels) {
    $dest = Join-Path $WheelsDir $w.Name
    if (-not (Test-Path $dest)) {
        Write-Host "Downloading $($w.Name)..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri $w.Url -OutFile $dest
    } else {
        Write-Host "Cached $($w.Name)" -ForegroundColor DarkGray
    }

    if ($ExtractDev) {
        $devDir = Join-Path $RepoRoot ".dev_site_py$($w.PyTag)"
        New-Item -ItemType Directory -Force -Path $devDir | Out-Null
        $zipCopy = Join-Path $env:TEMP "$($w.Name).zip"
        try {
            Copy-Item -Path $dest -Destination $zipCopy -Force
            Expand-Archive -Path $zipCopy -DestinationPath $devDir -Force
        } finally {
            if (Test-Path $zipCopy) {
                Remove-Item $zipCopy -Force -ErrorAction SilentlyContinue
            }
        }
        Get-ChildItem $devDir -Directory -Filter "*.data" | ForEach-Object {
            $platlib = Join-Path $_.FullName "platlib"
            if (Test-Path $platlib) {
                Copy-Item -Path (Join-Path $platlib "*") -Destination $devDir -Recurse -Force
            }
        }
    }
}
Write-Host "Wheels ready in $WheelsDir" -ForegroundColor Green
