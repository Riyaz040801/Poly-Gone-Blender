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
        Sha256 = "7297CD09E8F6DB5B8C3DDE750034DE03D45E5EB3AB253A9BEE004A50145C88C7"
    },
    @{
        Name = "manifold3d-4.0.0-cp313-cp313-win_amd64.whl"
        Url  = "https://files.pythonhosted.org/packages/53/45/40aa35698e47ebef0711200922ec58fbe54e578e70fa2f50fbd42d890e74/manifold3d-4.0.0-cp313-cp313-win_amd64.whl"
        PyTag = "313"
        Sha256 = "44908EEA96F3E1EE6E59892C2F5E8E530EA59C7E05F6F590376CB68199F9EFD7"
    },
    @{
        Name = "fast_simplification-0.2.0-cp311-cp311-win_amd64.whl"
        Url  = "https://files.pythonhosted.org/packages/83/d4/a5604279d507b3cb9f06868f2bb49b8d7d8fc9de197c624bc165222a8589/fast_simplification-0.2.0-cp311-cp311-win_amd64.whl"
        PyTag = "311"
        Sha256 = "C83791C8AF1DB1156753A3CB723E4EEFFC2BF9FC46751894C90338D6FC7F779C"
    },
    @{
        Name = "fast_simplification-0.2.0-cp313-cp313-win_amd64.whl"
        Url  = "https://files.pythonhosted.org/packages/9b/bb/93f22f95086c6a74072420aa6220912f124699a78c682e54e35cf0b7a66b/fast_simplification-0.2.0-cp313-cp313-win_amd64.whl"
        PyTag = "313"
        Sha256 = "FE735BD246D54CB7818695B0DF68CE9ABB1F7FABE8EDD651559BDA86466D8B3F"
    },
    @{
        Name   = "quadloom_native-0.5.0-cp311-abi3-win_amd64.whl"
        Url    = "https://github.com/CloudyTabzy/QuadLoom/releases/download/v0.5.0/quadloom_native-0.5.0-cp311-abi3-win_amd64.whl"
        PyTags = @("311", "313")
        Sha256 = "2378BF3B3557C286158C743BBB999C1A72BB4609AF474A0FEE55AC94AEB7F442"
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

    $actual = (Get-FileHash -Path $dest -Algorithm SHA256).Hash
    if ($actual -ne $w.Sha256) {
        Remove-Item $dest -Force -ErrorAction SilentlyContinue
        throw "SHA-256 mismatch for $($w.Name): expected $($w.Sha256), got $actual"
    }
    Write-Host "Verified SHA-256 for $($w.Name)" -ForegroundColor DarkGreen

    if ($ExtractDev) {
        $tags = if ($w.ContainsKey("PyTags")) { $w.PyTags } else { @($w.PyTag) }
        foreach ($tag in $tags) {
            $devDir = Join-Path $RepoRoot ".dev_site_py$tag"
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
}
Write-Host "Wheels ready in $WheelsDir" -ForegroundColor Green
