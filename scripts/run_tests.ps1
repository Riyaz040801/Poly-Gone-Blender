param(
    [string[]]$BlenderExe = @(
        "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe",
        "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
        "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    ),
    [switch]$ModelMatrix,
    [switch]$BuildExtension,
    [switch]$VerifyInstall
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$TestScript = Join-Path $RepoRoot "poly_gone\tests\run_tests.py"
$MatrixScript = Join-Path $RepoRoot "poly_gone\tests\model_matrix.py"

$ValidBlenders = @()
foreach ($exe in $BlenderExe) {
    if (-not (Test-Path $exe)) {
        Write-Warning "Skipping missing Blender executable: $exe"
        continue
    }
    $ValidBlenders += $exe
}

if ($ValidBlenders.Count -eq 0) {
    throw "No valid Blender executable found in: $($BlenderExe -join ', ')"
}

foreach ($exe in $ValidBlenders) {
    Write-Host "=== Running Poly Gone tests on $exe ===" -ForegroundColor Cyan
    & $exe --factory-startup -b --python-exit-code 1 --python $TestScript
    if ($LASTEXITCODE -ne 0) {
        throw "Tests failed on $exe with exit code $LASTEXITCODE"
    }

    if ($ModelMatrix) {
        Write-Host "=== Running the model matrix on $exe ===" -ForegroundColor Cyan
        & $exe --factory-startup -b --python-exit-code 1 --python $MatrixScript
        if ($LASTEXITCODE -ne 0) {
            throw "Model matrix failed on $exe with exit code $LASTEXITCODE"
        }
    }
}

if ($BuildExtension) {
    $OutDir = Join-Path $RepoRoot "dist"
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

    $BuildExe = $ValidBlenders[0]
    $StageDir = Join-Path $env:TEMP ("poly_gone_stage_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
    try {
        Copy-Item -Path (Join-Path $RepoRoot "poly_gone\*") -Destination $StageDir -Recurse -Force
        Remove-Item -Path (Join-Path $StageDir "tests") -Recurse -Force -ErrorAction SilentlyContinue
        Get-ChildItem -Path $StageDir -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

        Write-Host "=== Building extension with $BuildExe ===" -ForegroundColor Cyan
        & $BuildExe --factory-startup --command extension build `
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

    if ($VerifyInstall) {
        $LatestZip = Get-ChildItem -Path $OutDir -Filter "poly_gone-*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($null -eq $LatestZip) {
            throw "Built extension archive not found in $OutDir"
        }
        $ZipPath = $LatestZip.FullName

        $VerifyScriptPath = Join-Path $env:TEMP ("poly_gone_verify_" + [guid]::NewGuid().ToString("N") + ".py")
        $VerifyScript = @'
import importlib.util, pathlib, subprocess, sys
import bpy, manifold3d, fast_simplification
import bl_ext.user_default.poly_gone as pg

assert bpy.context.active_object is not None and bpy.context.active_object.type == 'MESH'
res = bpy.ops.poly_gone.optimize_budget()
assert res == {'FINISHED'}, res
assert bpy.context.scene.poly_gone_opt.has_result

# Verify quadloom_native ONLY inside an isolated subprocess (never imported in parent Blender process!)
assert 'quadloom_native' not in sys.modules, 'quadloom_native must not be imported in parent Blender process'
spec = importlib.util.find_spec('quadloom_native')
assert spec is not None and spec.origin, 'quadloom_native spec not found in installed extension environment'
pkg_root = str(pathlib.Path(spec.origin).resolve().parents[1])
py_exe = pathlib.Path(sys.prefix) / 'bin' / 'python.exe'
if not py_exe.is_file():
    py_exe = pathlib.Path(sys.prefix) / 'bin' / 'python3'
assert py_exe.is_file(), f'Bundled standalone python not found under {sys.prefix}'

probe = (
    f"import sys; sys.path.insert(0, {pkg_root!r}); "
    "import quadloom_native as qn; "
    "info = qn.build_info(); "
    "assert info['api'] == 13, info; "
    "assert info['version'] == '0.5.0', info; "
    "print('Subprocess quadloom_native OK:', info)"
)
proc = subprocess.run([str(py_exe), '-I', '-c', probe], capture_output=True, text=True, check=False)
assert proc.returncode == 0, f'Subprocess quadloom_native failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}'
assert 'quadloom_native' not in sys.modules, 'quadloom_native leaked into parent sys.modules'
print('Verified:', pg.__name__, manifold3d.__file__, fast_simplification.__file__, proc.stdout.strip(), res)
'@
        Set-Content -Path $VerifyScriptPath -Value $VerifyScript -Encoding UTF8

        try {
            foreach ($exe in $ValidBlenders) {
                Write-Host "=== Verifying extension install on $exe ===" -ForegroundColor Cyan
                $ProfileDir = Join-Path $env:TEMP ("poly_gone_verify_" + [guid]::NewGuid().ToString("N"))
                New-Item -ItemType Directory -Force -Path $ProfileDir | Out-Null
                $PrevUserResources = $env:BLENDER_USER_RESOURCES
                $env:BLENDER_USER_RESOURCES = $ProfileDir
                try {
                    & $exe --factory-startup --command extension install-file -r user_default -e $ZipPath
                    if ($LASTEXITCODE -ne 0) {
                        throw "Extension install failed on $exe with exit code $LASTEXITCODE"
                    }

                    & $exe -b --python-exit-code 1 --python $VerifyScriptPath
                    if ($LASTEXITCODE -ne 0) {
                        throw "Extension verification failed on $exe with exit code $LASTEXITCODE"
                    }
                } finally {
                    if ($null -eq $PrevUserResources) {
                        Remove-Item Env:BLENDER_USER_RESOURCES -ErrorAction SilentlyContinue
                    } else {
                        $env:BLENDER_USER_RESOURCES = $PrevUserResources
                    }
                    if (Test-Path $ProfileDir) {
                        Remove-Item -Path $ProfileDir -Recurse -Force -ErrorAction SilentlyContinue
                    }
                }
            }
        } finally {
            if (Test-Path $VerifyScriptPath) {
                Remove-Item -Path $VerifyScriptPath -Force -ErrorAction SilentlyContinue
            }
        }
    }
} elseif ($VerifyInstall) {
    Write-Warning "-VerifyInstall is only run alongside -BuildExtension; skipping install verification."
}
