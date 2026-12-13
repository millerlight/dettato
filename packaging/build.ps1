# Build the dettato app for Windows (one-dir bundle: packaging\dist\dettato\).
#
#   .\packaging\build.ps1              the weights download themselves on first start
#   .\packaging\build.ps1 -Offline     the ~110 MB of weights ride inside the bundle (no network on the target)
#   .\packaging\build.ps1 -Gpu         NVIDIA variant: CUDA torch inside, default output packaging\dist-gpu
#
# Run it in PowerShell on a Windows machine - PyInstaller cannot cross-build.
param(
    [switch]$Offline,
    [switch]$Gpu,
    [string]$DistPath = "packaging\dist",
    [string]$BuildPath = "packaging\build"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSCommandPath); Set-Location ..

if ($Gpu) {
    $venv = ".venv-pack-gpu"                            # CUDA wheels must not evict the CPU torch from .venv-pack
    $torchIndex = "https://download.pytorch.org/whl/cu130"
    $env:DETTATO_GPU = "cuda"                           # the spec keeps torch_cuda/cudnn only under this flag
    if (-not $PSBoundParameters.ContainsKey('DistPath')) { $DistPath = "packaging\dist-gpu" }
} else {
    $venv = ".venv-pack"                                # a build environment of its own, nothing global touched
    $torchIndex = "https://download.pytorch.org/whl/cpu"
}
$py = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    py -3 -m venv $venv
    & $py -m pip install --upgrade pip
}

# CPU-only torch by default; -Gpu ships CUDA. A ROCm/foreign CUDA install never reaches the distributed file.
& $py -m pip install --index-url $torchIndex torch
& $py -m pip install -e ".[gui]" pyinstaller

& $py packaging\make_icons.py
if ($Offline) { & $py packaging\fetch_weights.py }

$twin = "$DistPath-twin"
if (Test-Path $DistPath) { Remove-Item -Recurse -Force $DistPath }
if (Test-Path $BuildPath) { Remove-Item -Recurse -Force $BuildPath }
if (Test-Path $twin) { Remove-Item -Recurse -Force $twin }
if (Test-Path "$BuildPath-twin") { Remove-Item -Recurse -Force "$BuildPath-twin" }
& $py -m PyInstaller --noconfirm --distpath $DistPath --workpath $BuildPath packaging\dettato.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller console build failed" }

# The console exe needs a sibling with no console window, or double-clicking opens a black terminal.
# Same spec, same content: only the .exe differs, so it can live inside the first bundle and share its _internal.
$env:DETTATO_NAME = "dettato-gui"; $env:DETTATO_CONSOLE = "0"
& $py -m PyInstaller --noconfirm --distpath $twin --workpath "$BuildPath-twin" packaging\dettato.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller windowed build failed" }
Remove-Item Env:DETTATO_NAME, Env:DETTATO_CONSOLE
Copy-Item "$twin\dettato-gui\dettato-gui.exe" "$DistPath\dettato\"
Remove-Item -Recurse -Force $twin

# Keep the complete Microsoft runtime beside torch, including VCRUNTIME140_THREADS.dll used by current torch wheels.
$system32 = Join-Path $env:SystemRoot "System32"
$runtime = Get-ChildItem $system32 -File | Where-Object {
    $_.Name -match '^(vcruntime140.*|msvcp140.*|concrt140)\.dll$'
}
Copy-Item $runtime.FullName "$DistPath\dettato\_internal\"
if (-not (Test-Path "$DistPath\dettato\_internal\vcruntime140_threads.dll")) {
    throw "Install the current Microsoft VC++ 2015-2022 x64 Redistributable (https://aka.ms/vs/17/release/vc_redist.x64.exe)"
}

$exe = "$DistPath\dettato\dettato.exe"
if ($Gpu) {
    # GPU build proof: without these DLLs the target could never reach the NVIDIA GPU.
    foreach ($needle in "torch_cuda*.dll", "cudnn*.dll") {
        if (-not (Get-ChildItem "$DistPath\dettato\_internal" -Recurse -Filter $needle | Select-Object -First 1)) {
            throw "GPU bundle is missing $needle"
        }
    }
    Remove-Item Env:DETTATO_GPU -ErrorAction SilentlyContinue
}
if ($Offline) { $env:HF_HUB_OFFLINE = "1" }
& $py packaging\smoke.py $exe
if ($LASTEXITCODE -ne 0) { throw "Windows smoke test failed" }
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
$zip = "$DistPath\dettato-windows.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path "$DistPath\dettato" -DestinationPath $zip -CompressionLevel Optimal
"done: $exe (command line), dettato-gui.exe (window), $zip"
