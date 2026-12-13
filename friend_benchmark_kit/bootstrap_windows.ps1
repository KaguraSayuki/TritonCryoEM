# Windows PowerShell auto-bootstrapper for TritonCryoEM Friend 1-Click Benchmark Kit
# Never modifies or pollutes global Python/Conda environments!
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$KitDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location -LiteralPath $KitDir

Write-Host "==========================================================================" -ForegroundColor Cyan
Write-Host "  TritonCryoEM v0.2.1 — 显卡跨平台科研算子一键测速包 (RTX 40/50 系 & RDNA4)" -ForegroundColor Cyan
Write-Host "==========================================================================" -ForegroundColor Cyan

if (Get-Command "nvidia-smi.exe" -ErrorAction SilentlyContinue) {
    Write-Host "[预检] 检测到 NVIDIA 显卡:" -ForegroundColor Green
    & nvidia-smi.exe --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader
}

function Test-ReadyPython([string]$PyExe) {
    if (-not $PyExe -or -not (Test-Path -LiteralPath $PyExe)) { return $false }
    # Guard against Windows Microsoft Store stub python.exe (0-byte reparse point in WindowsApps)
    if ($PyExe -match "WindowsApps\\python3?\.exe$") {
        try {
            $item = Get-Item -LiteralPath $PyExe -ErrorAction SilentlyContinue
            if ($item -and $item.Length -eq 0) { return $false }
        } catch {}
    }
    $CheckScript = Join-Path $KitDir "_triton_selfcheck.py"
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $PyExe $CheckScript 2>&1
        return (($LASTEXITCODE -eq 0) -and (($out -join "`n") -match "READY_OK"))
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

$SelectedPy = $null

# 1. Check local isolated .bench_venv first if previously created
$LocalVenvPy = Join-Path $KitDir ".bench_venv\Scripts\python.exe"
if (Test-ReadyPython $LocalVenvPy) {
    Write-Host "[环境] 复用本地独立测试环境 .bench_venv" -ForegroundColor Green
    $SelectedPy = $LocalVenvPy
}

# 2. Check friend's existing Python / Conda environments (zero download if already has CUDA torch + triton!)
if (-not $SelectedPy) {
    $Candidates = @()
    foreach ($cmdName in @("python.exe", "python3.exe")) {
        $c = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($c) { $Candidates += $c.Source }
    }
    $CommonPaths = @(
        "$env:USERPROFILE\miniconda3\python.exe",
        "$env:USERPROFILE\anaconda3\python.exe",
        "$env:USERPROFILE\miniforge3\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "C:\ProgramData\miniconda3\python.exe",
        "C:\ProgramData\anaconda3\python.exe",
        "D:\miniconda3\python.exe",
        "D:\anaconda3\python.exe"
    )
    $Candidates += $CommonPaths
    foreach ($cand in ($Candidates | Select-Object -Unique)) {
        if (Test-ReadyPython $cand) {
            Write-Host "[环境] 检测到本机现有可用 PyTorch+Triton GPU 环境: $cand (零下载直接开跑!)" -ForegroundColor Green
            $SelectedPy = $cand
            break
        }
    }
}

# 3. If no ready PyTorch+Triton GPU environment exists, automatically build an isolated .bench_venv (0 global pollution!)
if (-not $SelectedPy) {
    Write-Host "[环境] 本机尚未配置现成的 PyTorch(CUDA 12.8)+Triton 环境，正在当前文件夹内创建独立临时虚拟环境 (.bench_venv)..." -ForegroundColor Yellow
    Write-Host "       (完全隔离，绝不修改你电脑上原有的任何环境；测完可直接删掉整个文件夹)" -ForegroundColor Yellow

    $UvExe = Join-Path $KitDir ".bench_tools\uv.exe"
    if (-not (Test-Path -LiteralPath $UvExe)) {
        New-Item -ItemType Directory -Force -Path (Join-Path $KitDir ".bench_tools") | Out-Null
        Write-Host "[下载] 正在获取轻量环境管理器 uv (~18 MB，免安装 Python)..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile (Join-Path $KitDir ".bench_tools\uv.zip")
        Expand-Archive -LiteralPath (Join-Path $KitDir ".bench_tools\uv.zip") -DestinationPath (Join-Path $KitDir ".bench_tools") -Force
        $FoundUv = Get-ChildItem -Path (Join-Path $KitDir ".bench_tools") -Filter "uv.exe" -Recurse | Select-Object -First 1
        if ($FoundUv -and ($FoundUv.FullName -ne $UvExe)) {
            Copy-Item -LiteralPath $FoundUv.FullName -Destination $UvExe -Force
        }
    }

    & $UvExe venv (Join-Path $KitDir ".bench_venv") --python 3.12 --seed
    Write-Host "[安装] 正在安装支持 RTX 40/50 系 (含 Blackwell sm_120) 的 PyTorch cu128 与 triton-windows..." -ForegroundColor Cyan
    & $UvExe pip install --python $LocalVenvPy numpy "triton-windows>=3.2" -i https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://pypi.org/simple
    & $UvExe pip install --python $LocalVenvPy torch --index-url https://download.pytorch.org/whl/cu128

    if (-not (Test-ReadyPython $LocalVenvPy)) {
        throw "自动配置的 .bench_venv 未能通过 GPU Triton 自检，请确认 NVIDIA 显卡驱动已更新至支持 CUDA 12.8+ (570+ 驱动适用于 RTX 50 系)！"
    }
    $SelectedPy = $LocalVenvPy
}

Write-Host "[启动] 开始执行五档盒尺寸基准评测..." -ForegroundColor Cyan
& $SelectedPy (Join-Path $KitDir "run_friend_benchmark.py") @args
