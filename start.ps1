param([int]$Port = 8503)
$ErrorActionPreference = 'Stop'
$previewPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $previewPython)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        & uv venv --python 3.12 (Join-Path $PSScriptRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Khong tao duoc moi truong Python.' }
        & uv pip install --python $previewPython -r (Join-Path $PSScriptRoot 'requirements.txt')
    } else {
        $demoPythonReady = $false
        if (Get-Command py -ErrorAction SilentlyContinue) {
            & py -3.12 -m venv (Join-Path $PSScriptRoot '.venv')
            $demoPythonReady = $LASTEXITCODE -eq 0
        }
        if (-not $demoPythonReady -and (Get-Command python -ErrorAction SilentlyContinue)) {
            & python -m venv (Join-Path $PSScriptRoot '.venv')
            $demoPythonReady = $LASTEXITCODE -eq 0
        }
        if (-not $demoPythonReady) { throw 'Khong tao duoc moi truong Python. Xem README.md.' }
        & $previewPython -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
    }
    if ($LASTEXITCODE -ne 0) { throw 'Khong cai duoc thu vien.' }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $previewPython -m streamlit run (Join-Path $PSScriptRoot 'app.py') --global.developmentMode false --server.port $Port --server.address 127.0.0.1
} finally {
    Pop-Location
}
