$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:UV_CACHE_DIR = "$PSScriptRoot\.cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$PSScriptRoot\.tools\python"
$env:UV_PYTHON_BIN_DIR = "$PSScriptRoot\.tools\bin"
$env:UV_NO_MODIFY_PATH = '1'
New-Item -ItemType Directory -Force .tools, models | Out-Null
if (!(Test-Path .tools\uv\uv.exe)) {
    Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile .tools\uv.zip
    Expand-Archive .tools\uv.zip .tools\uv -Force
}
& .tools\uv\uv.exe venv --python 3.11 .venv
if ($LASTEXITCODE -ne 0) { throw 'Failed to create Python 3.11 environment' }
& .tools\uv\uv.exe pip install --python .venv\Scripts\python.exe -r requirements.txt imageio-ffmpeg==0.6.0
if ($LASTEXITCODE -ne 0) { throw 'Failed to install dependencies' }
if (!(Test-Path models\vosk-model-small-ru-0.22\am)) {
    Invoke-WebRequest 'https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip' -OutFile models\vosk-model-small-ru-0.22.zip
    Expand-Archive models\vosk-model-small-ru-0.22.zip models -Force
}
& .venv\Scripts\python.exe -c "import sys, vosk, sklearn; print(sys.version); print('OK')"
