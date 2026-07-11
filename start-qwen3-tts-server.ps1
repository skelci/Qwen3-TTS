[CmdletBinding()]
param(
    [int]$Port = 8090
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root 'venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw "Virtual environment was not found at $python. Run the setup steps in README.md first."
}

Set-Location $root
$env:QWEN_TTS_HOST = '127.0.0.1'
$env:QWEN_TTS_PORT = $Port
$env:PYTHONUNBUFFERED = '1'
& $python (Join-Path $root 'tts_server.py')
