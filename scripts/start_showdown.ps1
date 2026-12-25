param(
    [int]$Port = 8000
)

$RootDir = Split-Path -Parent $PSScriptRoot
$ShowdownDir = Join-Path $RootDir "external\pokemon-showdown"

if (-not (Test-Path (Join-Path $ShowdownDir "pokemon-showdown"))) {
    Write-Error "Pokemon Showdown not found at $ShowdownDir"
    exit 1
}

$ConfigPath = Join-Path $ShowdownDir "config\config.js"
$ExamplePath = Join-Path $ShowdownDir "config\config-example.js"
if (-not (Test-Path $ConfigPath)) {
    Copy-Item $ExamplePath $ConfigPath -Force
}

Write-Host "Starting local Pokemon Showdown server on ws://127.0.0.1:$Port/showdown/websocket (--no-security)..."
Push-Location $ShowdownDir
try {
    node pokemon-showdown start $Port --no-security
} finally {
    Pop-Location
}
