# One-shot launcher for RegWatch on Windows.
#   powershell -ExecutionPolicy Bypass -File .\start.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# 1. Docker engine
Step "Checking Docker engine"
docker info --format "{{.ServerVersion}}" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Engine not running - starting Docker Desktop..."
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    $deadline = (Get-Date).AddMinutes(3)
    do {
        Start-Sleep 5
        docker info --format "{{.ServerVersion}}" 2>$null | Out-Null
    } until ($LASTEXITCODE -eq 0 -or (Get-Date) -gt $deadline)
    if ($LASTEXITCODE -ne 0) { throw "Docker engine did not start within 3 minutes. Open Docker Desktop and check its status." }
}
Write-Host "Docker engine is running."

# 2. LLM key present?
Step "Checking .env"
if (-not (Test-Path .env)) {
    # Create .env locally with a random DB password and API key (generated on this machine).
    function New-Secret([int]$n) { -join ((48..57) + (65..90) + (97..122) | Get-Random -Count $n | ForEach-Object { [char]$_ }) }
    $pw = New-Secret 32
    $apiKey = New-Secret 40
    (Get-Content .env.example -Raw) `
        -replace "(?m)^POSTGRES_PASSWORD=.*", "POSTGRES_PASSWORD=$pw" `
        -replace "change-me-to-a-long-random-string@", "$pw@" `
        -replace "(?m)^REGWATCH_API_KEYS=.*", "REGWATCH_API_KEYS=$apiKey" |
        Set-Content .env -NoNewline
    Write-Host "Created .env with a generated database password and API key."
}
$envText = Get-Content .env -Raw
if ($envText -notmatch "(?m)^REGWATCH_GEMINI_API_KEY=\S+" -and $envText -notmatch "(?m)^REGWATCH_GROQ_API_KEY=\S+") {
    Write-Host "No Gemini or Groq key in .env. Opening it - paste your key after REGWATCH_GEMINI_API_KEY=, save, and run this script again." -ForegroundColor Yellow
    notepad .env
    exit 1
}
Write-Host ".env looks good."

# 3. Build and start
Step "Building and starting containers (first run: ~10-15 min)"
docker compose up --build -d
if ($LASTEXITCODE -ne 0) { throw "docker compose up failed - see the output above." }

# 4. Ingestion (the log follow ends when the one-shot ingest container exits)
Step "Ingesting policies and bulletins"
docker compose logs -f ingest

# 5. Readiness
Step "Waiting for the API to become ready"
$deadline = (Get-Date).AddMinutes(3)
$ready = $null
do {
    Start-Sleep 5
    try { $ready = Invoke-RestMethod http://localhost:8000/ready -TimeoutSec 5 } catch { $ready = $null }
} until (($ready -and $ready.models -ne "loading") -or (Get-Date) -gt $deadline)

if (-not $ready) { throw "API not reachable on http://localhost:8000 - run: docker compose logs api" }
Write-Host ("status: {0} | models: {1} | llm: {2}" -f $ready.status, $ready.models, ($ready.llm_providers -join ", ")) -ForegroundColor Green
$key = ([regex]::Match($envText, "(?m)^REGWATCH_API_KEYS=([^,\r\n]+)")).Groups[1].Value
Write-Host "`nRegWatch is up."
Write-Host "  API docs : http://localhost:8000/docs"
Write-Host "  API key  : $key   (send as header X-API-Key)"
Write-Host "  Stop     : docker compose down"
