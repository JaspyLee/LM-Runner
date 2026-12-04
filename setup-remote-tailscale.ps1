<#
.SYNOPSIS
  Configure private HTTPS access to LM Chat over Tailscale for MacBook, iPad, and iPhone.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File D:\LocalAI\setup-remote-tailscale.ps1
  powershell -ExecutionPolicy Bypass -File D:\LocalAI\setup-remote-tailscale.ps1 -NewPasscode "My-Strong-Passcode"
#>
param(
    [string]$NewPasscode = "",
    [switch]$Disable
)

$ErrorActionPreference = "Stop"
$Root = "D:\LocalAI"
$Py = Join-Path $Root "mcp-venv\Scripts\python.exe"
$PassFile = Join-Path $Root "remote-passcode.txt"

function Find-Tailscale {
    $cmd = Get-Command tailscale -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in @(
        "$env:ProgramFiles\Tailscale\tailscale.exe",
        "${env:ProgramFiles(x86)}\Tailscale\tailscale.exe",
        "$env:LOCALAPPDATA\Programs\Tailscale\tailscale.exe"
    )) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

if ($NewPasscode) {
    & $Py -c "import sys; sys.path.insert(0, r'D:\LocalAI'); import remote_web; remote_web.set_passcode(sys.argv[1]); print('Passcode updated (all existing remote sessions invalidated).')" $NewPasscode
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    & $Py -c "import sys; sys.path.insert(0, r'D:\LocalAI'); import remote_web; remote_web.ensure_auth()"
}

$ts = Find-Tailscale
if (-not $ts) {
    Write-Host ""
    Write-Host "Tailscale is not installed yet." -ForegroundColor Yellow
    Write-Host "Install it with:"
    Write-Host "  winget install --id Tailscale.Tailscale -e" -ForegroundColor Cyan
    Write-Host "or download from https://tailscale.com/download/windows"
    Write-Host "Then sign in via the Tailscale tray icon and re-run this script."
    exit 1
}

if ($Disable) {
    & $ts serve reset
    Write-Host "Tailscale Serve disabled. LM Chat is now local-only." -ForegroundColor Green
    exit 0
}

$statusRaw = & $ts status --json 2>$null
if (-not $statusRaw) {
    Write-Host "Tailscale is installed, but not running or not signed in yet." -ForegroundColor Yellow
    Write-Host "Open Tailscale from the Start menu / system tray, sign in, then re-run this script."
    exit 1
}

$status = $statusRaw | ConvertFrom-Json
if ($status.BackendState -ne "Running") {
    Write-Host "Tailscale state is '$($status.BackendState)'. Please sign in via the Tailscale tray icon first, then re-run this script." -ForegroundColor Yellow
    exit 1
}

$dns = ($status.Self.DNSName).TrimEnd('.')
if (-not $dns) {
    Write-Host "MagicDNS is not enabled on your tailnet yet." -ForegroundColor Yellow
    Write-Host "Enable MagicDNS + HTTPS Certificates in https://login.tailscale.com/admin/dns, then re-run this script."
    exit 1
}

Write-Host "Configuring private HTTPS reverse proxy (tailscale serve --bg 8089)..." -ForegroundColor Cyan
& $ts serve --bg 8089
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "If Tailscale prompted to enable HTTPS/Serve on your tailnet, click the link above once, then re-run this script." -ForegroundColor Yellow
    exit $LASTEXITCODE
}

$passcode = if (Test-Path $PassFile) { (Get-Content $PassFile -Raw).Trim() } else { "(check $PassFile)" }

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  LM Chat Private HTTPS Ready!" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  URL:       https://$dns" -ForegroundColor Cyan
Write-Host "  Passcode:  $passcode" -ForegroundColor Yellow
Write-Host "  Saved at:  $PassFile"
Write-Host ""
Write-Host "Apple device setup (MacBook, iPad, iPhone):"
Write-Host "  1. Install Tailscale on each device and sign in to the same account."
Write-Host "  2. Open https://$dns in Safari and enter the passcode (save in iCloud Keychain / Face ID)."
Write-Host "  3. On iPhone & iPad: tap Share -> 'Add to Home Screen' for a full-screen LM Chat app."
Write-Host ""
Write-Host "Useful commands:"
Write-Host "  Rotate passcode:  powershell -ExecutionPolicy Bypass -File D:\LocalAI\setup-remote-tailscale.ps1 -NewPasscode `"YOUR-NEW-CODE`""
Write-Host "  Turn off remote:  powershell -ExecutionPolicy Bypass -File D:\LocalAI\setup-remote-tailscale.ps1 -Disable"
Write-Host ""
