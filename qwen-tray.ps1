# "LM-Runner": runs the Gufo server with Flash-Next (start-qwen.ps1) hidden, with a live activity
# icon in the notification area next to the clock.
#   Icon:    amber G = loading, green G = ready/idle, blue number = tokens per second right now,
#            red G = stopped.
#   Hover:   current speed, busy slots, tokens generated this session.
#   Double-click: open the agent (opencode) in a folder you pick.  Right-click: menu.
# Gufo has an API only (no chat page, no ticker page), so the menu opens the opencode agent instead.
param(
    [int]$Port = 8080,
    [string]$StateFile = ''     # optional: write the current tooltip text here on every change (for testing)
)

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Web.Extensions

# Only one tray instance at a time.
$createdNew = $false
$mutex = $null
for ($attempt = 0; $attempt -lt 15; $attempt++) {
    $mutex = New-Object System.Threading.Mutex($true, 'Local\GufoTrayIcon', [ref]$createdNew)
    if ($createdNew) { break }
    try { $mutex.Dispose() } catch { }
    $mutex = $null
    Start-Sleep -Milliseconds 150
}
if (-not $createdNew) {
    [System.Windows.Forms.MessageBox]::Show('LM-Runner is already running - look for the G icon near the clock.', 'LM-Runner') | Out-Null
    exit
}

$root   = 'D:\LocalAI'
$docsRoot = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'LM-Runner'
$logsDir  = Join-Path $docsRoot 'Logs'
$null = New-Item -ItemType Directory -Force -Path $logsDir, (Join-Path $docsRoot 'JSON'), (Join-Path $docsRoot 'Images')
$url    = "http://127.0.0.1:$Port"
$json   = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$json.MaxJsonLength = 16MB

$models    = [ordered]@{}
$gufoEstGb = @{ qwen36heretic = 30.0; qwen4 = 44.0; qwen4heretic = 44.0; qwen4q6 = 44.0; nemochonk = 64.0; flashnext = 92.0; orca = 92.0 }
if (Test-Path "$root\gufo-models\qwen36-35b-heretic\Qwen3.6-35B-A3B-heretic.Q4_K_XL.gguf") { $models['qwen36heretic'] = 'Qwen3.6-35B-A3B Heretic Q4_K_XL (+ NPU + DFlash2/MTP)' }
if (Test-Path "$root\gufo-models\qwen4-35b\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf") { $models['qwen4'] = 'Unsloth Qwen4-35B-A3B UD-Q4_K_XL (+ Vision + MTP)' }
if (Test-Path "$root\gufo-models\qwen4-35b-heretic\UD-Q4_K_XL\Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf") { $models['qwen4heretic'] = 'Qwen4-35B-A3B Heretic UD-Q4_K_XL (+ Vision + MTP)' }
if (Test-Path "$root\gufo-models\qwen4-35b-q6\unsloth\UD-Q6_K_XL\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf") { $models['qwen4q6'] = 'Qwen4-35B-A3B Uncensored UD-Q6_K_XL (+ Vision + DFlash2)' }
if (Test-Path "$root\gufo-models\nemochonk-95b-heretic\UD-Q4_K_XL\NemoChonk-Nano-95B-A7B-Heretic-Uncensored-UD-Q4_K_XL-00001-of-00002.gguf") { $models['nemochonk'] = 'NemoChonk 95B Heretic UD-Q4_K_XL (+ Vision + MTP)' }
$models['flashnext'] = 'Unsloth Qwen3.8-Flash-Next UD-Q4_K_XL'
# The uncensored build (NeosQ's Unsloth-style repack of OrcaRouter's abliteration) appears once it is downloaded.
# Tested 2026-11-21: loads in 23 s, same speed as the official model, image input works.
# (OrcaRouter's own Q4_K_S files did not load in Gufo 0.35.0: its Flash-Next loader accepts expert weights only as
# Q4_K/Q5_K/Q6_K/Q5_1/Q8_0, other weights only as Q8_0/BF16/F16/F32 and the n-gram table only as IQ4_NL/Q8_0/BF16.)
if (Test-Path "$root\gufo-models\flash-next-uncensored-ud\Qwen3.8-Flash-Next-Uncensored-UD-Q4_K_XL-00003-of-00003.gguf") { $models['orca'] = 'NeosQ Qwen3.8-Flash-Next-Uncensored UD-Q4_K_XL (+ NPU + DFlash2)' }
function Get-GufoEstGb([string]$key) { if ($key -and $gufoEstGb.ContainsKey($key)) { return [double]$gufoEstGb[$key] } else { return 92.0 } }
# Opens an agent (opencode, coding-pair opencode, or Claude Code) on a folder the user picks.
function Open-Agent([bool]$web, [bool]$claude = $false, [bool]$pair = $false) {
    if ($script:state -ne 'ready' -and $script:state -ne 'busy') {
        $tray.ShowBalloonTip(4000, 'LM-Runner', 'The model is not ready yet. Try again when the icon is green.', 'Info'); return
    }
    $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
    $dlg.Description = 'Folder for the agent to work in'
    if ($script:agentDir -and (Test-Path $script:agentDir)) { $dlg.SelectedPath = $script:agentDir }
    if ($dlg.ShowDialog() -ne 'OK') { return }
    $script:agentDir = $dlg.SelectedPath
    $cmdArgs = if ($pair) { '/k "D:\LocalAI\pair-agent.cmd"' } elseif ($claude) { '/k "D:\LocalAI\claude-qwen.cmd"' } elseif ($web) { '/k "D:\LocalAI\agent.cmd" web' } else { '/k "D:\LocalAI\agent.cmd"' }
    Start-Process "$env:SystemRoot\System32\cmd.exe" -ArgumentList $cmdArgs -WorkingDirectory $script:agentDir
}
$script:agentDir = ''
$modelFile = "$root\model.txt"      # remembers the model picked in the tray menu
$vramFile  = "$root\vram-mode.txt"  # dynamic VRAM allocation: 96 (AI) or 64 (gaming), shared with LM Chat
$script:model = 'flashnext'
function Get-DetectedVramGb {
    try {
        $best = [int64]0
        Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -Name 'HardwareInformation.qwMemorySize' -ErrorAction SilentlyContinue | ForEach-Object {
            $val = $_.'HardwareInformation.qwMemorySize'
            if ($val -is [byte[]] -and $val.Length -ge 8) { $val = [BitConverter]::ToInt64($val, 0) }
            if ($val -is [int64] -or $val -is [int32] -or $val -is [uint64]) { if ([int64]$val -gt $best) { $best = [int64]$val } }
        }
        if ($best -gt 0) { return [int][math]::Round($best / 1GB) }
    } catch { }
    return $null
}
function Get-VramMode {
    if (Test-Path $vramFile) {
        $v = ("" + (Get-Content $vramFile -TotalCount 1 -ErrorAction SilentlyContinue)).Trim()
        if ($v -eq '64') { return 64 }
        if ($v -eq '96') { return 96 }
    }
    $det = Get-DetectedVramGb
    if ($null -ne $det -and $det -le 72) { return 64 }
    return 96
}
function Set-VramMode([int]$gb) {
    $gb = if ($gb -eq 64) { 64 } else { 96 }
    $script:vramGb = $gb
    try { Set-Content $vramFile "$gb" -Encoding ascii } catch { }
}
function Test-FitsVram([double]$estGb) {
    if ($script:vramGb -ge 96) { return $true }
    return ($estGb -le 60.0)   # 64 GB VGM allocation leaves ~60 GB usable VRAM after desktop/compositor
}
$script:vramGb = Get-VramMode
# Which runner holds the GPU (runner.txt: runner|lemonade model|backend), restored at start-up.
$script:runner = 'gufo'; $script:lmModel = ''; $script:lmBackend = 'vulkan'; $script:hbModel = ''; $script:hbMode = 'mtp'; $script:hbProc = $null
if (Test-Path "$root\runner.txt") { $rp = ("" + (Get-Content "$root\runner.txt" -TotalCount 1)).Trim().Split('|'); if ($rp[0] -in 'gufo', 'lemonade', 'halobox', 'pair') { $script:runner = $rp[0] }; if ($rp.Count -gt 3) { $script:hbModel = $rp[3] }; if ($rp.Count -gt 4 -and $rp[4] -in 'mtp', 'dflash', 'dflash2', 'ngram', 'plain') { $script:hbMode = $rp[4] }; if ($rp.Count -gt 1) { $script:lmModel = $rp[1] }; if ($rp.Count -gt 2 -and $rp[2] -in 'vulkan', 'rocm') { $script:lmBackend = $rp[2] } }
if (Test-Path $modelFile) {
    $saved = (Get-Content $modelFile -TotalCount 1).Trim()
    if ($models.Contains($saved)) { $script:model = $saved }
}

$script:proc      = $null
$script:state     = ''        # loading | ready | busy | stopped
$script:prev      = @{}       # slot id -> @{ task; decoded; time }
$script:total     = 0         # tokens generated since the tray started
$script:finished  = 0         # requests finished since the tray started
$script:iconCache = @{}

function New-TrayIcon([string]$text, [System.Drawing.Color]$color) {
    $key = "$text|$($color.ToArgb())"
    if ($script:iconCache.ContainsKey($key)) { return $script:iconCache[$key] }
    $bmp = New-Object System.Drawing.Bitmap 32, 32
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = 'AntiAlias'
    $g.TextRenderingHint = 'AntiAliasGridFit'
    $g.Clear([System.Drawing.Color]::Transparent)
    $brush = New-Object System.Drawing.SolidBrush $color
    $g.FillEllipse($brush, 0, 0, 31, 31)
    $size = if ($text.Length -ge 3) { 13 } elseif ($text.Length -eq 2) { 17 } else { 19 }
    $font = New-Object System.Drawing.Font 'Segoe UI', $size, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
    $fmt = New-Object System.Drawing.StringFormat
    $fmt.Alignment = 'Center'; $fmt.LineAlignment = 'Center'
    $g.DrawString($text, $font, [System.Drawing.Brushes]::White, (New-Object System.Drawing.RectangleF 0, 0, 32, 31), $fmt)
    $g.Dispose(); $brush.Dispose(); $font.Dispose()
    $icon = [System.Drawing.Icon]::FromHandle($bmp.GetHicon())
    $script:iconCache[$key] = $icon     # cached, so each distinct icon is only ever created once
    $icon
}
$amber = [System.Drawing.Color]::FromArgb(200, 140, 0)
$green = [System.Drawing.Color]::FromArgb(30, 150, 70)
$blue  = [System.Drawing.Color]::FromArgb(35, 110, 200)
$red   = [System.Drawing.Color]::FromArgb(170, 50, 50)

# Large context: 409600 tokens with YaRN instead of 131072, for very long documents. Slower to fill and
# leaves about 7 GB less memory free, so it is off unless picked in the menu (remembered in context-mode.txt).
$largeFile = "$root\context-mode.txt"
$script:large = (Test-Path $largeFile) -and (("" + (Get-Content $largeFile -TotalCount 1)).Trim() -eq 'large')

function Start-Server {
    $script:prev = @{}
    $srvArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$root\start-qwen.ps1`"", '-Port', $Port, '-Model', $script:model)
    if ($script:large) { $srvArgs += '-Large' }
    $script:proc = Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
        -ArgumentList $srvArgs `
        -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$logsDir\server.out.log" -RedirectStandardError "$logsDir\server.err.log"
}

function Stop-Server {
    $stoppedAny = $false
    if ($script:proc -and -not $script:proc.HasExited) {
        # /T also ends gufo.exe, which is a child of the hidden PowerShell.
        & "$env:SystemRoot\System32\taskkill.exe" /PID $script:proc.Id /T /F | Out-Null
        $stoppedAny = $true
    }
    # Also stop any orphaned start-qwen.ps1 / gufo.exe (e.g. adopted after a tray restart).
    try {
        Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
            $_.ProcessId -ne $PID -and (
                $_.Name -eq 'gufo.exe' -or
                ($_.Name -match 'powershell' -and $_.CommandLine -match 'start-qwen\.ps1')
            )
        } | ForEach-Object {
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
            $stoppedAny = $true
        }
    } catch { }
    if ($stoppedAny) {
        # Tell start-qwen.ps1 when (and which model) stopped, so the next start waits for the GPU to
        # release it (150 s after Flash-Next). running-model.txt is written by the start
        # script, because $script:model may already be the newly picked model here.
        try {
            $was = if (Test-Path "$root\running-model.txt") { ("" + (Get-Content "$root\running-model.txt" -TotalCount 1)).Trim() } else { $script:model }
            Set-Content "$root\last-stop.txt" "$((Get-Date).ToString('o'))|$was" -Encoding ascii
        } catch { }
    }
    $script:proc = $null
}

# Returns the server's slot list, or $null if it is not answering yet.
function Get-Slots {
    try {
        $req = [System.Net.WebRequest]::Create("$url/slots")
        $req.Timeout = 700
        $resp = $req.GetResponse()
        $reader = New-Object System.IO.StreamReader $resp.GetResponseStream()
        $text = $reader.ReadToEnd()
        $reader.Close(); $resp.Close()
        , $json.DeserializeObject($text)
    } catch { $null }
}

# Keep-awake: while a model is loading or generating, ask Windows to keep the system and screen on,
# so the PC does not drop into Modern Standby (which starts when the screen times out and throttles
# the GPU work). When the server is idle or stopped the request is released and the normal screen /
# sleep timeouts apply again. This is the same per-app request a video player makes; it changes no
# Windows settings and ends by itself when the tray exits.
Add-Type -Namespace GufoTray -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$script:awake = $false
$script:keepAwakeEnabled = $true
$awakeAcFile = "$root\keep-awake-ac.txt"
$script:keepAwakeOnAc = -not ((Test-Path $awakeAcFile) -and (("" + (Get-Content $awakeAcFile -TotalCount 1 -ErrorAction SilentlyContinue)).Trim() -eq 'off'))
function Test-OnAcPower {
    try { return ([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq [System.Windows.Forms.PowerLineStatus]::Online) } catch { return $false }
}
function Set-Awake([bool]$on) {
    $want = ($script:keepAwakeEnabled -and $on) -or ($script:keepAwakeOnAc -and ($script:state -ne 'stopped') -and (Test-OnAcPower))
    if ($want -eq $script:awake) { return }
    # 0x80000000 = ES_CONTINUOUS, 0x1 = ES_SYSTEM_REQUIRED, 0x2 = ES_DISPLAY_REQUIRED
    $flags = if ($want) { [uint32]2147483651 } else { [uint32]2147483648 }
    $script:awakeResult = [GufoTray.Power]::SetThreadExecutionState($flags)   # 0 = the call failed
    # Wake-up. Measured 2026-11-16 with gpt-oss:
    #  - When the screen times out, Windows enters Modern Standby (even with sleep set to Never). Programs
    #    keep running but at under half speed: 45 -> 20 tok/s (Qwen 25 -> 8).
    #  - Holding the display on (above) does not leave standby by itself: still 20 tok/s.
    #  - A zero-distance mouse movement counts as user input: standby ends at once, back to 45 tok/s.
    # BUT waking while the GPU is starting work is dangerous: at 15:40 that day a request sent in the
    # same second as the wake crashed the server ("ROCm error: unspecified launch failure") and left
    # the GPU refusing every load until the driver was reset. So the tray does NOT wake the PC when
    # work starts; a request that arrives in standby runs at the slower standby speed instead.
    # (Turning the screen off by command or power button is different again: everything freezes
    #  until the PC is woken by hand.)
    $script:awake = $want
}

function Set-Tray([string]$state, [System.Drawing.Icon]$icon, [string]$tip, [string]$status) {
    $script:state = $state
    Set-Awake ($state -eq 'loading' -or $state -eq 'busy')
    $tray.Icon = $icon
    if ($tip.Length -gt 63) { $tip = $tip.Substring(0, 63) }   # Windows limit for tray tooltips
    $tray.Text = $tip
    $miStatus.Text = $status
    if ($StateFile) { Add-Content -Path $StateFile -Value ("{0:HH:mm:ss} [{1}] awake={4} (api={5}) {2} || {3}" -f (Get-Date), $state, $tip, $status, $script:awake, $script:awakeResult) }
}

$tray = New-Object System.Windows.Forms.NotifyIcon
$tray.Icon = New-TrayIcon 'G' $amber
$tray.Text = 'LM-Runner: loading...'
$tray.Visible = $true

# Right-click menu, grouped: open things / model / tools / exit.
$menu = New-Object System.Windows.Forms.ContextMenuStrip
$miStatus  = $menu.Items.Add('Loading...')
$miStatus.Enabled = $false
[void]$menu.Items.Add('-')
$miChat    = $menu.Items.Add('Open chat')
$miChat.Font = New-Object System.Drawing.Font($miChat.Font, [System.Drawing.FontStyle]::Bold)   # also the double-click action
$miChat.add_Click({ Start-Process "$root\lm-chat.html" })      # a local page that talks to $url/v1 (and to Lemonade)
$miAgents  = New-Object System.Windows.Forms.ToolStripMenuItem 'Open an agent'
[void]$menu.Items.Add($miAgents)
$miAgent   = $miAgents.DropDownItems.Add('opencode in a folder...')
$miWeb     = $miAgents.DropDownItems.Add('opencode in the browser...')
$miPairAg  = $miAgents.DropDownItems.Add('opencode (coding pair) in a folder...')
$miPairAg.add_Click({ Open-Agent $false $false $true })
$miClaude  = $miAgents.DropDownItems.Add('Claude Code in a folder...')
$miClaude.add_Click({ Open-Agent $false $true })      # claude-qwen.cmd: Claude Code pointed at this server
[void]$menu.Items.Add('-')
# Runner and Model menus. The Runner menu picks the engine that holds the GPU (only one big model fits):
#   Gufo     - Flash-Next (start-qwen.ps1), the models in $models
#   Lemonade - llama.cpp models (LFM2.5, Ornith, Inkling ...), listed live from Lemonade's API
#   halo-box - halo-box's Strix Halo llama.cpp (start-halobox.ps1, port 8083): ROCmFP4 "Chadrock" GGUFs in halobox\models
# The Model menu is rebuilt each time it opens, from whichever runner is selected. LM Chat's engine switch
# and these menus share state through runner.txt and gufo-control.txt, so either can be used.
$miRunner = New-Object System.Windows.Forms.ToolStripMenuItem 'Runner'
[void]$menu.Items.Add($miRunner)
$miRunGufo = New-Object System.Windows.Forms.ToolStripMenuItem 'Gufo  (Flash-Next models)'
$miRunLem  = New-Object System.Windows.Forms.ToolStripMenuItem 'Lemonade  (llama.cpp: LFM2.5, Ornith, Inkling ...)'
$miRunHb   = New-Object System.Windows.Forms.ToolStripMenuItem 'halo-box  (Strix Halo llama.cpp: Chadrock ...)'
# Coding pair: two halo-box servers at once (about 55 GB together). Qwen3-Coder ("hands", port 8083, n-gram) writes
# and edits code; Chadrock ("brain", port 8084, MTP, 256k) plans and debugs. opencode-pair.json routes to them.
$miRunPair = New-Object System.Windows.Forms.ToolStripMenuItem 'Coding pair  (Qwen3-Coder writes, Chadrock plans and debugs)'
[void]$miRunner.DropDownItems.Add($miRunGufo); [void]$miRunner.DropDownItems.Add($miRunLem); [void]$miRunner.DropDownItems.Add($miRunHb); [void]$miRunner.DropDownItems.Add($miRunPair)
$miModel = New-Object System.Windows.Forms.ToolStripMenuItem 'Model'
[void]$menu.Items.Add($miModel)
$miModel.DropDownItems.Add('(loading list...)') | Out-Null     # a placeholder so the arrow shows; rebuilt on opening
$miVram   = New-Object System.Windows.Forms.ToolStripMenuItem 'VRAM allocation'
$miVram96 = New-Object System.Windows.Forms.ToolStripMenuItem '96 GB  (AI - all models)'
$miVram64 = New-Object System.Windows.Forms.ToolStripMenuItem '64 GB  (Gaming - greys out >64 GB models)'
[void]$miVram.DropDownItems.Add($miVram96); [void]$miVram.DropDownItems.Add($miVram64)
[void]$menu.Items.Add($miVram)
$miVram.add_DropDownOpening({
    $script:vramGb = Get-VramMode
    $miVram96.Checked = ($script:vramGb -ge 96)
    $miVram64.Checked = ($script:vramGb -eq 64)
})
$miVram96.add_Click({ Set-VramMode 96; $tray.ShowBalloonTip(3000, 'LM-Runner', 'VRAM profile set to 96 GB (all models enabled).', 'Info') })
$miVram64.add_Click({ Set-VramMode 64; $tray.ShowBalloonTip(3500, 'LM-Runner', 'VRAM profile set to 64 GB (gaming). Models needing >64 GB are now greyed out.', 'Info') })
$miLarge   = New-Object System.Windows.Forms.ToolStripMenuItem 'Large context (409k, reloads)'
$miLarge.Checked = $script:large
$miLarge.add_Click({
    $script:large = -not $script:large
    $miLarge.Checked = $script:large
    Set-Content -Path $largeFile -Value $(if ($script:large) { 'large' } else { 'normal' }) -Encoding ascii
    Stop-Server
    Set-Tray 'loading' (New-TrayIcon 'G' $amber) 'LM-Runner: loading...' 'Loading...'
    $tray.ShowBalloonTip(5000, 'LM-Runner', $(if ($script:large) { 'Reloading with a 409k context. Very long documents fit, but read slowly (about 4 minutes per 300k tokens).' } else { 'Reloading with the normal 131k context.' }), 'Info')
    Start-Server
})
$miRestart = New-Object System.Windows.Forms.ToolStripMenuItem 'Restart model'
$miLemBackend = New-Object System.Windows.Forms.ToolStripMenuItem 'Use ROCm instead of Vulkan (reloads)'
$miLemBackend.add_Click({ $script:lmBackend = $(if ($script:lmBackend -eq 'rocm') { 'vulkan' } else { 'rocm' }); Save-Runner; if ($script:lmModel) { Start-LemonadeLoad $script:lmModel } })
$hbModes = [ordered]@{ mtp = 'Mode: MTP drafting (fastest for new code)'; dflash = 'Mode: DFlash drafting (Muse Glimmer 1.5)'; ngram = 'Mode: n-gram (fastest for edits and rewrites)'; plain = 'Mode: plain (best for prose and long documents)' }

function Save-Runner { try { Set-Content "$root\runner.txt" ("{0}|{1}|{2}|{3}|{4}" -f $script:runner, $script:lmModel, $script:lmBackend, $script:hbModel, $script:hbMode) -Encoding ascii } catch { } }
function Get-LemonadeModelsInfo {
    try {
        $req = [System.Net.WebRequest]::Create('http://127.0.0.1:13305/api/v1/models'); $req.Timeout = 2500
        $rd = New-Object System.IO.StreamReader ($req.GetResponse().GetResponseStream()); $j = $json.DeserializeObject($rd.ReadToEnd()); $rd.Close()
        @($j['data'] | Where-Object { $_['downloaded'] -ne $false -and (-not $_['recipe'] -or $_['recipe'] -eq 'llamacpp') } | ForEach-Object {
            $id = [string]$_['id']
            $sz = 0.0
            if ($null -ne $_['size']) {
                try { $sz = [double]$_['size']; if ($sz -gt 1000000) { $sz = $sz / 1GB } } catch { $sz = 0.0 }
            }
            $est = if ($sz -gt 0) { $sz + [math]::Min([math]::Max(2.0, $sz * 0.25), 12.0) }
                   elseif ($id -match '(?i)flash-next') { 92.0 }
                   elseif ($id -match '(?i)\b(110|120|123|235|405)b\b') { 72.0 }
                   else { 0.0 }
            [pscustomobject]@{ id = $id; sizeGb = [math]::Round($sz, 1); estGb = [math]::Round($est, 1) }
        })
    } catch { $null }
}
function Get-LemonadeModels {
    $info = Get-LemonadeModelsInfo
    if ($null -eq $info) { return $null }
    @($info | ForEach-Object { $_.id })
}
function Get-LemonadeLoaded {
    try {
        $req = [System.Net.WebRequest]::Create('http://127.0.0.1:13305/api/v1/health'); $req.Timeout = 700
        $rd = New-Object System.IO.StreamReader ($req.GetResponse().GetResponseStream()); $j = $json.DeserializeObject($rd.ReadToEnd()); $rd.Close()
        $m = [string]$j['model_loaded']; if ($m -match '^(user|extra|builtin)\.(.+)$') { $m = $Matches[2] }; $m
    } catch { $null }
}
function Unload-Lemonade { try { $req = [System.Net.WebRequest]::Create('http://127.0.0.1:13305/api/v1/unload'); $req.Method = 'POST'; $req.Timeout = 5000; $req.ContentLength = 0; $req.GetResponse().Close() } catch { } }
# Loads a Lemonade model in a hidden helper process, so the menu stays responsive during the load.
function Start-LemonadeLoad([string]$id) {
    $script:lmModel = $id; Save-Runner
    # Load at the model's full trained context, capped safely (LFM2.5: 64k; 1M-context models like Inkling: 128k in 64 GB / 256k in 96 GB).
    $ctx = 32768; try { $mi = @((Invoke-RestMethod http://127.0.0.1:13305/api/v1/models -TimeoutSec 3).data | Where-Object { $_.id -eq $id })[0]; if ($mi.max_context_window) { $ctx = [int]$mi.max_context_window } } catch { }
    if ($id -match '(?i)LFM2') { $ctx = [math]::Min($ctx, 65536) }
    $ctxCap = if ($script:vramGb -eq 64) { 131072 } else { 262144 }
    if ($ctx -gt $ctxCap) { $ctx = $ctxCap }
    if ($id -match '(?i)inkling' -and $ctx -lt 65536) { $ctx = 131072 }
    $body = (@{ model_name = $id; llamacpp_backend = $script:lmBackend; ctx_size = $ctx } | ConvertTo-Json -Compress).Replace('"', '\"')
    $cmd = "Start-Sleep 3; try { Invoke-RestMethod http://127.0.0.1:13305/api/v1/unload -Method Post -TimeoutSec 60 | Out-Null } catch { }; Invoke-RestMethod http://127.0.0.1:13305/api/v1/load -Method Post -ContentType 'application/json' -Body '$body' -TimeoutSec 900 | Out-Null"
    Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -ArgumentList '-NoProfile', '-Command', $cmd -WindowStyle Hidden | Out-Null
    Set-Tray 'loading' (New-TrayIcon 'L' $amber) 'LM-Runner: loading...' "Loading $id on Lemonade ($($script:lmBackend))..."
}
function Get-HaloboxModels {
    @(Get-ChildItem "$root\halobox\models" -Filter *.gguf -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch '(?i)mmproj' -and $_.Name -notmatch '-0000[2-9]-of-' } |
        ForEach-Object { $_.Name })
}
function Get-HaloboxEstGb([string]$file) {
    if (-not $file) { return 0.0 }
    $dir = "$root\halobox\models"
    $path = Join-Path $dir $file
    if (-not (Test-Path $path)) { return 0.0 }
    [long]$bytes = 0
    if ($file -match '(?i)flash-next.*-00001-of-00002\.gguf$') {
        # GSQ-RCO Flash-Next shard 2 is the 26.8 GB PLE/n-gram table, kept in System RAM via --lazy-mode on.
        $bytes = (Get-Item $path -ErrorAction SilentlyContinue).Length
    } elseif ($file -match '^(.+)-\d{5}-of-\d{5}\.gguf$') {
        $prefix = $Matches[1]
        Get-ChildItem $dir -Filter "$prefix-*-of-*.gguf" -ErrorAction SilentlyContinue | ForEach-Object { $bytes += $_.Length }
    } else {
        $bytes = (Get-Item $path -ErrorAction SilentlyContinue).Length
    }
    $sizeGb = $bytes / 1GB
    $isSsm = $false
    try {
        $fs = [IO.File]::OpenRead($path); $buf = New-Object byte[] (4MB); $n = $fs.Read($buf, 0, $buf.Length); $fs.Close()
        $isSsm = ([Text.Encoding]::ASCII.GetString($buf, 0, $n)).Contains('.ssm.')
    } catch { }
    $kv = if ($file -match '(?i)flash-next') { 9.0 } elseif ($isSsm -or $file -match '(?i)qwen4') { 6.5 } else { [math]::Min([math]::Max(2.0, $sizeGb * 0.45), 12.0) + 1.5 }
    return [math]::Round($sizeGb + $kv, 1)
}
function Stop-Halobox {
    if ($script:hbProc -and -not $script:hbProc.HasExited) { & "$env:SystemRoot\System32\taskkill.exe" /PID $script:hbProc.Id /T /F | Out-Null }
    Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.ExecutablePath -like "$root\halobox\*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    if ($script:hbProc2 -and -not $script:hbProc2.HasExited) { & "$env:SystemRoot\System32\taskkill.exe" /PID $script:hbProc2.Id /T /F | Out-Null }
    $script:hbProc = $null; $script:hbProc2 = $null
}
function Get-PairModels {
    $list = Get-HaloboxModels
    @(($list | Where-Object { $_ -match '(?i)coder' } | Select-Object -First 1), ($list | Where-Object { $_ -match '(?i)chadrock' } | Select-Object -First 1))
}
function Start-Pair {
    $script:vramGb = Get-VramMode
    $hands, $brain = Get-PairModels
    if (-not $hands -or -not $brain) { $tray.ShowBalloonTip(5000, 'LM-Runner', 'The coding pair needs a Qwen3-Coder and a Chadrock model in halobox\models.', 'Warning'); return }
    $pairEst = (Get-HaloboxEstGb $hands) + (Get-HaloboxEstGb $brain)
    if (-not (Test-FitsVram $pairEst)) { $tray.ShowBalloonTip(5000, 'LM-Runner', "The coding pair needs ~$([math]::Round($pairEst)) GB VRAM and will not fit in 64 GB mode. Switch VRAM allocation to 96 GB first.", 'Warning'); return }
    $script:runner = 'pair'; Save-Runner
    if ($script:proc -and -not $script:proc.HasExited) { Stop-Server }
    Unload-Lemonade; Stop-Halobox
    $ps = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $script:hbProc = Start-Process -FilePath $ps -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$root\start-halobox.ps1`"", '-Model', "`"$hands`"", '-Mode', 'ngram', '-Port', '8083' `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logsDir\halobox.out.log" -RedirectStandardError "$logsDir\halobox.err.log"
    $script:hbProc2 = Start-Process -FilePath $ps -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$root\start-halobox.ps1`"", '-Model', "`"$brain`"", '-Mode', 'mtp', '-Port', '8084' `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logsDir\halobox-brain.out.log" -RedirectStandardError "$logsDir\halobox-brain.err.log"
    Set-Tray 'loading' (New-TrayIcon 'P' $amber) 'LM-Runner: loading...' 'Loading the coding pair on halo-box...'
}
function Get-BestHaloboxMode([string]$file) {
    $path = "$root\halobox\models\$file"
    if (-not (Test-Path $path)) { return 'mtp' }
    $hasMtp = $false
    try {
        $fs = [IO.File]::OpenRead($path); $buf = New-Object byte[] (8MB); $n = $fs.Read($buf, 0, $buf.Length); $fs.Close()
        $hasMtp = [Text.Encoding]::ASCII.GetString($buf, 0, $n).Contains('nextn_predict_layers')
    } catch { }
    if (-not $hasMtp -and $file -match '(?i)muse[-_ ]?glimmer' -and (Test-Path "$root\halobox\mtp\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")) { return 'dflash' }
    if (-not $hasMtp -and $file -match '(?i)flash-next' -and (Test-Path "$root\halobox\mtp\mtp-Qwen3.8-Flash-Next-Q4_0.gguf")) { $hasMtp = $true }
    elseif (-not $hasMtp -and $file -match '(?i)qwen4' -and (Test-Path "$root\halobox\mtp\mtp-Qwen4-35B-A3B-Q8_0.gguf")) { $hasMtp = $true }
    if ($hasMtp) { return 'mtp' } else { return 'ngram' }
}
function Start-Halobox([string]$file, [string]$mode) {
    $script:vramGb = Get-VramMode
    if (-not $file) { $file = $script:hbModel }
    if (-not $file -or -not (Test-Path "$root\halobox\models\$file")) { $file = (Get-HaloboxModels | Select-Object -First 1) }
    if (-not $file) { $tray.ShowBalloonTip(4000, 'LM-Runner', 'halo-box has no models in D:\LocalAI\halobox\models.', 'Warning'); return }
    $est = Get-HaloboxEstGb $file
    if (-not (Test-FitsVram $est)) { $tray.ShowBalloonTip(5000, 'LM-Runner', "$([IO.Path]::GetFileNameWithoutExtension($file)) needs ~$([math]::Round($est)) GB VRAM and will not fit in 64 GB mode. Switch VRAM allocation to 96 GB first.", 'Warning'); return }
    $mode = Get-BestHaloboxMode $file
    $script:runner = 'halobox'; $script:hbModel = $file; $script:hbMode = $mode; Save-Runner
    if ($script:proc -and -not $script:proc.HasExited) { Stop-Server }
    Unload-Lemonade; Stop-Halobox
    $script:hbProc = Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
        -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$root\start-halobox.ps1`"", '-Model', "`"$file`"", '-Mode', $mode `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logsDir\halobox.out.log" -RedirectStandardError "$logsDir\halobox.err.log"
    Set-Tray 'loading' (New-TrayIcon 'H' $amber) 'LM-Runner: loading...' "Loading $([IO.Path]::GetFileNameWithoutExtension($file)) on halo-box ($mode)..."
}
function Switch-Runner([string]$to, [string]$model) {
    $script:vramGb = Get-VramMode
    if ($to -eq 'halobox') { Start-Halobox $model $null; return }
    if ($to -eq 'pair') { Start-Pair; return }
    Stop-Halobox
    if ($to -eq 'lemonade') {
        $script:runner = 'lemonade'
        if ($script:proc -and -not $script:proc.HasExited) { Stop-Server }     # frees the GPU within seconds
        if (-not $model) { $model = $script:lmModel }
        if (-not $model) {
            $list = Get-LemonadeModelsInfo
            if ($list) {
                $fit = @($list | Where-Object { Test-FitsVram $_.estGb })
                if ($fit) { $model = $fit[0].id }
            }
        }
        if ($model) { Start-LemonadeLoad $model } else { Save-Runner; $tray.ShowBalloonTip(4000, 'LM-Runner', 'Lemonade has no models that fit the current VRAM allocation, or is not running.', 'Warning') }
    } else {
        $targetModel = if ($model -and $models.Contains($model)) { $model } else { $script:model }
        $needGb = Get-GufoEstGb $targetModel
        if (-not (Test-FitsVram $needGb)) {
            $fitKey = @($models.Keys | Where-Object { Test-FitsVram (Get-GufoEstGb $_) }) | Select-Object -First 1
            if (-not $model -and $fitKey) {
                $targetModel = $fitKey
            } else {
                $tray.ShowBalloonTip(5000, 'LM-Runner', "$($models[$targetModel]) needs ~$([math]::Round($needGb)) GB VRAM. Switch VRAM allocation to 96 GB first.", 'Warning')
                return
            }
        }
        $script:runner = 'gufo'; Save-Runner
        Unload-Lemonade
        if ($targetModel -ne $script:model) { $script:model = $targetModel; Set-Content -Path $modelFile -Value $script:model -Encoding ascii; Stop-Server }
        if (-not $script:proc -or $script:proc.HasExited) {
            Set-Tray 'loading' (New-TrayIcon 'G' $amber) 'LM-Runner: loading...' "Loading $($models[$script:model])..."
            Start-Server
        }
    }
}
$miRunner.add_DropDownOpening({
    $script:vramGb = Get-VramMode
    $miRunGufo.Checked = ($script:runner -eq 'gufo'); $miRunLem.Checked = ($script:runner -eq 'lemonade'); $miRunHb.Checked = ($script:runner -eq 'halobox'); $miRunPair.Checked = ($script:runner -eq 'pair')
    $gufoFits = @($models.Keys | Where-Object { Test-FitsVram (Get-GufoEstGb $_) }).Count -gt 0
    $miRunGufo.Enabled = $gufoFits
    $miRunGufo.Text = if ($gufoFits) { 'Gufo  (Qwen4 + NPU, Flash-Next)' } else { 'Gufo  (needs 96 GB VRAM)' }
    $hands, $brain = Get-PairModels
    $pairEst = if ($hands -and $brain) { (Get-HaloboxEstGb $hands) + (Get-HaloboxEstGb $brain) } else { 55.0 }
    $pairFits = Test-FitsVram $pairEst
    $miRunPair.Enabled = $pairFits
    $miRunPair.Text = if ($pairFits) { 'Coding pair  (Qwen3-Coder writes, Chadrock plans and debugs)' } else { "Coding pair  (~$([math]::Round($pairEst)) GB - needs 96 GB VRAM)" }
})
$miRunPair.add_Click({ if ($script:runner -ne 'pair') { Switch-Runner 'pair' $null } })
$miRunGufo.add_Click({ if ($script:runner -ne 'gufo') { Switch-Runner 'gufo' $null } })
$miRunLem.add_Click({ if ($script:runner -ne 'lemonade') { Switch-Runner 'lemonade' $null } })
$miRunHb.add_Click({ if ($script:runner -ne 'halobox') { Switch-Runner 'halobox' $null } })
$miModel.add_DropDownOpening({
    $script:vramGb = Get-VramMode
    $miModel.DropDownItems.Clear()
    if ($script:runner -eq 'pair') {
        $hands, $brain = Get-PairModels
        $x = $miModel.DropDownItems.Add("Writes (port 8083, n-gram): $([IO.Path]::GetFileNameWithoutExtension($hands))"); $x.Enabled = $false
        $x = $miModel.DropDownItems.Add("Plans and debugs (port 8084, MTP): $([IO.Path]::GetFileNameWithoutExtension($brain))"); $x.Enabled = $false
    } elseif ($script:runner -eq 'halobox') {
        $list = Get-HaloboxModels
        if (-not $list) { $x = $miModel.DropDownItems.Add('No models in halobox\models'); $x.Enabled = $false }
        foreach ($file in $list) {
            $est = Get-HaloboxEstGb $file
            $fits = Test-FitsVram $est
            $best = Get-BestHaloboxMode $file
            $label = ([IO.Path]::GetFileNameWithoutExtension($file) -replace '-\d{5}-of-\d{5}$', '') + " ($best)" + $(if (-not $fits) { " (~$([math]::Round($est)) GB - needs 96 GB)" } else { '' })
            $item = New-Object System.Windows.Forms.ToolStripMenuItem $label
            $item.Tag = $file; $item.Checked = ($file -eq $script:hbModel); $item.Enabled = $fits
            $item.add_Click({ param($sender, $e) Start-Halobox $sender.Tag $null })
            [void]$miModel.DropDownItems.Add($item)
        }
    } elseif ($script:runner -eq 'lemonade') {
        $list = Get-LemonadeModelsInfo
        if ($null -eq $list) { $x = $miModel.DropDownItems.Add('Lemonade is not running'); $x.Enabled = $false }
        foreach ($entry in @($list)) {
            $fits = Test-FitsVram $entry.estGb
            $label = $entry.id + $(if (-not $fits) { " (~$([math]::Round($entry.estGb)) GB - needs 96 GB)" } else { '' })
            $item = New-Object System.Windows.Forms.ToolStripMenuItem $label
            $item.Tag = $entry.id; $item.Checked = ($entry.id -eq $script:lmModel); $item.Enabled = $fits
            $item.add_Click({ param($sender, $e) Start-LemonadeLoad $sender.Tag })
            [void]$miModel.DropDownItems.Add($item)
        }
        [void]$miModel.DropDownItems.Add('-')
        $miLemBackend.Checked = ($script:lmBackend -eq 'rocm')
        [void]$miModel.DropDownItems.Add($miLemBackend)
    } else {
        foreach ($key in $models.Keys) {
            $est = Get-GufoEstGb $key
            $fits = Test-FitsVram $est
            $label = $models[$key] + $(if (-not $fits) { " (~$([math]::Round($est)) GB - needs 96 GB)" } else { '' })
            $item = New-Object System.Windows.Forms.ToolStripMenuItem $label
            $item.Tag = $key; $item.Checked = ($key -eq $script:model); $item.Enabled = $fits
            $item.add_Click({ param($sender, $e) if ($sender.Tag -ne $script:model) { Switch-Runner 'gufo' $sender.Tag } })
            [void]$miModel.DropDownItems.Add($item)
        }
        [void]$miModel.DropDownItems.Add('-')
        $miLarge.Checked = $script:large; $miLarge.Enabled = (Test-FitsVram (Get-GufoEstGb $script:model))
        [void]$miModel.DropDownItems.Add($miLarge)
    }
    [void]$miModel.DropDownItems.Add($miRestart)
})
$miTools   = New-Object System.Windows.Forms.ToolStripMenuItem 'Tools'
[void]$menu.Items.Add($miTools)
$miCopy    = $miTools.DropDownItems.Add('Copy API address')
$miLog     = $miTools.DropDownItems.Add('Open the active runner''s log')
$miAwake   = New-Object System.Windows.Forms.ToolStripMenuItem 'Keep PC awake while busy'
$miAwake.Checked = $true
$miAwake.CheckOnClick = $true
$miAwake.add_Click({
    $script:keepAwakeEnabled = $miAwake.Checked
    Set-Awake ($script:state -eq 'loading' -or $script:state -eq 'busy')
})
[void]$miTools.DropDownItems.Add($miAwake)
$miAwakeAc = New-Object System.Windows.Forms.ToolStripMenuItem 'Keep PC awake on AC (full speed for remote chat)'
$miAwakeAc.Checked = $script:keepAwakeOnAc
$miAwakeAc.CheckOnClick = $true
$miAwakeAc.add_Click({
    $script:keepAwakeOnAc = $miAwakeAc.Checked
    try { Set-Content -Path $awakeAcFile -Value $(if ($script:keepAwakeOnAc) { 'on' } else { 'off' }) -Encoding ascii } catch { }
    Set-Awake ($script:state -eq 'loading' -or $script:state -eq 'busy')
})
[void]$miTools.DropDownItems.Add($miAwakeAc)
[void]$menu.Items.Add('-')
$miRestartBridge = $menu.Items.Add('Restart Search Bridge (:8089)')
$miRestartTray = $menu.Items.Add('Restart Tray + Bridge (keeps LLM)')
$miExit    = $menu.Items.Add('Exit LM-Runner')
$tray.ContextMenuStrip = $menu

function Restart-Bridge {
    if ($script:bridge -and -not $script:bridge.HasExited) {
        try { $script:bridge.Kill() } catch { }
    }
    try {
        $pids8089 = netstat -ano -p TCP | Select-String '127\.0\.0\.1:8089.*LISTENING' | ForEach-Object { ($_ -split '\s+')[-1] } | Select-Object -Unique
        foreach ($p in $pids8089) {
            if ($p -match '^\d+$') { & "$env:SystemRoot\System32\taskkill.exe" /PID $p /T /F | Out-Null }
        }
    } catch { }
    Start-Sleep -Milliseconds 350
    $script:bridge = Start-Process -FilePath "$root\mcp-venv\Scripts\python.exe" -ArgumentList '-I', "`"$root\gufo-search-bridge.py`"" `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logsDir\search-bridge.out.log" -RedirectStandardError "$logsDir\search-bridge.log"
    $tray.ShowBalloonTip(3000, 'LM-Runner', 'Search Bridge (:8089) restarted without touching the loaded LLM.', 'Info')
}
$miRestartBridge.add_Click({ Restart-Bridge })

function Restart-Tray([bool]$alsoRestartBridge = $true) {
    $timer.Stop()
    if ($alsoRestartBridge) {
        if ($script:bridge -and -not $script:bridge.HasExited) { try { $script:bridge.Kill() } catch { } }
        try {
            $pids8089 = netstat -ano -p TCP | Select-String '127\.0\.0\.1:8089.*LISTENING' | ForEach-Object { ($_ -split '\s+')[-1] } | Select-Object -Unique
            foreach ($p in $pids8089) {
                if ($p -match '^\d+$') { & "$env:SystemRoot\System32\taskkill.exe" /PID $p /T /F | Out-Null }
            }
        } catch { }
        Start-Sleep -Milliseconds 250
    }
    $tray.Visible = $false
    $tray.Dispose()
    try { $mutex.ReleaseMutex() } catch { }
    try { $mutex.Dispose() } catch { }
    $relaunchArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$root\qwen-tray.ps1`"", '-Port', $Port)
    if ($StateFile) { $relaunchArgs += @('-StateFile', "`"$StateFile`"") }
    Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -ArgumentList $relaunchArgs -WindowStyle Hidden | Out-Null
    [System.Windows.Forms.Application]::Exit()
}
$miRestartTray.add_Click({ Restart-Tray $true })

$miAgent.add_Click({ Open-Agent $false })
$tray.add_DoubleClick({ Start-Process "$root\lm-chat.html" })
$miWeb.add_Click({ Open-Agent $true })
$miCopy.add_Click({
    if ($script:runner -eq 'pair') { $addr = 'http://127.0.0.1:8083/v1 (writer) and http://127.0.0.1:8084/v1 (planner)'; $name = 'the pair' }
    elseif ($script:runner -eq 'halobox') { $addr = 'http://127.0.0.1:8083/v1'; $name = [IO.Path]::GetFileNameWithoutExtension($script:hbModel) }
    elseif ($script:runner -eq 'lemonade') { $addr = 'http://127.0.0.1:13305/api/v1'; $name = $(if ($script:lmModel) { $script:lmModel } else { 'the loaded model' }) }
    else { $addr = "$url/v1"; $name = if ($script:model -eq 'qwen36heretic') { 'qwen36-35b-heretic' } elseif ($script:model -eq 'qwen4heretic') { 'qwen4-35b-heretic' } elseif ($script:model -eq 'qwen4') { 'qwen4-35b' } else { 'flash-next' } }
    [System.Windows.Forms.Clipboard]::SetText($addr)
    $tray.ShowBalloonTip(3000, 'LM-Runner', "Copied $addr (model name: $name, any API key)", 'Info')
})
$miLog.add_Click({
    if ($script:runner -eq 'pair') {
        Start-Process notepad.exe "$logsDir\halobox.err.log"
        if (Test-Path "$logsDir\halobox-brain.err.log") { Start-Process notepad.exe "$logsDir\halobox-brain.err.log" }
    } elseif ($script:runner -eq 'halobox') { Start-Process notepad.exe "$logsDir\halobox.err.log" }
    elseif ($script:runner -eq 'lemonade') { Start-Process notepad.exe "$root\lemonade-data\lemond.out.log" }
    else { Start-Process notepad.exe "$logsDir\server.err.log" }
})
$miRestart.add_Click({
    $script:vramGb = Get-VramMode
    if ($script:runner -eq 'pair') { Start-Pair; return }
    if ($script:runner -eq 'halobox') { Start-Halobox $script:hbModel $script:hbMode; return }
    if ($script:runner -eq 'lemonade') { if ($script:lmModel) { Start-LemonadeLoad $script:lmModel }; return }
    if (-not (Test-FitsVram (Get-GufoEstGb $script:model))) { $tray.ShowBalloonTip(4000, 'LM-Runner', "$($models[$script:model]) needs the 96 GB VRAM allocation.", 'Warning'); return }
    Stop-Server
    Set-Tray 'loading' (New-TrayIcon 'G' $amber) 'LM-Runner: loading...' 'Loading...'
    Start-Server
})
$miExit.add_Click({
    $timer.Stop()
    Stop-Server
    Stop-Halobox
    if ($script:bridge -and -not $script:bridge.HasExited) { try { $script:bridge.Kill() } catch { } }
    if ($script:lemond -and -not $script:lemond.HasExited) {
        # also ends the llama-server Lemonade started, freeing the GPU
        & "$env:SystemRoot\System32\taskkill.exe" /PID $script:lemond.Id /T /F | Out-Null
    }
    $tray.Visible = $false
    $tray.Dispose()
    [System.Windows.Forms.Application]::Exit()
})

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 1000
$timer.add_Tick({
    # LM Chat can lend the GPU to Lemonade: the search bridge writes "stop" or "start" into gufo-control.txt.
    $ctl = "$root\gufo-control.txt"
    if (Test-Path $ctl) {
        $want = ("" + (Get-Content $ctl -TotalCount 1 -ErrorAction SilentlyContinue)).Trim()
        Remove-Item $ctl -Force -ErrorAction SilentlyContinue
        if ($want -eq 'restart-bridge') { Restart-Bridge; return }
        if ($want -eq 'restart-tray') { Restart-Tray $true; return }
        if ($want -eq 'restart-tray-only') { Restart-Tray $false; return }
        if ($want -eq 'pair') { Start-Pair; return }
        if ($want -match '^halobox\|') {
            # LM Chat asked for a halo-box model: halobox|<file>|<mode>
            $hp = $want.Split('|'); Start-Halobox $hp[1] $(if ($hp.Count -gt 2) { $hp[2] } else { $null }); return
        }
        if ($want -eq 'stop') {
            # LM Chat loads the Lemonade model itself; the tray just follows along.
            Stop-Halobox
            $script:runner = 'lemonade'; Save-Runner
            if ($script:proc -and -not $script:proc.HasExited) { Stop-Server }
            return
        }
        if ($want -eq 'start' -or $want -match '^start\|') {
            $script:vramGb = Get-VramMode
            $reqModel = if ($want -match '^start\|(.+)$') { $Matches[1].Trim() } else { $script:model }
            if (-not $models.Contains($reqModel)) { $reqModel = $script:model }
            $needGb = Get-GufoEstGb $reqModel
            if (-not (Test-FitsVram $needGb)) {
                $tray.ShowBalloonTip(4000, 'LM-Runner', "$($models[$reqModel]) needs the 96 GB VRAM allocation.", 'Warning')
                return
            }
            Stop-Halobox
            Unload-Lemonade
            $script:runner = 'gufo'; Save-Runner
            if ($reqModel -ne $script:model) {
                $script:model = $reqModel
                Set-Content -Path $modelFile -Value $script:model -Encoding ascii
                Stop-Server
            }
            if (-not $script:proc -or $script:proc.HasExited) {
                Set-Tray 'loading' (New-TrayIcon 'G' $amber) 'LM-Runner: loading...' "Loading $($models[$script:model])..."
                Start-Server
            }
            return
        }
    }
    if ($script:runner -eq 'pair') {
        # The coding pair: ready when both servers answer, busy while either is generating.
        $upN = 0; $busyNow = $false
        foreach ($port in 8083, 8084) {
            try { $req = [System.Net.WebRequest]::Create("http://127.0.0.1:$port/health"); $req.Timeout = 700; $req.GetResponse().Close(); $upN++ } catch { continue }
            try { $req = [System.Net.WebRequest]::Create("http://127.0.0.1:$port/slots"); $req.Timeout = 500; $rd = New-Object System.IO.StreamReader ($req.GetResponse().GetResponseStream()); $sl = $json.DeserializeObject($rd.ReadToEnd()); $rd.Close(); if (@($sl | Where-Object { $_['is_processing'] }).Count) { $busyNow = $true } } catch { }
        }
        if ($upN -eq 2) {
            if ($busyNow) { Set-Tray 'busy' (New-TrayIcon 'P' $blue) 'LM-Runner: coding pair busy' 'Coding pair (Qwen3-Coder + Chadrock) - generating' }
            else { Set-Tray 'ready' (New-TrayIcon 'P' $green) 'LM-Runner: coding pair ready' 'Coding pair (Qwen3-Coder + Chadrock) - ready' }
        } elseif (($script:hbProc -and $script:hbProc.HasExited) -or ($script:hbProc2 -and $script:hbProc2.HasExited)) {
            if ($script:state -ne 'stopped') { Set-Tray 'stopped' (New-TrayIcon 'P' $red) 'LM-Runner: coding pair stopped' 'A coding-pair server stopped (see the logs, or Restart model)' }
        } elseif ($script:state -ne 'loading') {
            Set-Tray 'loading' (New-TrayIcon 'P' $amber) 'LM-Runner: loading...' 'Loading the coding pair on halo-box...'
        }
        return
    }
    if ($script:runner -eq 'halobox') {
        # halo-box holds the GPU: show its model, and keep the PC awake while it is generating.
        $hbName = [IO.Path]::GetFileNameWithoutExtension($script:hbModel)
        # start-halobox.ps1 may switch MTP to n-gram for models without an MTP head; show what actually runs.
        try { $hr = ("" + (Get-Content "$root\halobox-running.txt" -TotalCount 1)).Split('|'); if ($hr.Count -gt 1 -and $hr[0] -eq $hbName -and $hr[1] -in 'mtp', 'dflash', 'dflash2', 'ngram', 'plain') { $script:hbMode = $hr[1] } } catch { }
        $up = $false; $busyNow = $false
        try { $req = [System.Net.WebRequest]::Create('http://127.0.0.1:8083/health'); $req.Timeout = 700; $req.GetResponse().Close(); $up = $true } catch { }
        if ($up) {
            try { $req = [System.Net.WebRequest]::Create('http://127.0.0.1:8083/slots'); $req.Timeout = 500; $rd = New-Object System.IO.StreamReader ($req.GetResponse().GetResponseStream()); $sl = $json.DeserializeObject($rd.ReadToEnd()); $rd.Close(); $busyNow = @($sl | Where-Object { $_['is_processing'] }).Count -gt 0 } catch { }
            if ($busyNow) { Set-Tray 'busy' (New-TrayIcon 'H' $blue) 'LM-Runner: halo-box busy' "halo-box - $hbName ($($script:hbMode)) - generating" }
            else { Set-Tray 'ready' (New-TrayIcon 'H' $green) "LM-Runner: halo-box, $hbName" "halo-box - $hbName ($($script:hbMode)) - ready" }
        } elseif ($script:hbProc -and $script:hbProc.HasExited) {
            if ($script:state -ne 'stopped') { Set-Tray 'stopped' (New-TrayIcon 'H' $red) 'LM-Runner: halo-box stopped' 'halo-box stopped (see the log, or Restart model)' }
        } elseif ($script:state -ne 'loading') {
            Set-Tray 'loading' (New-TrayIcon 'H' $amber) 'LM-Runner: loading...' "Loading $hbName on halo-box..."
        }
        return
    }
    if ($script:runner -eq 'lemonade') {
        # Lemonade holds the GPU: show its model, and keep the PC awake while it is generating.
        $lm = Get-LemonadeLoaded
        if ($lm) {
            if ($lm -ne $script:lmModel) { $script:lmModel = $lm; Save-Runner }
            $busyNow = $false
            try { $req = [System.Net.WebRequest]::Create('http://127.0.0.1:8001/slots'); $req.Timeout = 500; $rd = New-Object System.IO.StreamReader ($req.GetResponse().GetResponseStream()); $sl = $json.DeserializeObject($rd.ReadToEnd()); $rd.Close(); $busyNow = @($sl | Where-Object { $_['is_processing'] }).Count -gt 0 } catch { }
            $be = $(if ($script:lmBackend -eq 'rocm') { 'ROCm' } else { 'Vulkan' })
            if ($busyNow) { Set-Tray 'busy' (New-TrayIcon 'L' $blue) "LM-Runner: Lemonade busy" "Lemonade - $lm ($be) - generating" }
            else { Set-Tray 'ready' (New-TrayIcon 'L' $green) "LM-Runner: Lemonade, $lm".Substring(0, [math]::Min(63, ("LM-Runner: Lemonade, $lm").Length)) "Lemonade - $lm ($be) - ready" }
        } elseif ($script:state -ne 'loading') {
            Set-Tray 'loading' (New-TrayIcon 'L' $amber) 'LM-Runner: Lemonade, no model loaded' 'Lemonade - no model loaded (pick one under Model)'
        }
        return
    }
    if (-not $script:proc -or $script:proc.HasExited) {
        if ($script:state -ne 'stopped') {
            Set-Tray 'stopped' (New-TrayIcon 'G' $red) 'LM-Runner: stopped' 'Stopped (see log, or Restart)'
            $tray.ShowBalloonTip(4000, 'LM-Runner', 'The server stopped. Right-click the icon to restart or open the log.', 'Warning')
        }
        return
    }

    $slots = Get-Slots
    if ($null -eq $slots) {
        if ($script:state -ne 'loading') { Set-Tray 'loading' (New-TrayIcon 'G' $amber) 'LM-Runner: loading...' 'Loading...' }
        return
    }
    if ($script:state -eq 'loading' -or $script:state -eq '') {
        $tray.ShowBalloonTip(3000, 'LM-Runner', "Ready at $url", 'Info')
    }

    # Work out tokens per second from how far each busy slot advanced since the last tick.
    $now = [DateTime]::UtcNow
    $rate = 0.0; $busy = 0; $inFlight = 0
    foreach ($s in $slots) {
        $id = $s['id']
        $decoded = 0
        if ($s['next_token']) {
            $nt = $s['next_token']
            if ($nt -is [System.Array]) { $nt = $nt[0] }
            if ($nt -and $nt['n_decoded']) { $decoded = [int]$nt['n_decoded'] }
        }
        $p = $script:prev[$id]
        $sameTask = $p -and $p.task -eq $s['id_task']
        if ($s['is_processing']) {
            $busy++
            $inFlight += $decoded
            if ($sameTask -and $decoded -ge $p.decoded) {
                $secs = ($now - $p.time).TotalSeconds
                if ($secs -gt 0.2) { $rate += ($decoded - $p.decoded) / $secs }
            }
            $script:prev[$id] = @{ task = $s['id_task']; decoded = $decoded; time = $now; busy = $true }
        } else {
            if ($p -and $p.busy) { $script:total += $p.decoded; $script:finished++ }
            $script:prev[$id] = @{ task = $s['id_task']; decoded = 0; time = $now; busy = $false }
        }
    }

    $n = @($slots).Count
    $sum = $script:total + $inFlight
    if ($busy -gt 0) {
        $shown = [int][math]::Round($rate)
        $label = if ($shown -gt 0) { "$shown" } else { '..' }     # '..' while it is still reading the prompt
        $tip = if ($shown -gt 0) { "LM-Runner: $shown tok/s, $busy of $n slots busy" } else { "LM-Runner: reading prompt, $busy of $n slots busy" }
        Set-Tray 'busy' (New-TrayIcon $label $blue) $tip ("{0} - {1:N0} tokens this session" -f $tip.Substring(11), $sum)
    } else {
        Set-Tray 'ready' (New-TrayIcon 'G' $green) ("LM-Runner: idle, {0:N0} tokens in {1} requests" -f $sum, $script:finished) ("{3} idle - {0:N0} tokens in {1} requests - {2}" -f $sum, $script:finished, $url, ($models[$script:model] + $(if ($script:large) { ', 409k context' } else { '' })))
    }
})

# If a Gufo server is already answering on this port (e.g. tray died and was auto-revived),
# adopt its process instead of refusing to start so model switching keeps working seamlessly.
$adoptedGufo = $false
if ($null -ne (Get-Slots)) {
    try {
        $existing = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
            $_.ProcessId -ne $PID -and $_.Name -match 'powershell' -and $_.CommandLine -match 'start-qwen\.ps1'
        } | Select-Object -First 1
        if (-not $existing) {
            $existing = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
                $_.Name -eq 'gufo.exe'
            } | Select-Object -First 1
        }
        if ($existing) {
            $script:proc = Get-Process -Id $existing.ProcessId -ErrorAction SilentlyContinue
            $adoptedGufo = $true
        }
    } catch { }
    if (-not $adoptedGufo) {
        $tray.Visible = $false; $tray.Dispose()
        [System.Windows.Forms.MessageBox]::Show("A model server is already running on port $Port (probably in a PowerShell window). Close that first, then start this again.", 'LM-Runner') | Out-Null
        $mutex.ReleaseMutex()
        exit
    }
}

# Search bridge for the chat page (gufo-search-bridge.py, 127.0.0.1:8089): lets "Web search" in LM Chat
# use the Brave tools. Started here unless one is already answering; stopped again on Exit.
$script:bridge = $null
try {
    $req = [System.Net.WebRequest]::Create('http://127.0.0.1:8089/health'); $req.Timeout = 700
    $req.GetResponse().Close()
} catch {
    $script:bridge = Start-Process -FilePath "$root\mcp-venv\Scripts\python.exe" -ArgumentList '-I', "`"$root\gufo-search-bridge.py`"" `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput "$logsDir\search-bridge.out.log" -RedirectStandardError "$logsDir\search-bridge.log"
}

# Lemonade (D:\LocalAI\lemonade, 127.0.0.1:13305) for the GGUF models Gufo cannot run; LM Chat can switch to it.
# Started here unless already running, idle until a model is loaded; stopped again on Exit.
$script:lemond = $null
if (-not (Get-Process lemond -ErrorAction SilentlyContinue)) {
    $lexe = "$root\lemonade\lemonade-embeddable-2026.47.1-windows-x64\lemond.exe"
    if (Test-Path $lexe) {
        $script:lemond = Start-Process -FilePath $lexe -ArgumentList "`"$root\lemonade-data\cache`"", "`"$root\lemonade-data\config`"", '--no-broadcast' `
            -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\lemonade-data\lemond.out.log" -RedirectStandardError "$root\lemonade-data\lemond.err.log"
    }
}

if ($adoptedGufo) {
    $script:runner = 'gufo'
    if (Test-Path "$root\running-model.txt") {
        $rm = ("" + (Get-Content "$root\running-model.txt" -TotalCount 1 -ErrorAction SilentlyContinue)).Trim()
        if ($models.Contains($rm)) { $script:model = $rm }
    }
} elseif ($script:runner -eq 'pair') { Start-Pair }
elseif ($script:runner -eq 'halobox') { Start-Halobox $script:hbModel $script:hbMode }
elseif ($script:runner -eq 'lemonade') { if ($script:lmModel -and (Get-LemonadeLoaded) -ne $script:lmModel) { Start-LemonadeLoad $script:lmModel } }
elseif (Test-FitsVram (Get-GufoEstGb $script:model)) { Start-Server }
else { Set-Tray 'stopped' (New-TrayIcon 'G' $amber) 'LM-Runner: 64 GB VRAM mode' '64 GB mode: selected Gufo model needs 96 GB (pick Qwen4 or another runner)' }
$timer.Start()
[System.Windows.Forms.Application]::Run()
try { $mutex.ReleaseMutex() } catch { }