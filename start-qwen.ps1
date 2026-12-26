# Starts Qwen3.8-Flash-Next (UD-Q4_K_XL) + MTP on the Radeon 8060S with the Gufo engine (D:\LocalAI\gufo).
# OpenAI-compatible API only (no web UI): http://127.0.0.1:8080/v1, model name "flash-next".
# (Qwen 27B, gpt-oss and llama.cpp were removed on 2026-11-20; Flash-Next on Gufo is the only model left.)
#
# Examples:
#   .\start-qwen.ps1
#   .\start-qwen.ps1 -Port 8081 -Context 65536 -Extra '--think','off'
param(
    [ValidateSet('flashnext', 'orca', 'qwen4', 'qwen4heretic', 'qwen4q6', 'qwen36heretic', 'nemochonk')]
    [string]$Model = 'flashnext',   # flashnext = Qwen3.8-Flash-Next; qwen4/qwen4heretic/qwen4q6 = Qwen4-35B-A3B (+ Vision + DFlash2/MTP); nemochonk = NemoChonk-Nano-95B-A7B Heretic (+ Vision + MTP); qwen36heretic = Qwen3.6-35B-A3B Heretic (+ NPU + DFlash2/MTP); orca = uncensored Flash-Next (+ DFlash2)
    [string]$Drafter = 'official',  # orca only: 'official' = the Unsloth MTP drafter (default; measured a hair faster with the NeosQ build, 2026-11-21), 'own' = NeosQ's drafter, 'off' = none
    [int]$Port = 8080,
    [int]$Context = 0,        # tokens per conversation (prompt + reply); 0 = the default below
    [switch]$Large,           # large-context mode: 409600 tokens with YaRN (the tray's "Large context" item)
    [string[]]$Extra = @()    # extra Gufo options, appended as given
)

$root = 'D:\LocalAI'

# Flash-Next (104 GB) only fits with AMD Software's Variable Graphics Memory at 96 GB AND a large pagefile
# (90 GB on C: since 2026-11-20; the D: pagefile stopped being created). With the default split it fails at ~64 GB ("device allocation failed"); with 96 GB but
# only a small pagefile it runs out of commit.
# Measured 2026-11-19 with exactly these settings (1 session, 65536 context, RAM cache off):
# ready in 21-24 s, 43-49 tok/s, prompts read at 1,355-1,482 tok/s. More sessions untested.
# Requests must send "model": "flash-next". Thinking is on by default; add -Extra '--think','off'
# for long documents (with thinking on it used a 5,000-token reply budget without answering).
# Large mode (YaRN, above the native 262144). Tested 2026-11-20 at 409600: a 318k-token document was read at
# 1,231 tok/s and answered correctly at 68 tok/s; GPU memory 94.8 of 96 GB, about 9 GB commit left.
# 524288 and 655360 also load but spill out of GPU memory into system RAM and were not tested with a document.
# A conversation stays in normal (non-YaRN) mode until it actually holds more than 262144 tokens.
if ($Large -and $Context -le 0) { $Context = 409600 }
if ($Context -gt 262144 -and $Extra -notcontains '--enable-yarn') { $Extra += '--enable-yarn' }
if ($Context -le 0) { $Context = 131072 }
# Keep the opencode agent's idea of the window in step with what is actually loaded (normal or Large mode).
if ($Port -eq 8080) {
    try {
        $oc = "$env:USERPROFILE\.config\opencode\opencode.json"
        if (Test-Path $oc) {
            $old = [IO.File]::ReadAllText($oc)
            # Only the first limit (the gufo provider's flash-next); the halo-box and Lemonade entries keep their own.
            $new = ([regex]'("limit"\s*:\s*\{\s*"context"\s*:\s*)\d+').Replace($old, "`${1}$Context", 1)
            if ($new -ne $old) { [IO.File]::WriteAllText($oc, $new, (New-Object Text.UTF8Encoding $false)) }
        }
    } catch { [Console]::Error.WriteLine("start-qwen: could not update the opencode context limit: $($_.Exception.Message)") }
}   # tested 2026-11-19: 100k-token document read fine, about 20 GB RAM left free
$env:GUFO_MODELS_DIR = "$root\gufo-models"
$vramMode64 = (Test-Path "$root\vram-mode.txt") -and ((Get-Content "$root\vram-mode.txt" -TotalCount 1 -ErrorAction SilentlyContinue).Trim() -eq '64')

# GPU & commit release pause: run BEFORE checking memory headroom so switching from halo-box, Lemonade,
# ComfyUI, or a previous Gufo model finishes freeing VRAM/pagefile commit instead of tripping a false abort.
$stopFile = "$root\last-stop.txt"
function Mark-Stop { try { Set-Content $stopFile "$((Get-Date).ToString('o'))|$Model" -Encoding ascii } catch { } }
function Wait-GpuRelease {
    if (-not (Test-Path $stopFile)) { return }
    try {
        $parts = ("" + (Get-Content $stopFile -TotalCount 1)).Split('|')
        $need = 150
        $remain = [int]($need - ((Get-Date) - [datetime]::Parse($parts[0], $null, 'RoundtripKind')).TotalSeconds)
        if ($remain -gt 0 -and $remain -le $need) {
            [Console]::Error.WriteLine("start-qwen: waiting up to $remain s for the GPU to release the previous model")
            $until = (Get-Date).AddSeconds($remain)
            while ((Get-Date) -lt $until) {
                $gb = $null
                try { $gb = ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples | Measure-Object CookedValue -Maximum).Maximum / 1GB } catch { }
                if ($null -ne $gb -and $gb -lt 10) { Start-Sleep 3; break }
                Start-Sleep 2
            }
        }
    } catch { }
}
Wait-GpuRelease

$needCommitGb = if ($Model -eq 'qwen36heretic') { 32.0 } elseif ($Model -in @('qwen4', 'qwen4heretic')) { 42.0 } elseif ($Model -in @('qwen4q6', 'nemochonk')) { 56.0 } else { 95.0 }
$needHostGb   = if ($Model -in @('qwen4', 'qwen4heretic', 'qwen4q6', 'qwen36heretic', 'nemochonk')) { 4.0 } else { 8.0 }
$npuFloorRam    = if ($Model -eq 'orca' -and $Context -le 131072) { 16.0 } elseif ($Model -in @('qwen4', 'qwen4heretic', 'qwen36heretic')) { 9.0 } else { $needHostGb }
$npuFloorCommit = if ($Model -eq 'orca' -and $Context -le 131072) { 100.0 } else { $needCommitGb }

# Before loading 104 GB Flash-Next models, reclaim any ComfyUI process holding reserved PyTorch ROCm VRAM/commit
# (gufo-search-bridge.py restarts ComfyUI automatically on demand for /imagine and /studio).
if ($Model -in @('orca', 'flashnext')) {
    try {
        $comfyProcs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'ComfyUI\\main\.py' })
        if ($comfyProcs.Count -gt 0) {
            [Console]::Error.WriteLine("start-qwen: stopping idle ComfyUI to free VRAM/commit for $Model")
            foreach ($cp in $comfyProcs) { Stop-Process -Id $cp.ProcessId -Force -ErrorAction SilentlyContinue }
            Start-Sleep 3
        }
    } catch { }
}

# Wait up to 30s if another runner (halo-box / Lemonade / ComfyUI) is still tearing down VRAM or commit.
$osMem = $null; $totalHostGb = 32.0; $freeHostGb = 16.0; $freeCommitGb = 100.0
$settleDeadline = (Get-Date).AddSeconds(30)
$npuWaitUntil   = (Get-Date).AddSeconds(12)
while ($true) {
    try { $osMem = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop } catch { $osMem = $null }
    if (-not $osMem) { break }
    $totalHostGb  = [math]::Round($osMem.TotalVisibleMemorySize / 1MB, 1)
    $freeHostGb   = [math]::Round($osMem.FreePhysicalMemory / 1MB, 1)
    $freeCommitGb = [math]::Round($osMem.FreeVirtualMemory / 1MB, 1)
    $gpuUsedGb = $null
    try { $gpuUsedGb = ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples | Measure-Object CookedValue -Maximum).Maximum / 1GB } catch { }
    $gpuClear   = ($null -eq $gpuUsedGb -or $gpuUsedGb -lt 10.0)
    $minReady   = ($freeCommitGb -ge $needCommitGb -and $freeHostGb -ge $needHostGb)
    $npuReady   = ($freeCommitGb -ge $npuFloorCommit -and $freeHostGb -ge $npuFloorRam)
    if ($gpuClear -and $minReady -and ($npuReady -or (Get-Date) -ge $npuWaitUntil)) { break }
    if ((Get-Date) -ge $settleDeadline) { break }
    Start-Sleep 2
}

# XDNA2 NPU offload (runtime-M):
# Measured 2026-12-16 at full Strix Halo TDP in 96 GB VRAM mode:
#   - GUFO_TWO_BANK=1 + GUFO_PREFILL_TILE=8192 causes NPU wait runaway -> GPU stall -> Kernel-Power 41 hard reset at pp8192+.
#   - GUFO_NPU_WHOLE=1 + GUFO_PREFILL_TILE=4096 (NO GUFO_TWO_BANK) runs 100% crash-free with 0 us GPU stall across 540-648 layers,
#     saves 1.45-3.6 GB GPU VRAM, cuts orca prefill scratch from 3.67 GiB -> 0.37 GiB, and boosts prefill (+2.5-4.4% full TDP, +14-16% power-capped).
$npuDir = if (Test-Path "$root\gufo\npu-tools\runtime_mk") { "$root\gufo\npu-tools" } elseif (Test-Path "$root\gufo-v039-npu\npu-tools\runtime_mk") { "$root\gufo-v039-npu\npu-tools" } else { "$root\gufo\npu-tools" }
$hasNpu = Test-Path "$npuDir\runtime_mk"
$useNpu = $false
if ($hasNpu -and ($env:GUFO_NPU -ne '0')) {
    if ($Model -in @('qwen4', 'qwen4heretic', 'qwen36heretic')) {
        if ($freeHostGb -ge 9.0) { $useNpu = $true }
        else { [Console]::Error.WriteLine("start-qwen: only ${freeHostGb} GB free host RAM; disabling XDNA2 NPU offload for $Model") }
    } elseif ($Model -eq 'orca' -and $Context -le 131072) {
        if ($freeHostGb -ge 16.0 -and $freeCommitGb -ge 100.0) { $useNpu = $true }
        else { [Console]::Error.WriteLine("start-qwen: headroom (${freeHostGb} GB RAM / ${freeCommitGb} GB commit) below orca NPU floor (16/100 GB); using GPU-only") }
    }
}

Remove-Item Env:GUFO_NPU, Env:GUFO_NPU_DIR, Env:GUFO_NPU_WHOLE, Env:GUFO_TWO_BANK, Env:GUFO_PREFILL_TILE, Env:GUFO_QWEN_SPARSE_ATTN -ErrorAction SilentlyContinue
if ($useNpu) {
    $env:GUFO_NPU_DIR      = $npuDir
    $env:GUFO_NPU_WHOLE    = '1'
    $env:GUFO_PREFILL_TILE = '4096'
    # Never enable GUFO_TWO_BANK=1 automatically (triggers full-TDP Kernel-Power 41 hard resets on pp8192+)
} else {
    $env:GUFO_NPU = '0'
    # Keep GPU-only prefill scratch compact on 32 GB host-RAM (96 GB VRAM) and 64 GB VRAM configs
    if ($vramMode64 -or $totalHostGb -le 36.0) {
        $env:GUFO_PREFILL_TILE = '8192'
    }
}
if ($Model -eq 'qwen36heretic') { $env:GUFO_QWEN_SPARSE_ATTN = '1' }

# Pre-flight commit & host-RAM guard: refuse cleanly instead of triggering a Windows hard reset / DPC watchdog crash.
if ($osMem -and ($freeCommitGb -lt $needCommitGb -or $freeHostGb -lt $needHostGb)) {
    [Console]::Error.WriteLine("start-qwen: ABORTING launch of $Model - insufficient memory headroom after waiting (free RAM: ${freeHostGb} GB, need >= ${needHostGb} GB; free commit: ${freeCommitGb} GB, need >= ${needCommitGb} GB). Close VMs or large apps before loading.")
    exit 1
}

$q4CacheBytes = if ($totalHostGb -le 36.0) { 1073741824 } else { 4294967296 }
# 2 concurrent GPU KV slots on 35B models enables pipelined Parallel Thought (Writer + Thinker sharing weights at batch=2).
$q4Sessions = if ($env:GUFO_SESSIONS -match '^\d+$') { [int]$env:GUFO_SESSIONS } elseif ($Large -or $Context -gt 262144) { 1 } else { 2 }
$exe = "$root\gufo\gufo.exe"; $healthPath = '/ready'
$exeDir = "$root\gufo"
# Measured 2026-11-20 (pagefile now 90 GB on C:, commit limit 119.5 GB, about 16 GB commit left once loaded):
#   MTP drafter 77-89 tok/s on code, 41-44 on prose; no drafter 28-29 tok/s; DFlash2 is refused for this model.
#   Image input (--mmproj) works and costs no speed. 262144 context also loads (about 13 GB commit left).
# --stall-timeout-ms: a hung GPU request ends the server instead of hanging forever (exit 75 = GPU lost; restarted below).
# --reasoning-effort/-budget: the default (xhigh, unlimited) can think without ever answering.
$g = "$root\gufo-models\flash-next-q4"
$fnFirst = "$g\UD-Q4_K_XL\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
# Official 4-shard flash-next-q4 uses a 10.9 MB metadata-only shard 1 resolved via installed.json in gufo-prev (0.36.0);
# the Dec 3 dev build in gufo\ rejects 0-tensor shard 1, so route official flashnext through gufo-prev when present.
if ($Model -eq 'flashnext' -and (Test-Path "$root\gufo-prev\gufo.exe")) {
    $exe = "$root\gufo-prev\gufo.exe"
    $exeDir = "$root\gufo-prev"
    $argLine = "serve --host 127.0.0.1 --port $Port --max-request-bytes 134217728 llm --model flash-next-q4 --speculative mtp --mtp-model `"$g\MTP\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`" --mmproj `"$g\mmproj-BF16.gguf`" --sessions 1 --context $Context --served-model-name flash-next --cache-ram-bytes 1 --stall-timeout-ms 120000 --reasoning-effort medium --reasoning-budget 4000"
} else {
    $argLine = "serve --host 127.0.0.1 --port $Port --max-request-bytes 134217728 llm --model `"$fnFirst`" --speculative mtp --mtp-model `"$g\MTP\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`" --mmproj `"$g\mmproj-BF16.gguf`" --sessions 1 --context $Context --served-model-name flash-next --cache-ram-bytes 1 --stall-timeout-ms 120000 --reasoning-effort medium --reasoning-budget 4000"
}
Set-Location $exeDir
if ($Model -eq 'qwen4') {
    $q4 = "$root\gufo-models\qwen4-35b"
    $first = "$q4\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    if (-not (Test-Path $first)) { [Console]::Error.WriteLine("start-qwen: $first is missing."); exit 1 }
    $mtp = "$q4\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf"
    $spec = if ($Drafter -ne 'off' -and (Test-Path $mtp)) { "--speculative mtp --mtp-model `"$mtp`"" } else { '--speculative off' }
    $mm = "$q4\vision\mmproj-BF16.gguf"
    $mmArg = if (Test-Path $mm) { "--mmproj `"$mm`"" } else { '' }
    $argLine = "serve --host 127.0.0.1 --port $Port --max-request-bytes 134217728 llm --model `"$first`" $spec $mmArg --sessions $q4Sessions --context $Context --served-model-name qwen4-35b --cache-ram-bytes $q4CacheBytes --stall-timeout-ms 120000 --reasoning-effort low --reasoning-budget 4000"
} elseif ($Model -eq 'qwen4heretic') {
    $qh = "$root\gufo-models\qwen4-35b-heretic"
    $first = "$qh\UD-Q4_K_XL\Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf"
    if (-not (Test-Path $first)) { [Console]::Error.WriteLine("start-qwen: $first is missing."); exit 1 }
    $mtp = "$qh\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf"
    $spec = if ($Drafter -ne 'off' -and (Test-Path $mtp)) { "--speculative mtp --mtp-model `"$mtp`"" } else { '--speculative off' }
    $mm = "$qh\vision\mmproj-BF16.gguf"
    $mmArg = if (Test-Path $mm) { "--mmproj `"$mm`"" } else { '' }
    $argLine = "serve --host 127.0.0.1 --port $Port --max-request-bytes 134217728 llm --model `"$first`" $spec $mmArg --sessions $q4Sessions --context $Context --served-model-name qwen4-35b-heretic --cache-ram-bytes $q4CacheBytes --stall-timeout-ms 120000 --reasoning-effort low --reasoning-budget 4000"
} elseif ($Model -eq 'qwen4q6') {
    $q6 = "$root\gufo-models\qwen4-35b-q6"
    $first = "$q6\unsloth\UD-Q6_K_XL\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    if (-not (Test-Path $first)) { [Console]::Error.WriteLine("start-qwen: $first is missing."); exit 1 }
    $df = "$q6\DFlash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
    $mtp = "$q6\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf"
    $spec = switch ($Drafter) {
        'mtp' { if (Test-Path $mtp) { "--speculative mtp --mtp-model `"$mtp`"" } else { '--speculative off' } }
        'off' { '--speculative off' }
        default { if (Test-Path $df) { "--speculative dflash2 --dflash-model `"$df`"" } elseif (Test-Path $mtp) { "--speculative mtp --mtp-model `"$mtp`"" } else { '--speculative off' } }
    }
    $mm = "$q6\vision\mmproj-BF16.gguf"
    $mmArg = if (Test-Path $mm) { "--mmproj `"$mm`"" } else { '' }
    $argLine = "serve --host 127.0.0.1 --port $Port --max-request-bytes 134217728 llm --model `"$first`" $spec $mmArg --sessions $q4Sessions --context $Context --served-model-name qwen4-35b-q6 --cache-ram-bytes $q4CacheBytes --stall-timeout-ms 120000 --reasoning-effort low --reasoning-budget 4000"
} elseif ($Model -eq 'nemochonk') {
    $nc = "$root\gufo-models\nemochonk-95b-heretic"
    $first = "$nc\UD-Q4_K_XL\NemoChonk-Nano-95B-A7B-Heretic-Uncensored-UD-Q4_K_XL-00001-of-00002.gguf"
    if (-not (Test-Path $first)) { [Console]::Error.WriteLine("start-qwen: $first is missing."); exit 1 }
    $mtp = "$nc\mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    $spec = if ($Drafter -ne 'off' -and (Test-Path $mtp)) { "--speculative mtp --mtp-model `"$mtp`"" } else { '--speculative off' }
    $mm = "$nc\mmproj-BF16.gguf"
    $mmArg = if (Test-Path $mm) { "--mmproj `"$mm`"" } else { '' }
    # In 96 GB VRAM mode, the full 61.9 GiB model fits in dedicated GPU memory; disable auto expert-streaming
    # (which otherwise triggers from 32 GB host RAM < 61.9 GiB and adds 25-75 ms/tok CPU routing overhead).
    $streamArg = if (-not $vramMode64) { '--stream-experts=false' } else { '' }
    $ncCacheBytes = if ($totalHostGb -le 36.0) { 1610612736 } else { $q4CacheBytes }
    $argLine = "serve --host 127.0.0.1 --port $Port --max-request-bytes 134217728 llm --model `"$first`" $spec $mmArg $streamArg --sessions $q4Sessions --context $Context --served-model-name nemochonk-95b-heretic --cache-ram-bytes $ncCacheBytes --stall-timeout-ms 120000 --reasoning-effort low --reasoning-budget 4000"
} elseif ($Model -eq 'qwen36heretic') {
    if (Test-Path "$root\gufo-v039-npu\gufo.exe") {
        $exe = "$root\gufo-v039-npu\gufo.exe"
        $exeDir = "$root\gufo-v039-npu"
        Set-Location $exeDir
    }
    $q36 = "$root\gufo-models\qwen36-35b-heretic"
    $first = "$q36\Qwen3.6-35B-A3B-heretic.Q4_K_XL.gguf"
    if (-not (Test-Path $first)) { [Console]::Error.WriteLine("start-qwen: $first is missing."); exit 1 }
    $df = "$q36\DFlash2\Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf"
    $spec = switch ($Drafter) {
        'dflash2' { if (Test-Path $df) { "--speculative dflash2 --dflash-model `"$df`"" } else { '--speculative mtp --mtp-model embedded' } }
        'mtp'     { '--speculative mtp --mtp-model embedded' }
        'off'     { '--speculative off' }
        default   { if (Test-Path $df) { "--speculative auto --dflash-model `"$df`" --mtp-model embedded" } else { '--speculative mtp --mtp-model embedded' } }
    }
    $argLine = "serve --host 127.0.0.1 --port $Port --max-request-bytes 134217728 llm --model `"$first`" $spec --sessions $q4Sessions --context $Context --prefill-chunk 4096 --served-model-name qwen36-35b-heretic --cache-ram-bytes $q4CacheBytes --stall-timeout-ms 120000 --reasoning-effort medium --reasoning-budget 4000"
} elseif ($Model -eq 'orca') {
    # Community build: NeosQ/Qwen3.8-Flash-Next-Uncensored-UD-Q4_K_XL, a requant of OrcaRouter's abliteration in
    # the same Unsloth recipe as the official file (so Gufo's Flash-Next loader accepts it). Loaded by path.
    # (OrcaRouter's own Q4_K_S files in flash-next-uncensored do NOT load in Gufo 0.35.0: wrong tensor formats.) It answers under the same name "flash-next", so the chat page and
    # the agent need no changes. The vision file is the official one (the build leaves vision untouched).
    $o = "$root\gufo-models\flash-next-uncensored-ud"
    $first = "$o\Qwen3.8-Flash-Next-Uncensored-UD-Q4_K_XL-00001-of-00003.gguf"
    if (-not (Test-Path $first)) { [Console]::Error.WriteLine("start-qwen: $first is missing. Download it first (see download-orca.ps1 -FromRepo)."); exit 1 }
    $dflash = "$g\DFlash2\Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf"
    $spec = switch ($Drafter) {
        'mtp'      { "--speculative mtp --mtp-model `"$g\MTP\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`"" }
        'own'      { "--speculative mtp --mtp-model `"$o\Qwen3.8-Flash-Next-Uncensored-UD-Q4_K_XL-mtp-Q8_0.gguf`"" }
        'off'      { '--speculative off' }
        default    { if (Test-Path $dflash) { "--speculative dflash2 --dflash-model `"$dflash`"" } else { "--speculative mtp --mtp-model `"$g\MTP\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`"" } }
    }
    $argLine = "serve --host 127.0.0.1 --port $Port --max-request-bytes 134217728 llm --model $first $spec --mmproj $g\mmproj-BF16.gguf --sessions 1 --context $Context --prefill-chunk 4096 --served-model-name flash-next --cache-ram-bytes 1 --stall-timeout-ms 120000 --reasoning-effort medium --reasoning-budget 4000"
}
if ($Extra) { $argLine += ' ' + ($Extra -join ' ') }

# Retry: after the model is stopped, the GPU takes a while to release its memory, and a server started
# in that window dies within seconds. So if the server exits during startup, wait and try again
# (up to 5 attempts). Watchdog: if it is not answering /ready within $loadTimeout seconds, it is
# stopped and started again.
$loadTimeout = 180
try { Set-Content "$root\running-model.txt" $Model -Encoding ascii } catch { }
foreach ($attempt in 1..5) {
    $started = Get-Date
    # -NoNewWindow: the server writes to this script's output/error streams (the tray's log files).
    $proc = Start-Process -FilePath $exe -ArgumentList $argLine -NoNewWindow -PassThru
    $ready = $false; $hung = $false
    while (-not $proc.HasExited) {
        try {
            $req = [System.Net.WebRequest]::Create("http://127.0.0.1:$Port$healthPath"); $req.Timeout = 2000
            $resp = $req.GetResponse(); $resp.Close(); $ready = $true
        } catch { }
        if ($ready) { $proc.WaitForExit(); break }           # loaded: stay here until the server ends
        if (((Get-Date) - $started).TotalSeconds -gt $loadTimeout) {
            $hung = $true
            try { $proc.Kill() } catch { }
            break
        }
        Start-Sleep 2
    }
    if ($ready -or $hung) { Mark-Stop }                      # it held GPU memory until just now
    if ($ready -and $attempt -lt 5 -and $proc.ExitCode -eq 75) {   # GPU device lost while running: start again
        [Console]::Error.WriteLine("start-qwen: server lost the GPU (exit 75); restarting after the GPU release pause")
        Wait-GpuRelease
        continue
    }
    if ($ready -or $attempt -eq 5) { break }                 # ran normally (or out of attempts): do not restart
    if ($hung) {
        [Console]::Error.WriteLine("start-qwen: model not loaded after $loadTimeout s (attempt $attempt of 5); stopped it, retrying after the GPU release pause")
        Wait-GpuRelease
    } else {
        [Console]::Error.WriteLine("start-qwen: server exited during startup (attempt $attempt of 5); retrying in 30 s")
        Start-Sleep 30
    }
}
