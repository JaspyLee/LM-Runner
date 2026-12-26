# Starts a model on halo-box's Strix Halo build of llama.cpp (D:\LocalAI\halobox), the third LM-Runner runner.
# It loads formats Gufo and Lemonade cannot, such as the ROCmFP4 "Chadrock" GGUFs.
#   .\start-halobox.ps1 -Model CHADROCK3.6-35B-UNCENSORED-MTP-STRIX-LEAN.gguf -Mode mtp
# OpenAI-compatible API: http://127.0.0.1:8083/v1  (model name = the file name without .gguf)
# Modes, measured on Chadrock 35B, Vulkan (halo-box b1079, 262k ctx, lossless MTP vocab=32768 / pcum=0.50):
#   mtp    111.2 code / 68.7 prose / 1017 read tok/s (87% code, 63% prose MTP acc) — best all-round
#   ngram   69.5 / 70.5 / 137 (45-fn rewrite) — best for heavy verbatim rewrites
#   plain   72.6 / 72.7 / 66  — fallback without speculation
# Vulkan was faster than halo-box's ROCm build in every test, so Vulkan is used. Settings follow the Chadrock
# model card: one slot, f16 KV, batch 2048 / ubatch 512, split-mode none, flash attention, reasoning off.
param([string]$Model = '', [ValidateSet('mtp', 'dflash', 'dflash2', 'ngram', 'plain')][string]$Mode = 'mtp',
      [string]$Draft = '',       # separate draft file: an MTP head (with -Mode mtp) or a DFlash model (with -Mode dflash/dflash2)
      [int]$Port = 8083, [int]$Context = 262144,   # Chadrock's full trained context; only 1 layer in 4 has attention, so 256k of KV is about 5 GB
      [string]$Mmproj = '',      # optional vision projector (.gguf): lets the model see images; without it, text only
      [int]$CacheRamMiB = -1)    # host-RAM prompt cache (llama.cpp default 8192 MiB); 0 turns it off when memory is tight
$root = 'D:\LocalAI\halobox'
$dir = "$root\models"
if (-not $Model) { $Model = (Get-ChildItem $dir -Filter *.gguf | Where-Object { $_.Name -notmatch '(?i)mmproj' } | Select-Object -First 1).Name }
$path = if (Test-Path $Model) { $Model } else { Join-Path $dir $Model }
if (-not (Test-Path $path)) { [Console]::Error.WriteLine("start-halobox: model $path not found"); exit 1 }
$alias = [IO.Path]::GetFileNameWithoutExtension($path)
# MTP needs a model with its own MTP head (Chadrock has one; Qwen3-Coder does not). Look for the GGUF key that marks
# it (nextn_predict_layers) in the file's header, and fall back to n-gram, the best mode for code edits, without it.
$fs = [IO.File]::OpenRead($path); $buf = New-Object byte[] (8MB); $n = $fs.Read($buf, 0, $buf.Length); $fs.Close()
$head = [Text.Encoding]::ASCII.GetString($buf, 0, $n)
$isFlashNext = $alias -match '(?i)flash-next'
$isQwen4 = $alias -match '(?i)qwen4'
$isMuseGlimmer = $alias -match '(?i)muse[-_ ]?glimmer'
$isNemoChonk = $alias -match '(?i)nemochonk'
if ($isFlashNext -and -not $Draft -and $Mode -eq 'mtp') {
    $autoDraft = "$root\mtp\mtp-Qwen3.8-Flash-Next-Q4_0.gguf"
    if (Test-Path $autoDraft) { $Draft = $autoDraft }
} elseif ($isQwen4 -and -not $Draft -and $Mode -eq 'mtp' -and -not $head.Contains('nextn_predict_layers')) {
    $autoDraft = "$root\mtp\mtp-Qwen4-35B-A3B-Q8_0.gguf"
    if (Test-Path $autoDraft) { $Draft = $autoDraft }
} elseif ($isMuseGlimmer -and -not $Draft -and $Mode -in 'mtp', 'dflash', 'dflash2') {
    $autoDraft = "$root\mtp\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    if (Test-Path $autoDraft) { $Draft = $autoDraft; $Mode = 'dflash' }
}
if ($isMuseGlimmer -and -not $Mmproj) {
    $autoMm = "$root\mmproj\mmproj-Muse-Glimmer-1.5-30B-Heretic-BF16.gguf"
    $mtmdPath = "$root\vulkan\mtmd.dll"
    $mtmdSupports15 = (Test-Path $mtmdPath) -and ([Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($mtmdPath)).Contains('muse-glimmer-1.5'))
    if ($mtmdSupports15 -and (Test-Path $autoMm)) { $Mmproj = $autoMm }
} elseif ($isNemoChonk -and -not $Mmproj) {
    $autoMm = Get-ChildItem $dir -Filter '*mmproj*nemochonk*.gguf' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    if ($autoMm -and (Test-Path $autoMm)) { $Mmproj = $autoMm }
} elseif ($isQwen4 -and -not $Mmproj) {
    $autoMm = if ($alias -match '(?i)hauhaucs.*aggressive' -and (Test-Path "$root\models\mmproj-Qwen4-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf")) {
        "$root\models\mmproj-Qwen4-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf"
    } elseif (Test-Path "$root\models\mmproj-Qwen4-35B-A3B-BF16.gguf") {
        "$root\models\mmproj-Qwen4-35B-A3B-BF16.gguf"
    } else {
        "D:\LocalAI\gufo-models\qwen4-35b-heretic\vision\mmproj-BF16.gguf"
    }
    if (Test-Path $autoMm) { $Mmproj = $autoMm }
}
if ($Mode -eq 'mtp' -and -not $Draft -and -not $head.Contains('nextn_predict_layers')) { $Mode = 'ngram' }
if ($Mode -in 'dflash', 'dflash2' -and -not $Draft) { $Mode = 'ngram' }
# Hybrid models (attention on 1 layer in 4, like Chadrock & Qwen4) hold 256k in ~5-6 GB. Full-attention models (like
# Qwen3-Coder), NemoChonk-95B, or Flash-Next in 64 GB mode get 128k unless -Context says otherwise.
if (-not $PSBoundParameters.ContainsKey('Context') -and ($isFlashNext -or $isMuseGlimmer -or $isNemoChonk -or (-not $isQwen4 -and -not $head.Contains('.ssm.')))) { $Context = 131072 }
$kvType = if ($isFlashNext) { 'q8_0' } else { 'f16' }
$hbParallel = if ($isFlashNext) { 1 } else { 2 }
$reasonArgs = if ($isMuseGlimmer) { @('--reasoning', 'auto', '--reasoning-format', 'auto', '--reasoning-effort', 'low') } elseif ($isNemoChonk) { @('--reasoning', 'auto', '--reasoning-format', 'auto') } elseif ($isQwen4) { @('--reasoning', 'auto', '--reasoning-format', 'deepseek') } else { @('--reasoning', 'off', '--reasoning-format', 'deepseek', '--reasoning-budget', '0') }
$sampArgs = if ($isNemoChonk) { @('--temp', '1.0', '--top-p', '1.0', '--min-p', '0.005') } else { @('--temp', '0.2', '--top-p', '0.9', '--top-k', '20', '--min-p', '0') }
$a = @('-m', "`"$path`"", '--alias', $alias, '--host', '127.0.0.1', '--port', $Port, '--jinja', '-c', $Context) + $reasonArgs + @(
       '--no-context-shift',
       '-ngl', '999', '-fa', 'on', '-sm', 'none', '-b', '2048', '-ub', '512', '-dev', 'Vulkan0', '-t', '16', '-tb', '32',
       '-ctk', $kvType, '-ctv', $kvType, '--parallel', $hbParallel, '--metrics') + $sampArgs
if ($isFlashNext) { $a += @('-lm', 'mmap', '--lazy-mode', 'on') }
if ($Mmproj -and (Test-Path $Mmproj)) {
    $a += @('--mmproj', "`"$Mmproj`"")
    if ($isMuseGlimmer) { $a += @('--image-max-tokens', '4096') }
    elseif ($isQwen4) { $a += @('--image-min-tokens', '1024') }
} else {
    $a += @('--no-mmproj')
}
if ($CacheRamMiB -ge 0) { $a += @('--cache-ram', $CacheRamMiB) }
$serverExe = if ($isNemoChonk -and (Test-Path "$root\vulkan-b13717\llama-server.exe")) { "$root\vulkan-b13717\llama-server.exe" } else { "$root\vulkan\llama-server.exe" }
switch ($Mode) {
    'mtp'     {
        if ($isNemoChonk) {
            $a += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-n-min', '0', '--spec-draft-p-min', '0.0')
        } else {
            $a += @('--spec-type', 'draft-mtp', '--spec-draft-device', 'Vulkan0', '--spec-draft-ngl', 'all', '--spec-draft-type-k', 'f16', '--spec-draft-type-v', 'f16', '--spec-draft-n-max', '4', '--spec-draft-n-min', '0', '--spec-draft-p-min', '0.0', '--spec-draft-mtp-vocab', '32768', '--spec-draft-mtp-pcum', '0.50')
        }
    }
    'ngram'   { $a += @('--spec-type', 'ngram-mod') }
    'dflash'  { $a += @('--spec-type', 'draft-dflash', '--spec-draft-device', 'Vulkan0', '--spec-draft-ngl', 'all', '--spec-draft-n-max', '15', '--spec-draft-n-min', '0') }
    'dflash2' { $a += @('--spec-type', 'draft-dflash2', '--spec-draft-device', 'Vulkan0', '--spec-draft-ngl', 'all', '--spec-draft-n-max', '8', '--spec-draft-n-min', '0') }
}
if ($Draft -and $Mode -in 'mtp', 'dflash', 'dflash2') { $a += @('-md', "`"$Draft`"") }
# What runs on the main port is read by LM Chat and the tray; a second server (the coding pair's planner) gets its own file.
Set-Content $(if ($Port -eq 8083) { 'D:\LocalAI\halobox-running.txt' } else { "D:\LocalAI\halobox-running-$Port.txt" }) "$alias|$Mode" -Encoding ascii
& $serverExe @a
