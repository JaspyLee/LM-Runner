<#
.SYNOPSIS
  Sends one prompt (plus optional files) to the local Qwen llama-server and prints the answer.

.DESCRIPTION
  Talks to the OpenAI-compatible API that start-qwen.ps1 serves on http://127.0.0.1:8080.
  The answer goes to stdout, so it can be piped or captured. Reasoning and speed stats
  go to the host display only, so they never mix into the captured answer.

.EXAMPLE
  .\ask-qwen.ps1 "Explain what this regex does: ^\d{3}-\d{4}$"

.EXAMPLE
  .\ask-qwen.ps1 "Summarize these logs and list any errors" -File .\logs\server.log -Stats

.EXAMPLE
  Get-Content notes.txt -Raw | .\ask-qwen.ps1 "Turn these notes into a bullet list" -NoThink

.EXAMPLE
  $r = .\ask-qwen.ps1 "Classify this ticket: printer offline" -Json   # full result object
#>
[CmdletBinding()]
param(
    # The instruction or question.
    [Parameter(Position = 0, Mandatory = $true)]
    [string]$Prompt,

    # Files to include as context. Each is labelled with its path.
    [string[]]$File = @(),

    # Text piped in (for example Get-Content x -Raw | .\ask-qwen.ps1 "...").
    [Parameter(ValueFromPipeline = $true)]
    [string]$InputText,

    # Optional system prompt.
    [string]$System = '',

    [int]$MaxTokens = 4096,
    [double]$Temperature = 0.6,

    # Turn off Qwen's thinking step for quick, simple tasks (faster, less careful).
    [switch]$NoThink,

    # Show the model's reasoning text after the answer.
    [switch]$ShowReasoning,

    # Show token counts and speed.
    [switch]$Stats,

    # Return the full result as an object instead of printing the answer.
    [switch]$Json,

    [string]$Endpoint = 'http://127.0.0.1:8080',
    [int]$TimeoutSec = 900,

    # Lean cap so the relay stays responsive: about 16K tokens (roughly 10K words)
    # is about 1 minute of prompt processing on the Z13. Larger input is refused
    # unless -AllowLong is given.
    [int]$MaxInputTokens = 16000,
    [switch]$AllowLong
)

begin {
    $piped = New-Object System.Text.StringBuilder
}

process {
    if ($InputText) { [void]$piped.AppendLine($InputText) }
}

end {
    $ErrorActionPreference = 'Stop'
    $Endpoint = $Endpoint.TrimEnd('/') -replace '/v1$', ''

    # 1. Is the server up? Also read the per-request context size.
    try {
        $props = Invoke-RestMethod "$Endpoint/props" -TimeoutSec 10
    } catch {
        Write-Error "Local model server not reachable at $Endpoint. Start it from the LM-Runner tray icon or D:\LocalAI\start-qwen.ps1 first. ($($_.Exception.Message))"
        exit 1
    }
    $nCtx = [int]$props.default_generation_settings.n_ctx
    if (-not $nCtx) { $nCtx = 32768 }

    # 2. Build the user message: piped text, then files, then the prompt last.
    $sb = New-Object System.Text.StringBuilder
    if ($piped.Length -gt 0) {
        [void]$sb.AppendLine('<input>')
        [void]$sb.AppendLine($piped.ToString().TrimEnd())
        [void]$sb.AppendLine('</input>')
        [void]$sb.AppendLine()
    }
    foreach ($f in $File) {
        $path = (Resolve-Path -LiteralPath $f).Path
        $text = [IO.File]::ReadAllText($path, [Text.Encoding]::UTF8)
        [void]$sb.AppendLine("<file path=""$path"">")
        [void]$sb.AppendLine($text.TrimEnd())
        [void]$sb.AppendLine('</file>')
        [void]$sb.AppendLine()
    }
    [void]$sb.Append($Prompt)
    $userText = $sb.ToString()

    # Rough size check: about 3.5 characters per token for English, logs and code
    # (it errs on the high side, so the cap trips a little early rather than late).
    $estTokens = [math]::Ceiling(($userText.Length + $System.Length) / 3.5)
    if ($estTokens -gt $MaxInputTokens -and -not $AllowLong) {
        $mins = [math]::Round($estTokens / 250 / 60, 1)
        Write-Error ("Input is about $estTokens tokens, over the lean cap of $MaxInputTokens " +
            "(it would take about $mins min just to read). Trim or split it, or pass -AllowLong.")
        exit 1
    }
    if ($estTokens + $MaxTokens -gt $nCtx) {
        Write-Warning ("Input is about $estTokens tokens plus up to $MaxTokens for the answer, " +
            "but each request gets about $nCtx. Long input may be rejected or cut off. " +
            "Restart the server with a bigger -Context or fewer parallel slots (-Extra '-np','1').")
    }

    $messages = @()
    if ($System) { $messages += @{ role = 'system'; content = $System } }
    $messages += @{ role = 'user'; content = $userText }

    $body = @{
        messages    = $messages
        max_tokens  = $MaxTokens
        temperature = $Temperature
    }
    if ($NoThink) { $body.chat_template_kwargs = @{ enable_thinking = $false } }
    # Gufo (Flash-Next) rejects requests without the served model name; llama.cpp ignores it.
    $modelId = "$($props.model_alias)"
    if ($modelId) { $body.model = $modelId }

    $headers = @{}
    if ($env:QWEN_API_KEY) { $headers.Authorization = "Bearer $($env:QWEN_API_KEY)" }

    # 3. Send it. Decode the reply as UTF-8 explicitly (Windows PowerShell 5.1 can guess wrong).
    $bytes = [Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Depth 8))
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $resp = Invoke-WebRequest "$Endpoint/v1/chat/completions" -Method Post -UseBasicParsing `
            -ContentType 'application/json; charset=utf-8' -Headers $headers -Body $bytes -TimeoutSec $TimeoutSec
    } catch {
        Write-Error "Request failed: $($_.Exception.Message)"
        exit 1
    }
    $sw.Stop()
    $raw = New-Object IO.StreamReader($resp.RawContentStream, [Text.Encoding]::UTF8)
    $r = $raw.ReadToEnd() | ConvertFrom-Json

    $choice = $r.choices[0]
    $result = [pscustomobject]@{
        Answer       = "$($choice.message.content)".Trim()
        Reasoning    = "$($choice.message.reasoning_content)".Trim()
        FinishReason = $choice.finish_reason
        PromptTokens = $r.usage.prompt_tokens
        OutputTokens = $r.usage.completion_tokens
        PrefillTps   = [math]::Round([double]$r.timings.prompt_per_second, 1)
        GenerateTps  = [math]::Round([double]$r.timings.predicted_per_second, 1)
        Seconds      = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        Model        = $r.model
    }

    if ($Json) { return $result }

    if ($result.FinishReason -eq 'length') {
        Write-Warning "The answer hit the $MaxTokens-token limit and is cut off. Raise -MaxTokens or use -NoThink."
    }
    Write-Output $result.Answer

    if ($ShowReasoning -and $result.Reasoning) {
        Write-Host ''
        Write-Host '--- reasoning ---' -ForegroundColor DarkGray
        Write-Host $result.Reasoning -ForegroundColor DarkGray
    }
    if ($Stats) {
        Write-Host ''
        Write-Host ("[{0} prompt + {1} output tokens | prefill {2} tok/s | generate {3} tok/s | {4} s]" -f `
            $result.PromptTokens, $result.OutputTokens, $result.PrefillTps, $result.GenerateTps, $result.Seconds) -ForegroundColor DarkGray
    }
}
