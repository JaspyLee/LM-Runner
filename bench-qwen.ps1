# Runs a fixed set of prompts against a llama-server instance and records speed + MTP draft acceptance.
#   .\bench-qwen.ps1 -Port 8080 -Label rocm101
param(
    [int]$Port = 8080,
    [string]$Label = 'run',
    [int]$Runs = 2
)

$base = "http://127.0.0.1:$Port"

# Long synthetic document (~6k tokens) for the prompt-processing test.
$rng = New-Object System.Random 7
$services = 'auth', 'billing', 'search', 'gateway', 'storage', 'mailer', 'scheduler', 'metrics'
$events = 'request completed', 'cache miss', 'retrying upstream call', 'connection reset by peer', 'slow query detected', 'token refreshed', 'queue depth above threshold', 'health check passed'
$lines = foreach ($i in 1..420) {
    "2026-11-15T{0:D2}:{1:D2}:{2:D2}Z [{3}] {4} latency_ms={5} status={6}" -f `
        $rng.Next(0, 24), $rng.Next(0, 60), $rng.Next(0, 60), $services[$rng.Next(0, 8)], $events[$rng.Next(0, 8)], $rng.Next(3, 2500), (200, 200, 200, 404, 500, 503)[$rng.Next(0, 6)]
}
$longDoc = $lines -join "`n"

$tests = @(
    @{ name = 'code';      temp = 0.0; think = $false; max = 400; prompt = 'Write a Python class implementing an LRU cache with get and put in O(1), with type hints and a short usage example.' }
    @{ name = 'explain';   temp = 0.0; think = $false; max = 300; prompt = 'Explain how a B-tree index speeds up database lookups, and when it does not help.' }
    @{ name = 'json';      temp = 0.0; think = $false; max = 250; prompt = 'Return only a JSON array of 8 objects describing fictional planets, each with keys name, radius_km, moons, has_rings.' }
    @{ name = 'story';     temp = 0.7; think = $false; max = 400; prompt = 'Write a short story about a lighthouse keeper who finds a message in a bottle.' }
    @{ name = 'reasoning'; temp = 0.6; think = $true;  max = 500; prompt = 'A farmer has chickens and rabbits: 35 heads and 94 legs in total. How many of each? Then solve the same puzzle for 50 heads and 140 legs.' }
    @{ name = 'long-doc';  temp = 0.0; think = $false; max = 200; prompt = "Here is a service log:`n`n$longDoc`n`nSummarise the three most notable problems in this log." }
)

$rows = foreach ($t in $tests) {
    foreach ($run in 1..$Runs) {
        $body = @{
            model                = 'qwen'
            messages             = @(@{ role = 'user'; content = $t.prompt })
            max_tokens           = $t.max
            temperature          = $t.temp
            seed                 = 42
            cache_prompt         = $false
            chat_template_kwargs = @{ enable_thinking = $t.think }
        } | ConvertTo-Json -Depth 6
        $r = Invoke-RestMethod -Uri "$base/v1/chat/completions" -Method Post -ContentType 'application/json; charset=utf-8' `
            -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 600
        $tm = $r.timings
        [pscustomobject]@{
            label      = $Label
            test       = $t.name
            run        = $run
            temp       = $t.temp
            prompt_n   = $tm.prompt_n
            prompt_tps = [math]::Round($tm.prompt_per_second, 1)
            gen_n      = $tm.predicted_n
            gen_tps    = [math]::Round($tm.predicted_per_second, 1)
            draft_n    = $tm.draft_n
            accepted   = $tm.draft_n_accepted
            accept_pct = if ($tm.draft_n) { [math]::Round(100 * $tm.draft_n_accepted / $tm.draft_n, 0) } else { $null }
            finish     = $r.choices[0].finish_reason
            reply_head = (($r.choices[0].message.content + '') -replace '\s+', ' ').Substring(0, [math]::Min(80, (($r.choices[0].message.content + '') -replace '\s+', ' ').Length))
        }
    }
}

$rows | Export-Csv "D:\LocalAI\logs\bench-$Label.csv" -NoTypeInformation -Encoding utf8
$rows | Format-Table test, run, temp, prompt_n, prompt_tps, gen_n, gen_tps, accept_pct, finish -AutoSize | Out-String -Width 200
