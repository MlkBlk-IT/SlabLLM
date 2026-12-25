$ErrorActionPreference = 'Stop'
$exe = 'D:/llama.cpp/build-slab-clang/bin/llama-server.exe'
$model = 'D:/AI/unsloth/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf'
$log = 'D:/SlabLLM/docs/reports/qwen38_177b_megatest_2026-12-24.log'
$jsonPath = 'D:/SlabLLM/docs/reports/qwen38_177b_megatest_2026-12-24.json'
foreach ($path in @($log,$jsonPath)) {
    if (Test-Path -LiteralPath $path) {
        $backup = "$path.bak.$(Get-Date -Format yyyyMMdd-HHmmss)"
        if (Test-Path -LiteralPath $backup) { throw 'Backup exists' }
        Copy-Item -LiteralPath $path -Destination $backup
    }
}
foreach ($listener in @(Get-NetTCPConnection -LocalPort 8099 -State Listen -ErrorAction SilentlyContinue)) {
    $old = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
    if ($old.ExecutablePath -ne (Get-Item -LiteralPath $exe).FullName) { throw 'Port owned by another process' }
    Stop-Process -Id $listener.OwningProcess -Force
}
function Get-RamPercent {
    $os = Get-CimInstance Win32_OperatingSystem
    if ($os.TotalVisibleMemorySize -le 0) { throw 'Invalid RAM counter' }
    100.0 * ($os.TotalVisibleMemorySize - $os.FreePhysicalMemory) / $os.TotalVisibleMemorySize
}
Add-Type -AssemblyName System.Net.Http
$si = [Diagnostics.ProcessStartInfo]::new($exe)
$si.WorkingDirectory = Split-Path $exe
$si.UseShellExecute = $false
$si.CreateNoWindow = $true
$si.RedirectStandardOutput = $true
$si.RedirectStandardError = $true
foreach ($arg in @('--model',$model,'--host','127.0.0.1','--port','8099','--device','none','-ngl','0','--no-op-offload','--slab-moe-mb','-1','--max-sys-ram-pct','75','--lazy-mode','auto','-c','4096','-ctk','q8_0','-ctv','q8_0','-t','4')) { $si.ArgumentList.Add($arg) }
foreach ($key in @('KMP_BLOCKTIME','SLABLLM_XPF','SLABLLM_LOOKAHEAD')) { [void]$si.Environment.Remove($key) }
$proc = [Diagnostics.Process]::new()
$proc.StartInfo = $si
$http = [Net.Http.HttpClient]::new()
$http.Timeout = [TimeSpan]::FromSeconds(1200)
$clock = [Diagnostics.Stopwatch]::StartNew()
$baseline = Get-RamPercent
if ($baseline -ge 75) { throw 'RAM ceiling already reached' }
$script:peakRam = $baseline
$script:peakWs = 0.0
$script:nextSample = 0.0
$script:runRam = $baseline
$script:runWs = 0.0
$samples = [Collections.Generic.List[string]]::new()
$raw = [Collections.Generic.List[string]]::new()
$runs = [Collections.Generic.List[object]]::new()
function Update-Watchdog {
    if ($proc.HasExited) { throw "Server exited $($proc.ExitCode)" }
    if ($clock.Elapsed.TotalSeconds -lt $script:nextSample) { return }
    $ram = Get-RamPercent
    $proc.Refresh()
    $ws = $proc.WorkingSet64 / 1GB
    $script:peakRam = [math]::Max($script:peakRam,$ram)
    $script:peakWs = [math]::Max($script:peakWs,$ws)
    $script:runRam = [math]::Max($script:runRam,$ram)
    $script:runWs = [math]::Max($script:runWs,$ws)
    $samples.Add(('{0:F1}s RAM={1:F2}% WS={2:F3}GiB' -f $clock.Elapsed.TotalSeconds,$ram,$ws))
    $script:nextSample = $clock.Elapsed.TotalSeconds + 1
    if ($ram -ge 75) { throw "WATCHDOG_ABORT RAM=$ram%" }
}
function Wait-LocalTask($task) {
    while (!$task.IsCompleted) { Update-Watchdog; Start-Sleep -Milliseconds 100 }
    Update-Watchdog
    $task.GetAwaiter().GetResult()
}
function Get-Stats {
    $str = Wait-LocalTask ($http.GetStringAsync('http://127.0.0.1:8099/slab/stats'))
    $str | ConvertFrom-Json
}
$prompts = @(
    @{ n=128; thinking=$true; text='Reply in one short sentence: what is a Mixture-of-Experts neural network?' },
    @{ n=128; thinking=$false; text='List 3 key advantages of NVMe expert streaming for local MoE inference in 3 crisp bullets.' },
    @{ n=256; thinking=$false; text='Explain how RAM cache hit rate and cross-layer prefetching reduce NVMe I/O wait in a 512-expert MoE model.' },
    @{ n=512; thinking=$false; text='Write a concise technical engineering note covering memory hierarchy, page-cache thrashing on Windows, and lock-free expert eviction for CPU-only 177B inference.' },
    @{ n=512; thinking=$true; text='In 3 concise bullet points, explain why NVMe I/O overlap matters for CPU-only MoE inference.' }
)
$started = $false
$cold = $null
$verdict = 'FAIL'
$reason = ''
try {
    [void]$proc.Start(); $started = $true
    $stdout = $proc.StandardOutput.ReadToEndAsync()
    $stderr = $proc.StandardError.ReadToEndAsync()
    while ($null -eq $cold) {
        Update-Watchdog
        if ($clock.Elapsed.TotalSeconds -gt 180) { throw 'Health timeout' }
        try {
            $health = Wait-LocalTask ($http.GetAsync('http://127.0.0.1:8099/health'))
            if ($health.IsSuccessStatusCode) { $cold = $clock.Elapsed.TotalSeconds }
            $health.Dispose()
        } catch { if ($_.Exception.Message -match 'WATCHDOG_ABORT|Server exited') { throw } }
        if ($null -eq $cold) { Start-Sleep -Milliseconds 500 }
    }
    $previous = Get-Stats
    $index = 0
    foreach ($prompt in $prompts) {
        $index++
        $script:runRam = 0.0; $script:runWs = 0.0
        $body = @{ messages=@(@{role='user';content=$prompt.text}); max_tokens=$prompt.n; temperature=0.2; stream=$true; stream_options=@{include_usage=$true}; chat_template_kwargs=@{enable_thinking=$prompt.thinking} } | ConvertTo-Json -Depth 6 -Compress
        $req = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Post,'http://127.0.0.1:8099/v1/chat/completions')
        $req.Content = [Net.Http.StringContent]::new($body,[Text.Encoding]::UTF8,'application/json')
        $timer = [Diagnostics.Stopwatch]::StartNew()
        $response = Wait-LocalTask ($http.SendAsync($req,[Net.Http.HttpCompletionOption]::ResponseHeadersRead))
        $response.EnsureSuccessStatusCode() | Out-Null
        $reader = [IO.StreamReader]::new($response.Content.ReadAsStream())
        $content = ''; $reasoning = ''; $ttft = $null; $timings = $null; $usage = $null
        try {
            while ($true) {
                $line = Wait-LocalTask ($reader.ReadLineAsync())
                if ($null -eq $line) { break }
                if (!$line.StartsWith('data: ')) { continue }
                $raw.Add("run=$index $line")
                $payload = $line.Substring(6)
                if ($payload -eq '[DONE]') { break }
                $chunk = $payload | ConvertFrom-Json
                if ($chunk.timings) { $timings = $chunk.timings }
                if ($chunk.usage) { $usage = $chunk.usage }
                foreach ($choice in $chunk.choices) {
                    $delta = $choice.delta
                    if (($delta.content -or $delta.reasoning_content) -and $null -eq $ttft) { $ttft = $timer.Elapsed.TotalMilliseconds }
                    if ($delta.content) { $content += $delta.content }
                    if ($delta.reasoning_content) { $reasoning += $delta.reasoning_content }
                }
            }
        } finally { $reader.Dispose(); $response.Dispose(); $req.Dispose() }
        $timer.Stop()
        $current = Get-Stats
        $difference = @{}
        foreach ($name in @('cache_hits','cache_misses','total_evictions','nvme_read_mb','nvme_read_ms','ram_trims','xpf_submitted','lookahead_submitted','io_wait_ms','moe_op_ms','repack_ms','raw_computes')) {
            if ($null -ne $current.$name -and $null -ne $previous.$name) { $difference[$name] = [double]$current.$name - [double]$previous.$name }
        }
        $hits = $difference.cache_hits; $misses = $difference.cache_misses
        $hitPct = if (($hits+$misses) -gt 0) { 100.0*$hits/($hits+$misses) } else { $null }
        $runs.Add([pscustomobject]@{run=$index; cold_s=if ($index -eq 1) {$cold} else {$null}; wall_s=$timer.Elapsed.TotalSeconds; ttft_ms=$ttft; pp=$timings.prompt_per_second; tg=$timings.predicted_per_second; peak_ram_pct=$script:runRam; peak_ws_gib=$script:runWs; hit_rate_pct=$hitPct; parked_slots=$current.parked_slots; nvme_bw_mb_s=$current.nvme_bw_mb_s; stats_delta=$difference; stats=$current; usage=$usage; reasoning_content=$reasoning; content=$content})
        $previous = $current
    }
    $verdict = 'COMPLETE'
} catch { $reason = $_.Exception.Message }
finally {
    if ($started -and !$proc.HasExited) { $proc.Kill($true); $proc.WaitForExit() }
    $serverLog = if ($started) { $stdout.GetAwaiter().GetResult() + [Environment]::NewLine + $stderr.GetAwaiter().GetResult() } else { '' }
    $result = [pscustomobject]@{verdict=$verdict; reason=$reason; cold_s=$cold; baseline_ram_pct=$baseline; peak_ram_pct=$script:peakRam; peak_ws_gib=$script:peakWs; runs=$runs; server_exited=(!$started -or $proc.HasExited); port_free=!(Get-NetTCPConnection -LocalPort 8099 -State Listen -ErrorAction SilentlyContinue)}
    $json = $result | ConvertTo-Json -Depth 30
    $json = $json -replace '(?i)C:[\\/]+Users[\\/]+Tech','[REDACTED]'
    $text = ($raw -join [Environment]::NewLine) + [Environment]::NewLine + ($samples -join [Environment]::NewLine) + [Environment]::NewLine + $serverLog
    $text = $text -replace '(?i)C:[\\/]+Users[\\/]+Tech','[REDACTED]'
    [IO.File]::WriteAllText($jsonPath,$json)
    [IO.File]::WriteAllText($log,$text)
    $http.Dispose(); $proc.Dispose()
    [pscustomobject]@{verdict=$verdict;reason=$reason;cold_s=$cold;peak_ram_pct=$script:peakRam;peak_ws_gib=$script:peakWs;runs_completed=$runs.Count;json=$jsonPath;log=$log;server_exited=$result.server_exited;port_free=$result.port_free} | ConvertTo-Json -Compress
}
