#Requires -Version 7.0
$ErrorActionPreference = 'Stop'
$exe = 'D:/llama.cpp/build-slab-clang/bin/llama-server.exe'
$modelDir = 'D:/AI/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/UD-Q2_K_XL'
$stem = 'DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL'
$shards = 7
$ctx = 2048
$saveLog = $true
$logPath = 'D:/SlabLLM/docs/reports/deepseek_763b_first_boot.log'
$state = @{ Process = $null; Started = $false; OutTask = $null; ErrTask = $null
    Log = [Text.StringBuilder]::new(); Truncated = $false; PeakRam = 0.0; PeakWS = 0.0 }
$failure = $null
$http = [Net.Http.HttpClient]::new()
$http.Timeout = [TimeSpan]::FromHours(1)

function Clean-Text([string]$text) {
    if ($null -eq $text) { return '' }
    $text = $text -replace '(?i)[a-z]:[\\/](?:Users|Documents and Settings)[\\/][^\\/\s]+', '[REDACTED]'
    $text = $text -replace '(?i)\b(?:sk|hf)_[a-z0-9]{12,}', '[REDACTED]'
    return $text -replace '(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?\S+', '$1[REDACTED]'
}
function Drain-Output {
    foreach ($key in @('OutTask','ErrTask')) {
        for ($i = 0; $i -lt 4096 -and $null -ne $state[$key] -and $state[$key].IsCompleted; $i++) {
            try { $line = $state[$key].GetAwaiter().GetResult() }
            catch { $state[$key] = $null; break }
            if ($null -eq $line) { $state[$key] = $null; break }
            if ($state.Log.Length -lt 4194304) { [void]$state.Log.AppendLine((Clean-Text $line)) }
            else { $state.Truncated = $true }
            if ($key -eq 'OutTask') { $state.OutTask = $state.Process.StandardOutput.ReadLineAsync() }
            else { $state.ErrTask = $state.Process.StandardError.ReadLineAsync() }
        }
    }
}
function Test-PortFree {
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 8099)
    try { $listener.Server.ExclusiveAddressUse = $true; $listener.Start(); return $true }
    catch { return $false }
    finally { $listener.Stop() }
}
function Assert-Guard {
    Drain-Output
    $os = Get-CimInstance Win32_OperatingSystem
    if ($os.TotalVisibleMemorySize -le 0) { throw 'Invalid host RAM counter' }
    $ram = 100.0 * (1.0 - $os.FreePhysicalMemory / $os.TotalVisibleMemorySize)
    $state.PeakRam = [Math]::Max([double]$state.PeakRam, [double]$ram)
    $ws = 0.0
    if ($state.Started) {
        if ($state.Process.HasExited) { throw "Server exited with code $($state.Process.ExitCode)" }
        $state.Process.Refresh()
        $ws = $state.Process.WorkingSet64 / 1GB
        $state.PeakWS = [Math]::Max([double]$state.PeakWS, [double]$ws)
    }
    Write-Host ('{0:u} RAM {1:F2}% WS {2:F3} GiB' -f (Get-Date), $ram, $ws)
    if ($ram -gt 82) { throw 'Host RAM exceeded 82% emergency threshold' }
    if ($ram -ge 75) { throw 'Host RAM reached the 75% live ceiling' }
}
function Wait-GuardedTask($task, [int]$seconds) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while (!$task.IsCompleted) {
        Assert-Guard
        if ($timer.Elapsed.TotalSeconds -gt $seconds) { throw 'Request timed out' }
        Start-Sleep -Milliseconds 1000
    }
    Assert-Guard
    return $task.GetAwaiter().GetResult()
}
function Get-Stats {
    $raw = Wait-GuardedTask ($http.GetStringAsync('http://127.0.0.1:8099/slab/stats')) 15
    $stats = $raw | ConvertFrom-Json
    if (!$stats.enabled -or $stats.registered_tensors -le 0 -or $stats.io_handles -lt 4) {
        throw 'Slab streaming or four-handle pool was not confirmed'
    }
    if ($null -eq $stats.repack_ms -or $null -eq $stats.raw_computes -or
        $stats.repack_ms -ne 0 -or $stats.raw_computes -ne 0) {
        throw 'Repack/raw-compute invariant failed'
    }
    if ($null -eq $stats.ram_cap_pct -or $stats.ram_cap_pct -gt 75) { throw 'RAM cap not confirmed' }
    return $stats
}
function Invoke-Completion([string]$prompt, [int]$tokens, [bool]$ignoreEos) {
    $body = @{ prompt = $prompt; n_predict = $tokens; temperature = 0.2
        stream = $false; cache_prompt = $false; ignore_eos = $ignoreEos } | ConvertTo-Json -Compress
    $content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
    try {
        $response = Wait-GuardedTask ($http.PostAsync('http://127.0.0.1:8099/completion', $content)) 1800
        try {
            [void]$response.EnsureSuccessStatusCode()
            return ((Wait-GuardedTask ($response.Content.ReadAsStringAsync()) 15) | ConvertFrom-Json)
        } finally { $response.Dispose() }
    } finally { $content.Dispose() }
}
function Save-Log {
    if (!$saveLog) { return }
    $dir = Split-Path -Parent $logPath
    if (!(Test-Path -LiteralPath $dir)) { [void][IO.Directory]::CreateDirectory($dir) }
    $text = $state.Log.ToString()
    if ($state.Truncated) { $text += '[server output truncated at 4 MiB]' + [Environment]::NewLine }
    $text += ('Run status: ' + $(if ($failure) { Clean-Text $failure } else { 'complete' })) + [Environment]::NewLine
    foreach ($p in @($logPath, "$logPath.tmp")) {
        if (Test-Path -LiteralPath $p) {
            $bak = "$p.bak.$(Get-Date -Format yyyyMMdd-HHmmss)"
            if (Test-Path -LiteralPath $bak) { throw 'Log backup already exists' }
            Copy-Item -LiteralPath $p -Destination $bak
            if ((Get-FileHash $p).Hash -ne (Get-FileHash $bak).Hash) { throw 'Log backup mismatch' }
        }
    }
    [IO.File]::WriteAllText("$logPath.tmp", $text, [Text.UTF8Encoding]::new($false))
    if ([IO.File]::ReadAllText("$logPath.tmp") -ne $text) { throw 'Log verification failed' }
    [IO.File]::Move("$logPath.tmp", $logPath, $true)
}
try {
    if (Get-Process -Name hf -ErrorAction SilentlyContinue) { throw 'hf.exe is still running. Wait for the download to finish.' }
    if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Server executable missing' }
    for ($i = 1; $i -le $shards; $i++) {
        $path = Join-Path $modelDir ('{0}-{1:D5}-of-{2:D5}.gguf' -f $stem, $i, $shards)
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Incomplete model: shard $i/$shards missing" }
        $f = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
        try {
            $magic = [byte[]]::new(4)
            if ($f.Length -le 4 -or $f.Read($magic, 0, 4) -ne 4 -or [Text.Encoding]::ASCII.GetString($magic) -ne 'GGUF') {
                throw "Invalid GGUF header: shard $i/$shards"
            }
        } finally { $f.Dispose() }
    }
    if (!(Test-PortFree)) { throw 'Port 8099 is occupied' }
    Assert-Guard
    $model = Join-Path $modelDir ('{0}-{1:D5}-of-{2:D5}.gguf' -f $stem, 1, $shards)
    $si = [Diagnostics.ProcessStartInfo]::new($exe)
    $si.WorkingDirectory = Split-Path -Parent $exe
    $si.UseShellExecute = $false
    $si.CreateNoWindow = $true
    $si.RedirectStandardOutput = $true
    $si.RedirectStandardError = $true
    [void]$si.Environment.Remove('KMP_BLOCKTIME')
    [void]$si.Environment.Remove('SLABLLM_IO')
    foreach ($a in @('--model',$model,'--host','127.0.0.1','--port','8099',
        '--device','none','-ngl','0','--no-op-offload','--slab-moe-mb','-1',
        '--max-sys-ram-pct','75','--lazy-mode','auto','-c',"$ctx",'-ctk','q8_0','-ctv','q8_0','-t','4')) {
        $si.ArgumentList.Add($a)
    }
    $state.Process = [Diagnostics.Process]::new()
    $state.Process.StartInfo = $si
    $timer = [Diagnostics.Stopwatch]::StartNew()
    if (!$state.Process.Start()) { throw 'Server failed to start' }
    $state.Started = $true
    $state.OutTask = $state.Process.StandardOutput.ReadLineAsync()
    $state.ErrTask = $state.Process.StandardError.ReadLineAsync()
    while ($true) {
        if ($timer.Elapsed.TotalSeconds -gt 1800) { throw 'Cold load timed out' }
        $task = $http.GetAsync('http://127.0.0.1:8099/health')
        try { $r = Wait-GuardedTask $task 15 }
        catch {
            if ($task.IsFaulted -and !$state.Process.HasExited) { Start-Sleep -Milliseconds 1000; continue }
            throw
        }
        try { if ($r.IsSuccessStatusCode) { break } } finally { $r.Dispose() }
        Start-Sleep -Milliseconds 1000
    }
    Write-Host ('Cold load: {0:F2} s' -f $timer.Elapsed.TotalSeconds)
    [void](Get-Stats)
    $body = @{ model = 'local'; messages = @(@{ role = 'user'; content = 'Explain briefly how an MoE model uses expert caching.' })
        max_tokens = 32; temperature = 0.2; stream = $false } | ConvertTo-Json -Depth 6 -Compress
    $content = [Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
    try {
        $response = Wait-GuardedTask ($http.PostAsync('http://127.0.0.1:8099/v1/chat/completions', $content)) 1800
        try {
            [void]$response.EnsureSuccessStatusCode()
            $result = (Wait-GuardedTask ($response.Content.ReadAsStringAsync()) 15) | ConvertFrom-Json
        } finally { $response.Dispose() }
    } finally { $content.Dispose() }
    $stats = Get-Stats
    $message = $result.choices[0].message
    $lines = @(
        ('Reasoning: ' + [string]$message.reasoning_content)
        ('Content: ' + [string]$message.content)
        ('Timings: ' + ($result.timings | ConvertTo-Json -Depth 6 -Compress))
        ('Usage: ' + ($result.usage | ConvertTo-Json -Depth 6 -Compress))
        ('Slab: ' + ($stats | Select-Object io_handles,ioring_depth,repack_ms,raw_computes,hit_rate_pct,nvme_read_mb,nvme_bw_mb_s | ConvertTo-Json -Compress))
    )
    foreach ($line in $lines) {
        $safe = Clean-Text $line
        Write-Host $safe
        [void]$state.Log.AppendLine($safe)
    }
} catch {
    $failure = Clean-Text $_.Exception.Message
} finally {
    if ($state.Started) {
        try {
            if (!$state.Process.HasExited) { $state.Process.Kill(); [void]$state.Process.WaitForExit(10000) }
            for ($i = 0; $i -lt 20 -and ($state.OutTask -or $state.ErrTask); $i++) {
                Drain-Output
                if ($state.OutTask -or $state.ErrTask) { Start-Sleep -Milliseconds 100 }
            }
            if (!$state.Process.HasExited) { $failure = 'Owned server did not exit' }
            if (!(Test-PortFree)) { $failure = 'Port 8099 remains occupied; no other process was stopped' }
        } catch { $failure = Clean-Text $_.Exception.Message }
    }
    if ($state.Process) { $state.Process.Dispose() }
    $http.Dispose()
    try { Save-Log } catch { $failure = Clean-Text $_.Exception.Message }
    Write-Host ('Peak RAM {0:F2}% | peak WS {1:F3} GiB | port free {2}' -f $state.PeakRam, $state.PeakWS, (Test-PortFree))
}
if ($failure) { Write-Error $failure -ErrorAction Continue; exit 1 }
exit 0

