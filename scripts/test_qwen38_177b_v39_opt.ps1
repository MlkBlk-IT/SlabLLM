$ErrorActionPreference = 'Stop'
$exe = 'D:/llama.cpp/build-slab-clang/bin/llama-server.exe'
$model = 'D:/AI/unsloth/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf'
$log = 'D:/SlabLLM/docs/reports/qwen38_177b_opt_test.log'
if (!(Test-Path -LiteralPath $exe) -or !(Test-Path -LiteralPath $model)) { throw 'Missing binary or model' }
foreach ($listener in @(Get-NetTCPConnection -LocalPort 8099 -State Listen -ErrorAction SilentlyContinue)) {
    $existing = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
    if ($existing.ExecutablePath -ne (Get-Item -LiteralPath $exe).FullName) { throw 'Port 8099 owned by another process' }
    Stop-Process -Id $listener.OwningProcess -Force
}
function Get-HostRamPercent {
    $os = Get-CimInstance Win32_OperatingSystem
    if ($os.TotalVisibleMemorySize -le 0) { throw 'Invalid RAM counter' }
    100.0 * ($os.TotalVisibleMemorySize - $os.FreePhysicalMemory) / $os.TotalVisibleMemorySize
}
$baseline = Get-HostRamPercent
if ($baseline -ge 75) { throw 'RAM ceiling already reached' }
Add-Type -AssemblyName System.Net.Http
$si = [Diagnostics.ProcessStartInfo]::new($exe)
$si.WorkingDirectory = Split-Path $exe
$si.UseShellExecute = $false
$si.CreateNoWindow = $true
$si.RedirectStandardOutput = $true
$si.RedirectStandardError = $true
foreach ($arg in @('--model',$model,'--host','127.0.0.1','--port','8099','--device','none','-ngl','0','--no-op-offload','--slab-moe-mb','-1','--max-sys-ram-pct','75','--lazy-mode','auto','-c','4096','-ctk','q8_0','-ctv','q8_0','-t','4')) { $si.ArgumentList.Add($arg) }
foreach ($key in @('KMP_BLOCKTIME','SLABLLM_XPF','SLABLLM_LOOKAHEAD')) { [void]$si.Environment.Remove($key) }
$p = [Diagnostics.Process]::new()
$p.StartInfo = $si
$http = [Net.Http.HttpClient]::new()
$http.Timeout = [TimeSpan]::FromSeconds(600)
$clock = [Diagnostics.Stopwatch]::StartNew()
$peakRam = $baseline; $peakWs = 0.0; $peakPrivate = 0.0
$ready = $null; $health = $null; $request = $null; $statsTask = $null
$answer = $null; $stats = $null; $verdict = 'FAIL'; $reason = ''; $started = $false
$samples = [Collections.Generic.List[string]]::new()
try {
    [void]$p.Start(); $started = $true
    $stdout = $p.StandardOutput.ReadToEndAsync(); $stderr = $p.StandardError.ReadToEndAsync()
    while ($true) {
        $ram = Get-HostRamPercent
        $peakRam = [math]::Max($peakRam, $ram)
        if ($p.HasExited) { $reason = "Server exited $($p.ExitCode)"; break }
        $p.Refresh()
        $peakWs = [math]::Max($peakWs, $p.WorkingSet64 / 1GB)
        $peakPrivate = [math]::Max($peakPrivate, $p.PrivateMemorySize64 / 1GB)
        $samples.Add(('{0:F1}s RAM={1:F2}% WS={2:F3}GiB' -f $clock.Elapsed.TotalSeconds,$ram,($p.WorkingSet64 / 1GB)))
        if ($ram -ge 75) { $verdict = 'WATCHDOG_ABORT'; $reason = '75% RAM ceiling'; break }
        if ($null -eq $ready) {
            if ($clock.Elapsed.TotalSeconds -ge 180) { $reason = 'Health timeout'; break }
            if ($health -and $health.IsCompleted) {
                try {
                    $res = $health.GetAwaiter().GetResult()
                    if ($res.IsSuccessStatusCode) { $ready = $clock.Elapsed.TotalSeconds }
                    $res.Dispose()
                } catch {}
                $health = $null
            }
            if ($null -eq $ready -and !$health) { $health = $http.GetAsync('http://127.0.0.1:8099/health') }
        }
        if ($null -ne $ready -and !$request) {
            $body = @{ messages = @(@{role='user'; content='In 3 concise bullet points, explain why NVMe I/O overlap matters for CPU-only MoE inference.'}); max_tokens=128; temperature=0.2; stream=$false } | ConvertTo-Json -Depth 5 -Compress
            $content = [Net.Http.StringContent]::new($body,[Text.Encoding]::UTF8,'application/json')
            $request = $http.PostAsync('http://127.0.0.1:8099/v1/chat/completions',$content)
        }
        if ($request -and $request.IsCompleted -and $null -eq $answer) {
            $res = $request.GetAwaiter().GetResult()
            $res.EnsureSuccessStatusCode() | Out-Null
            $answer = $res.Content.ReadAsStringAsync().GetAwaiter().GetResult() | ConvertFrom-Json
            $res.Dispose()
            $statsTask = $http.GetStringAsync('http://127.0.0.1:8099/slab/stats')
        }
        if ($statsTask -and $statsTask.IsCompleted) {
            $stats = $statsTask.GetAwaiter().GetResult() | ConvertFrom-Json
            $verdict = 'COMPLETE'; break
        }
        if ($clock.Elapsed.TotalSeconds -ge 780) { $reason = 'Generation timeout'; break }
        Start-Sleep -Milliseconds 1000
    }
} catch { $reason = $_.Exception.Message } finally {
    if ($started -and !$p.HasExited) { $p.Kill($true); $p.WaitForExit() }
    $raw = if ($started) { $stdout.GetAwaiter().GetResult() + [Environment]::NewLine + $stderr.GetAwaiter().GetResult() } else { '' }
    $http.Dispose()
    if (Test-Path -LiteralPath $log) {
        $bak = "$log.bak.$(Get-Date -Format yyyyMMdd-HHmmss)"
        if (Test-Path -LiteralPath $bak) { throw 'Log backup exists' }
        Copy-Item -LiteralPath $log -Destination $bak
    }
    $result = [pscustomobject]@{ verdict=$verdict; reason=$reason; cold_s=$ready; baseline_ram_pct=$baseline; peak_ram_pct=$peakRam; peak_ws_gib=$peakWs; peak_private_gib=$peakPrivate; answer=$answer; stats=$stats; server_exited=(!$started -or $p.HasExited); port_free=!(Get-NetTCPConnection -LocalPort 8099 -State Listen -ErrorAction SilentlyContinue) }
    $json = $result | ConvertTo-Json -Depth 30
    [IO.File]::WriteAllText($log, $json + [Environment]::NewLine + ($samples -join [Environment]::NewLine) + [Environment]::NewLine + $raw)
    $json
    $p.Dispose()
}
