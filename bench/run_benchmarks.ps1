# AVX512-NVMe-Engine — Phase 3 Reproducible Multi-Model Benchmark Suite (70% PC RAM Ceiling)
# Tests 4 DISTINCT models (2 MoE + 2 Dense) strictly under --max-sys-ram-pct 70 (30% = ~9.4 GB always free!)
# ZERO Windows OS Page Cache bloat (FILE_FLAG_NO_BUFFERING everywhere).
# Protocol: 1 warmup + 5 measured repetitions per mode, median + IQR, peak RAM, PC RAM %, NVMe MB/tok, cache hit %, SMART temp.

$ErrorActionPreference = 'Stop'

$BinCore = 'D:\AVX512-NVMe-Engine\engine_core\bin\avx512-nvme-core.exe'
$OutJson = 'D:\AVX512-NVMe-Engine\profiles\phase3_benchmarks.json'
if (-not (Test-Path $BinCore)) { throw "Missing $BinCore" }

$Moe1 = (Get-ChildItem -Path 'D:\AI' -Recurse -Filter '*Qwen3-Coder-30B-A3B*.gguf' | Select-Object -First 1).FullName
$Moe2 = (Get-ChildItem -Path 'D:\AI' -Recurse -Filter '*MiniCPM5-15B-A2.5B-Q4*.gguf' | Select-Object -First 1).FullName
$Den1 = (Get-ChildItem -Path 'D:\AI' -Recurse -Filter '*Nanbeige4.3-33B*.gguf' | Select-Object -First 1).FullName
$Den2 = (Get-ChildItem -Path 'D:\AI' -Recurse -Filter '*Muse-Glimmer-1.5-30B-INT4-Q4*.gguf' | Where-Object { $_.Name -notmatch 'mmproj' } | Select-Object -First 1).FullName

function Get-SmartNvme {
    try {
        $d = Get-PhysicalDisk | Where-Object { $_.BusType -eq 'NVMe' } | Select-Object -First 1
        if ($null -eq $d) { return $null }
        $r = $d | Get-StorageReliabilityCounter
        return [ordered]@{ friendly_name = $d.FriendlyName; temperature_c = $r.Temperature; wear_pct = $r.Wear }
    } catch { return $null }
}

function Get-SysRamMb {
    $os = Get-CimInstance Win32_OperatingSystem
    return [ordered]@{
        total_mb = [math]::Round($os.TotalVisibleMemorySize / 1024.0, 1)
        free_mb  = [math]::Round($os.FreePhysicalMemory / 1024.0, 1)
        used_pct = [math]::Round((($os.TotalVisibleMemorySize - $os.FreePhysicalMemory) / $os.TotalVisibleMemorySize) * 100.0, 1)
    }
}

function Get-Stats([double[]]$vals) {
    if ($null -eq $vals -or $vals.Count -eq 0) { return [ordered]@{ count = 0; median = $null; iqr = $null; min = $null; max = $null } }
    $s = $vals | Sort-Object
    $n = $s.Count
    function Pct([double[]]$arr, [double]$p) {
        if ($arr.Count -eq 1) { return $arr[0] }
        $idx = $p * ($arr.Count - 1)
        $lo = [int][math]::Floor($idx)
        $hi = [int][math]::Ceiling($idx)
        if ($lo -eq $hi) { return $arr[$lo] }
        return $arr[$lo] + ($idx - $lo) * ($arr[$hi] - $arr[$lo])
    }
    $med = Pct $s 0.50
    $q25 = Pct $s 0.25
    $q75 = Pct $s 0.75
    return [ordered]@{
        count  = $n
        median = [math]::Round($med, 3)
        iqr    = [math]::Round($q75 - $q25, 3)
        min    = [math]::Round($s[0], 3)
        max    = [math]::Round($s[$n - 1], 3)
        raw    = @($vals | ForEach-Object { [math]::Round($_, 3) })
    }
}

function Invoke-CoreRun([string[]]$argList) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & $BinCore @argList 2>$null
    $code = $LASTEXITCODE
    $sw.Stop()
    if ($code -ne 0) { throw "avx512-nvme-core failed (exit $code): $($argList -join ' ')" }
    $jsonLine = ($out | Where-Object { $_ -match '^\{' } | Select-Object -Last 1)
    $obj = $jsonLine | ConvertFrom-Json
    $obj | Add-Member -NotePropertyName 'wall_ms' -NotePropertyValue ([math]::Round($sw.Elapsed.TotalMilliseconds, 1)) -Force
    return $obj
}

function Run-Mode([string]$label, [string[]]$argList, [int]$reps) {
    Write-Host ">>> $label (1 warmup + $reps reps)..."
    $null = Invoke-CoreRun $argList
    $runs = @()
    for ($i = 1; $i -le $reps; $i++) {
        $r = Invoke-CoreRun $argList
        if ($r.kind -eq 'moe') {
            Write-Host ("  rep {0}/{1}: load={2}ms prefill={3} t/s decode={4} t/s hit={5}% nvme={6}MB/t offload={7}% sysRAM={8}% priv={9}MB" -f $i, $reps, $r.load_ms, $r.prefill_tps, $r.decode_tps, $r.decode_hit_pct, $r.nvme_mb_per_decode_tok, $r.nvme_offload_pct, $r.sys_ram_after_pct, $r.private_ram_mb)
        } else {
            Write-Host ("  rep {0}/{1}: load={2}ms pin={3}/{4} prefill={5} t/s decode={6} t/s nvme={7}MB/t spec={8}/{9} offload={10}% sysRAM={11}% priv={12}MB" -f $i, $reps, $r.load_ms, $r.pinned_layers, $r.total_layers, $r.prefill_tps, $r.decode_tps, $r.nvme_mb_per_decode_tok, $r.spec_accepted, $r.spec_proposed, $r.nvme_offload_pct, $r.sys_ram_after_pct, $r.private_ram_mb)
        }
        $runs += $r
    }
    $first = $runs[0]
    $res = [ordered]@{
        label             = $label
        model             = $first.model
        arch              = $first.arch
        kind              = $first.kind
        runs_measured     = $runs.Count
        effective_budget_gb = $first.ram_budget_gb
        nvme_offload_pct  = $first.nvme_offload_pct
        sys_ram_after_pct = Get-Stats @($runs | ForEach-Object { [double]$_.sys_ram_after_pct })
        load_ms           = Get-Stats @($runs | ForEach-Object { [double]$_.load_ms })
        wall_ms           = Get-Stats @($runs | ForEach-Object { [double]$_.wall_ms })
        ttft_ms           = Get-Stats @($runs | ForEach-Object { [double]$_.ttft_ms })
        prefill_tps       = Get-Stats @($runs | ForEach-Object { [double]$_.prefill_tps })
        decode_tps        = Get-Stats @($runs | ForEach-Object { [double]$_.decode_tps })
        nvme_mb_per_tok   = Get-Stats @($runs | ForEach-Object { [double]$_.nvme_mb_per_decode_tok })
        private_ram_mb    = Get-Stats @($runs | ForEach-Object { [double]$_.private_ram_mb })
        peak_ws_mb        = Get-Stats @($runs | ForEach-Object { [double]$_.peak_ws_mb })
        sample_text       = $first.text
    }
    if ($first.kind -eq 'moe') {
        $res['decode_hit_pct']  = Get-Stats @($runs | ForEach-Object { [double]$_.decode_hit_pct })
        $res['prefill_nvme_mb'] = Get-Stats @($runs | ForEach-Object { [double]$_.nvme_mb_total_prefill })
        $res['prefetch_hits']   = $first.prefetch_hits
        $res['ram_slots']       = $first.ram_slots
        $res['total_experts']   = $first.total_experts
    } else {
        $res['pinned_layers']      = $first.pinned_layers
        $res['cold_nvme_layers']   = $first.cold_nvme_layers
        $res['spec_proposed']      = $first.spec_proposed
        $res['spec_accepted']      = $first.spec_accepted
        $res['decode_nvme_sweeps'] = $first.decode_nvme_sweeps
        $res['io_wait_sec_decode'] = Get-Stats @($runs | ForEach-Object { [double]$_.io_wait_sec_decode })
    }
    return $res
}

$REPS = 5
$smartBefore = Get-SmartNvme
$ramBefore   = Get-SysRamMb
$selfTest    = (& $BinCore self-test) | ConvertFrom-Json

Write-Host "=== PHASE 3 MULTI-MODEL BENCHMARK (70% PC RAM CAP) | SMART D: $($smartBefore.temperature_c)C | PC RAM: $($ramBefore.used_pct)% ==="

$PromptMoe1 = 'Write a concise 3-point summary explaining how NVMe caching accelerates Mixture-of-Experts LLM inference on a 32GB CPU laptop.'
$PromptMoe2 = 'The capital of France is Paris. The capital of Canada is'
$PromptDenStd  = 'Answer briefly. The capital of France is Paris. The capital of Canada is'
$PromptDenSpec = 'Repeat this exact line word for word: AVX-512 Studio runs local AI models on Windows with bounded RAM and NVMe streaming. Repeat:'

# MoE #1: Qwen3-Coder-30B-A3B (17.28 GB) — LRU vs Adaptive @ 70% PC cap + Low-RAM 6GB cap
$m_qwen_lru70 = Run-Mode 'MoE #1 Qwen3-30B-A3B (17.28GB) — LRU @ 70% PC RAM cap' @('infer-moe', $Moe1, '--prompt', $PromptMoe1, '--max-tokens', '24', '--ram-budget-gb', '14.0', '--max-sys-ram-pct', '70', '--mode', 'lru', '--threads', '4') $REPS
$m_qwen_adp70 = Run-Mode 'MoE #1 Qwen3-30B-A3B (17.28GB) — Adaptive+Grouped @ 70% PC RAM cap' @('infer-moe', $Moe1, '--prompt', $PromptMoe1, '--max-tokens', '24', '--ram-budget-gb', '14.0', '--max-sys-ram-pct', '70', '--mode', 'adaptive', '--threads', '4') $REPS
$m_qwen_adp6g = Run-Mode 'MoE #1 Qwen3-30B-A3B (17.28GB) — Adaptive @ 6GB Low-RAM NVMe-First' @('infer-moe', $Moe1, '--prompt', $PromptMoe1, '--max-tokens', '24', '--ram-budget-gb', '6.0', '--max-sys-ram-pct', '70', '--mode', 'adaptive', '--threads', '4') $REPS

# MoE #2: MiniCPM5-15B-A2.5B (8.49 GB) — Adaptive @ 4GB NVMe-First vs 70% PC cap
$m_mini_adp4g = Run-Mode 'MoE #2 MiniCPM5-15B-A2.5B (8.49GB) — Adaptive @ 4GB NVMe-First' @('infer-moe', $Moe2, '--raw-prompt', '--prompt', $PromptMoe2, '--max-tokens', '24', '--ram-budget-gb', '4.0', '--max-sys-ram-pct', '70', '--mode', 'adaptive', '--threads', '4') $REPS
$m_mini_adp70 = Run-Mode 'MoE #2 MiniCPM5-15B-A2.5B (8.49GB) — Adaptive @ 70% PC RAM cap' @('infer-moe', $Moe2, '--raw-prompt', '--prompt', $PromptMoe2, '--max-tokens', '24', '--ram-budget-gb', '12.0', '--max-sys-ram-pct', '70', '--mode', 'adaptive', '--threads', '4') $REPS

$smartMid = Get-SmartNvme
Write-Host "=== DENSE MODELS START | SMART D: $($smartMid.temperature_c)C ==="

# Dense #1: Nanbeige4.3-33B (18.67 GB) — Ping-Pong @ 70% PC cap (std + spec_k=4)
$d_nan_std70  = Run-Mode 'Dense #1 Nanbeige-33B (18.67GB) — PingPong @ 70% PC cap (std)' @('infer-dense', $Den1, '--prompt', $PromptDenStd, '--max-tokens', '6', '--ram-budget-gb', '14.0', '--max-sys-ram-pct', '70', '--speculate-k', '0', '--threads', '4') $REPS
$d_nan_spec70 = Run-Mode 'Dense #1 Nanbeige-33B (18.67GB) — PingPong+SpecK4 @ 70% PC cap' @('infer-dense', $Den1, '--prompt', $PromptDenSpec, '--max-tokens', '16', '--ram-budget-gb', '14.0', '--max-sys-ram-pct', '70', '--speculate-k', '4', '--threads', '4') $REPS

# Dense #2: Muse-Glimmer-1.5-30B (14.61 GB) — Ping-Pong @ 70% PC cap (std + spec_k=4)
$d_muse_std70  = Run-Mode 'Dense #2 Muse-Glimmer-30B (14.61GB) — PingPong @ 70% PC cap (std)' @('infer-dense', $Den2, '--prompt', $PromptDenStd, '--max-tokens', '6', '--ram-budget-gb', '14.0', '--max-sys-ram-pct', '70', '--speculate-k', '0', '--threads', '4') $REPS
$d_muse_spec70 = Run-Mode 'Dense #2 Muse-Glimmer-30B (14.61GB) — PingPong+SpecK4 @ 70% PC cap' @('infer-dense', $Den2, '--prompt', $PromptDenSpec, '--max-tokens', '16', '--ram-budget-gb', '14.0', '--max-sys-ram-pct', '70', '--speculate-k', '4', '--threads', '4') $REPS

$smartAfter = Get-SmartNvme
$ramAfter   = Get-SysRamMb

$report = [ordered]@{
    timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
    protocol = [ordered]@{
        warmup_runs     = 1
        measured_reps   = $REPS
        threads         = 4
        max_ctx         = 512
        temperature     = 0.0
        max_sys_ram_pct = 70
        zero_os_cache   = $true
        core_version    = 'avx512-nvme-core v0.5.1 (AVX-512 VNNI)'
        vnni_self_test  = $selfTest
    }
    reference_llama_cpp_baseline_from_task1369 = [ordered]@{
        binary          = 'llama-completion.exe 1.2.0-dev (b13559, -lm mmap, -t 4)'
        model           = 'Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf (17.28 GB)'
        note            = 'Measured once in task-1369; not repeated 5x to avoid saturating Windows RAM to 98%.'
        load_wall_ms    = 32517
        reported_load_ms = 12091.1
        prefill_tps     = 3.23
        decode_tps      = 8.79
        total_wall_ms   = 47237
        observed_sys_ram_pct = 98
    }
    hardware_telemetry = [ordered]@{
        ram_before   = $ramBefore
        ram_after    = $ramAfter
        smart_before = $smartBefore
        smart_mid    = $smartMid
        smart_after  = $smartAfter
    }
    results = [ordered]@{
        moe1_qwen3_30b_lru_70pct      = $m_qwen_lru70
        moe1_qwen3_30b_adaptive_70pct = $m_qwen_adp70
        moe1_qwen3_30b_adaptive_6gb   = $m_qwen_adp6g
        moe2_minicpm5_15b_adaptive_4gb   = $m_mini_adp4g
        moe2_minicpm5_15b_adaptive_70pct = $m_mini_adp70
        dense1_nanbeige_33b_std_70pct    = $d_nan_std70
        dense1_nanbeige_33b_spec4_70pct  = $d_nan_spec70
        dense2_muse_30b_std_70pct        = $d_muse_std70
        dense2_muse_30b_spec4_70pct      = $d_muse_spec70
    }
}

$report | ConvertTo-Json -Depth 10 | Set-Content -Path $OutJson -Encoding UTF8
Write-Host "=== PHASE 3 COMPLETE | SMART D: $($smartAfter.temperature_c)C | PC RAM: $($ramAfter.used_pct)% | Saved: $OutJson ==="
