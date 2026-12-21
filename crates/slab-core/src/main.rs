// SlabLLM Core v1.0.0 — Zero-OS-Cache Direct-I/O NVMe + Bounded-RAM CPU LLM Runtime
// Commands:
//   self-test
//   inspect <model.gguf> [--ram-budget-gb 14.0] [--ctx 4096] [--kv q8_0]
//   bench-cache <model.gguf> [--ram-budget-gb 10.0] [--tokens 32] [--locality medium]
//   infer-moe <moe.gguf> [--prompt "..."] [--max-tokens 32] [--ram-budget-gb 14.0] [--max-sys-ram-pct 70] [--mode lru|adaptive|ram] [--threads 4]
//   infer-dense <dense.gguf> [--prompt "..."] [--max-tokens 16] [--ram-budget-gb 14.0] [--max-sys-ram-pct 70] [--speculate-k 4] [--threads 4]
//   serve <model.gguf> [--host 127.0.0.1] [--port 1236] [--max-sys-ram-pct 70] [--threads 4]

mod async_io;
mod dense_engine;
mod gguf;
mod http_server;
mod moe_engine;
mod nvme_cache;
mod planner;
mod quant;
mod tokenizer;

use dense_engine::run_dense_nvme_inference;
use http_server::{run_http_server, ServeConfig};
use moe_engine::{run_moe_nvme_inference, MoeCacheMode};
use nvme_cache::{generate_routing_trace, run_policy_benchmark, CachePolicy, LocalityProfile};
use planner::{build_placement_plan, load_hardware_spec};
use std::env;
use std::process;
use tokenizer::GgufTokenizer;

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

fn cmd_inspect(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: slab-core inspect <model.gguf> [--ram-budget-gb 14.0] [--ctx 4096] [--kv q8_0] [--profile <path>]");
        process::exit(2);
    }
    let path = &args[0];
    let mut ram_budget_gb = 14.0f64;
    let mut ctx = 4096u32;
    let mut kv = "q8_0".to_string();
    let mut profile_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ram-budget-gb" if i + 1 < args.len() => {
                ram_budget_gb = args[i + 1].parse().unwrap_or(14.0);
                i += 2;
            }
            "--ctx" if i + 1 < args.len() => {
                ctx = args[i + 1].parse().unwrap_or(4096);
                i += 2;
            }
            "--kv" if i + 1 < args.len() => {
                kv = args[i + 1].clone();
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile_path = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    let model = match gguf::parse_gguf_plan(path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERROR parsing GGUF: {e}");
            process::exit(1);
        }
    };
    let hw = load_hardware_spec(profile_path.as_deref());
    let plan = build_placement_plan(&model, &hw, ram_budget_gb, ctx, &kv);

    println!(
        concat!(
            "{{",
            "\"file\":\"{}\",",
            "\"model_name\":\"{}\",",
            "\"architecture\":\"{}\",",
            "\"gguf_version\":{},",
            "\"file_gb\":{:.2},",
            "\"is_moe\":{},",
            "\"block_count\":{},",
            "\"context_length_native\":{},",
            "\"embedding_length\":{},",
            "\"head_count\":{},",
            "\"head_count_kv\":{},",
            "\"expert_count\":{},",
            "\"expert_used_count\":{},",
            "\"expert_shared_count\":{},",
            "\"primary_expert_quant\":\"{}\",",
            "\"tensor_count\":{},",
            "\"dense_tensor_count\":{},",
            "\"routed_tensor_count\":{},",
            "\"plan\":{{",
            "\"storage_mode\":\"{}\",",
            "\"selected_drive\":\"{}\",",
            "\"selected_io_engine\":\"{}\",",
            "\"effective_ssd_mbs\":{:.1},",
            "\"ram_budget_gb\":{:.2},",
            "\"dense_core_mb\":{:.1},",
            "\"kv_cache_mb\":{:.1},",
            "\"runtime_scratch_mb\":{:.1},",
            "\"routed_total_mb\":{:.1},",
            "\"expert_pool_budget_mb\":{:.1},",
            "\"expert_unit_mb\":{:.3},",
            "\"expert_unit_aligned_mb\":{:.3},",
            "\"total_expert_units\":{},",
            "\"ram_expert_slots\":{},",
            "\"ram_expert_coverage_pct\":{:.1},",
            "\"active_mb_per_token\":{:.1},",
            "\"io_ceiling_tok_s\":{{\"hit0\":{:.2},\"hit50\":{:.2},\"hit75\":{:.2},\"hit85\":{:.2}}}",
            "}}",
            "}}"
        ),
        esc(&model.path),
        esc(&model.model_name),
        esc(&model.architecture),
        model.gguf_version,
        model.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        model.is_moe,
        model.block_count,
        model.context_length,
        model.embedding_length,
        model.head_count,
        model.head_count_kv,
        model.expert_count,
        model.expert_used_count,
        model.expert_shared_count,
        esc(&model.primary_expert_ggml_type),
        model.tensor_count,
        model.dense_tensor_count,
        model.routed_tensor_count,
        esc(&plan.storage_mode),
        esc(&plan.selected_drive),
        esc(&plan.selected_io_engine),
        plan.effective_ssd_mbs,
        ram_budget_gb,
        plan.dense_core_mb,
        plan.kv_cache_mb,
        plan.runtime_scratch_mb,
        plan.routed_total_mb,
        plan.expert_pool_budget_mb,
        plan.expert_unit_mb,
        plan.expert_unit_aligned_mb,
        plan.total_expert_units,
        plan.ram_expert_slots,
        plan.ram_expert_coverage_pct,
        plan.active_bytes_per_token_mb,
        plan.io_ceiling_0pct_hit,
        plan.io_ceiling_50pct_hit,
        plan.io_ceiling_75pct_hit,
        plan.io_ceiling_85pct_hit,
    );
}

fn cmd_bench_cache(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: slab-core bench-cache <model.gguf> [--ram-budget-gb 10.0] [--tokens 32] [--locality medium] [--q 8]");
        process::exit(2);
    }
    let path = &args[0];
    let mut ram_budget_gb = 10.0f64;
    let mut tokens = 32usize;
    let mut locality = LocalityProfile::Medium;
    let mut q_depth = 8usize;
    let mut profile_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ram-budget-gb" if i + 1 < args.len() => {
                ram_budget_gb = args[i + 1].parse().unwrap_or(10.0);
                i += 2;
            }
            "--tokens" if i + 1 < args.len() => {
                tokens = args[i + 1].parse().unwrap_or(32);
                i += 2;
            }
            "--locality" if i + 1 < args.len() => {
                locality = LocalityProfile::parse(&args[i + 1]);
                i += 2;
            }
            "--q" if i + 1 < args.len() => {
                q_depth = args[i + 1].parse().unwrap_or(8);
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile_path = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    let model = match gguf::parse_gguf_plan(path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERROR parsing GGUF: {e}");
            process::exit(1);
        }
    };
    if !model.is_moe {
        eprintln!("ERROR: bench-cache requires a Mixture-of-Experts GGUF model (detected dense: {}).", model.architecture);
        process::exit(1);
    }

    let hw = load_hardware_spec(profile_path.as_deref());
    let plan = build_placement_plan(&model, &hw, ram_budget_gb, 4096, "q8_0");
    let trace = generate_routing_trace(
        model.block_count,
        model.expert_count,
        model.expert_used_count,
        tokens,
        locality,
    );

    let policies = [
        CachePolicy::NoCache,
        CachePolicy::Lru,
        CachePolicy::LfuDecay,
        CachePolicy::LayerWeightedPrefetch,
    ];

    let mut results_json = Vec::with_capacity(policies.len());
    for pol in policies {
        eprintln!(
            "[bench-cache] {} | policy={} | slots={}/{} ({:.1}%) | tokens={}",
            model.model_name,
            pol.name(),
            plan.ram_expert_slots,
            plan.total_expert_units,
            plan.ram_expert_coverage_pct,
            tokens
        );
        match run_policy_benchmark(&model, &trace, plan.ram_expert_slots, pol, q_depth) {
            Ok(res) => results_json.push(res.to_json()),
            Err(e) => {
                eprintln!("ERROR policy {}: {e}", pol.name());
                process::exit(1);
            }
        }
    }

    println!(
        concat!(
            "{{",
            "\"model_name\":\"{}\",",
            "\"architecture\":\"{}\",",
            "\"file_gb\":{:.2},",
            "\"ram_budget_gb\":{:.2},",
            "\"dense_core_mb\":{:.1},",
            "\"routed_total_mb\":{:.1},",
            "\"expert_pool_budget_mb\":{:.1},",
            "\"ram_expert_slots\":{},",
            "\"total_expert_units\":{},",
            "\"ram_expert_coverage_pct\":{:.1},",
            "\"trace_kind\":\"synthetic_zipf_temporal_on_real_gguf_bytes\",",
            "\"locality\":\"{}\",",
            "\"q_depth\":{},",
            "\"results\":[{}]",
            "}}"
        ),
        esc(&model.model_name),
        esc(&model.architecture),
        model.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ram_budget_gb,
        plan.dense_core_mb,
        plan.routed_total_mb,
        plan.expert_pool_budget_mb,
        plan.ram_expert_slots,
        plan.total_expert_units,
        plan.ram_expert_coverage_pct,
        locality.label(),
        q_depth,
        results_json.join(","),
    );
}

fn cmd_infer_moe(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: slab-core infer-moe <moe.gguf> [--prompt TEXT] [--raw-prompt] [--max-tokens 24] [--ram-budget-gb 4.0] [--max-sys-ram-pct 70] [--mode adaptive|lru|ram] [--threads 4]");
        process::exit(2);
    }
    let path = &args[0];
    let mut prompt = "Explain in 3 concise bullet points why AVX-512 helps CPU LLM inference.".to_string();
    let mut raw_prompt = false;
    let mut max_tokens = 24usize;
    let mut ram_budget_gb = 4.0f64;
    let mut max_sys_ram_pct = 72.0f64;
    let mut mode = MoeCacheMode::CacheAdaptive;
    let mut threads = 4usize;
    let mut max_ctx = 512usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
            "--raw-prompt" => { raw_prompt = true; i += 1; }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(24); i += 2; }
            "--ram-budget-gb" if i + 1 < args.len() => { ram_budget_gb = args[i + 1].parse().unwrap_or(4.0); i += 2; }
            "--max-sys-ram-pct" if i + 1 < args.len() => { max_sys_ram_pct = args[i + 1].parse().unwrap_or(72.0); i += 2; }
            "--mode" if i + 1 < args.len() => { mode = MoeCacheMode::parse(&args[i + 1]); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--ctx" if i + 1 < args.len() => { max_ctx = args[i + 1].parse().unwrap_or(512); i += 2; }
            _ => i += 1,
        }
    }

    let plan = gguf::parse_gguf_plan(path).unwrap_or_else(|e| { eprintln!("GGUF error: {}", e); process::exit(1); });
    let tok = GgufTokenizer::load_from_gguf(path).unwrap_or_else(|e| { eprintln!("Tokenizer error: {}", e); process::exit(1); });
    eprintln!(
        "[infer-moe] arch={} vocab={} mode={} req_budget={:.1}GB max_sys={:.0}% threads={} vnni={}",
        plan.architecture, tok.vocab.len(), mode.label(), ram_budget_gb, max_sys_ram_pct, threads, quant::has_avx512_vnni()
    );
    let r = run_moe_nvme_inference(&plan, &tok, &prompt, raw_prompt, max_tokens, ram_budget_gb, max_sys_ram_pct, mode, threads, max_ctx)
        .unwrap_or_else(|e| { eprintln!("Inference error: {}", e); process::exit(1); });

    println!(
        concat!(
            "{{",
            "\"engine\":\"slab-core\",",
            "\"kind\":\"moe\",",
            "\"vnni\":{},",
            "\"arch\":\"{}\",",
            "\"model\":\"{}\",",
            "\"mode\":\"{}\",",
            "\"ram_budget_gb\":{:.2},",
            "\"nvme_offload_pct\":{:.1},",
            "\"sys_ram_before_pct\":{:.1},",
            "\"sys_ram_after_pct\":{:.1},",
            "\"threads\":{},",
            "\"load_ms\":{:.1},",
            "\"prompt_tokens\":{},",
            "\"gen_tokens\":{},",
            "\"ttft_ms\":{:.1},",
            "\"prefill_tps\":{:.2},",
            "\"decode_tps\":{:.2},",
            "\"cache_hit_pct\":{:.2},",
            "\"prefill_hit_pct\":{:.2},",
            "\"decode_hit_pct\":{:.2},",
            "\"nvme_mb_per_decode_tok\":{:.2},",
            "\"nvme_mb_total_prefill\":{:.2},",
            "\"prefetch_hits\":{},",
            "\"prefetch_wasted_mb\":{:.2},",
            "\"ram_slots\":{},",
            "\"total_experts\":{},",
            "\"private_ram_mb\":{:.1},",
            "\"peak_ws_mb\":{:.1},",
            "\"text\":\"{}\"",
            "}}"
        ),
        quant::has_avx512_vnni(),
        esc(&r.architecture),
        esc(&plan.model_name),
        r.mode,
        r.effective_ram_budget_gb,
        r.nvme_offload_pct,
        r.sys_ram_before_pct,
        r.sys_ram_after_pct,
        threads,
        r.load_ms,
        r.prompt_tokens,
        r.gen_tokens,
        r.ttft_ms,
        r.prefill_tps,
        r.decode_tps,
        r.cache_hit_pct,
        r.prefill_hit_pct,
        r.decode_hit_pct,
        r.nvme_mb_per_decode_tok,
        r.nvme_mb_total_prefill,
        r.prefetch_hits,
        r.prefetch_wasted_mb,
        r.ram_slots,
        r.total_experts,
        r.private_ram_mb,
        r.peak_ws_mb,
        esc(&r.generated_text),
    );
}

fn cmd_infer_dense(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: slab-core infer-dense <dense.gguf> [--prompt TEXT] [--max-tokens 12] [--ram-budget-gb 4.0] [--max-sys-ram-pct 70] [--teal-sparsity 0.0] [--speculate-k 4] [--threads 4]");
        process::exit(2);
    }
    let path = &args[0];
    let mut prompt = "The capital of France is".to_string();
    let mut max_tokens = 12usize;
    let mut ram_budget_gb = 4.0f64;
    let mut max_sys_ram_pct = 72.0f64;
    let mut teal_sparsity = 0.0f32;
    let mut speculate_k = 0usize;
    let mut threads = 4usize;
    let mut max_ctx = 512usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(12); i += 2; }
            "--ram-budget-gb" if i + 1 < args.len() => { ram_budget_gb = args[i + 1].parse().unwrap_or(4.0); i += 2; }
            "--max-sys-ram-pct" if i + 1 < args.len() => { max_sys_ram_pct = args[i + 1].parse().unwrap_or(72.0); i += 2; }
            "--teal-sparsity" if i + 1 < args.len() => { teal_sparsity = args[i + 1].parse().unwrap_or(0.0); i += 2; }
            "--speculate-k" if i + 1 < args.len() => { speculate_k = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--ctx" if i + 1 < args.len() => { max_ctx = args[i + 1].parse().unwrap_or(512); i += 2; }
            _ => i += 1,
        }
    }

    let plan = gguf::parse_gguf_plan(path).unwrap_or_else(|e| { eprintln!("GGUF error: {}", e); process::exit(1); });
    let tok = GgufTokenizer::load_from_gguf(path).unwrap_or_else(|e| { eprintln!("Tokenizer error: {}", e); process::exit(1); });
    eprintln!(
        "[infer-dense] arch={} vocab={} req_budget={:.1}GB max_sys={:.0}% teal={:.2} spec_k={} threads={} vnni={}",
        plan.architecture, tok.vocab.len(), ram_budget_gb, max_sys_ram_pct, teal_sparsity, speculate_k, threads, quant::has_avx512_vnni()
    );
    let r = run_dense_nvme_inference(&plan, &tok, &prompt, max_tokens, ram_budget_gb, max_sys_ram_pct, teal_sparsity, speculate_k, threads, max_ctx)
        .unwrap_or_else(|e| { eprintln!("Dense inference error: {}", e); process::exit(1); });

    println!(
        concat!(
            "{{",
            "\"engine\":\"slab-core\",",
            "\"kind\":\"dense\",",
            "\"vnni\":{},",
            "\"arch\":\"{}\",",
            "\"model\":\"{}\",",
            "\"ram_budget_gb\":{:.2},",
            "\"nvme_offload_pct\":{:.1},",
            "\"sys_ram_before_pct\":{:.1},",
            "\"sys_ram_after_pct\":{:.1},",
            "\"teal_sparsity\":{:.2},",
            "\"speculate_k\":{},",
            "\"spec_proposed\":{},",
            "\"spec_accepted\":{},",
            "\"decode_nvme_sweeps\":{},",
            "\"threads\":{},",
            "\"load_ms\":{:.1},",
            "\"total_layers\":{},",
            "\"pinned_layers\":{},",
            "\"cold_nvme_layers\":{},",
            "\"prompt_tokens\":{},",
            "\"gen_tokens\":{},",
            "\"ttft_ms\":{:.1},",
            "\"prefill_tps\":{:.2},",
            "\"decode_tps\":{:.2},",
            "\"nvme_mb_per_decode_tok\":{:.2},",
            "\"nvme_mb_total_prefill\":{:.2},",
            "\"io_wait_sec_decode\":{:.3},",
            "\"private_ram_mb\":{:.1},",
            "\"peak_ws_mb\":{:.1},",
            "\"text\":\"{}\"",
            "}}"
        ),
        quant::has_avx512_vnni(),
        esc(&r.architecture),
        esc(&plan.model_name),
        r.effective_ram_budget_gb,
        r.nvme_offload_pct,
        r.sys_ram_before_pct,
        r.sys_ram_after_pct,
        r.teal_sparsity,
        r.speculate_k,
        r.spec_proposed,
        r.spec_accepted,
        r.decode_nvme_sweeps,
        threads,
        r.load_ms,
        r.total_layers,
        r.pinned_layers,
        r.cold_nvme_layers,
        r.prompt_tokens,
        r.gen_tokens,
        r.ttft_ms,
        r.prefill_tps,
        r.decode_tps,
        r.nvme_mb_per_decode_tok,
        r.nvme_mb_total_prefill,
        r.io_wait_sec_decode,
        r.private_ram_mb,
        r.peak_ws_mb,
        esc(&r.generated_text),
    );
}

fn cmd_serve(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: slab-core serve <model.gguf> [--host 127.0.0.1] [--port 1236] [--ram-budget-gb 14.0] [--max-sys-ram-pct 70] [--mode adaptive|lru] [--speculate-k 4] [--threads 4] [--ctx 2048]");
        process::exit(2);
    }
    let path = &args[0];
    let mut cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 1236,
        ram_budget_gb: 14.0,
        max_sys_ram_pct: 70.0,
        mode: MoeCacheMode::CacheAdaptive,
        speculate_k: 4,
        threads: 4,
        max_ctx: 2048,
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => { cfg.host = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { cfg.port = args[i + 1].parse().unwrap_or(1236); i += 2; }
            "--ram-budget-gb" if i + 1 < args.len() => { cfg.ram_budget_gb = args[i + 1].parse().unwrap_or(14.0); i += 2; }
            "--max-sys-ram-pct" if i + 1 < args.len() => { cfg.max_sys_ram_pct = args[i + 1].parse().unwrap_or(70.0); i += 2; }
            "--mode" if i + 1 < args.len() => { cfg.mode = MoeCacheMode::parse(&args[i + 1]); i += 2; }
            "--speculate-k" if i + 1 < args.len() => { cfg.speculate_k = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--threads" if i + 1 < args.len() => { cfg.threads = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--ctx" if i + 1 < args.len() => { cfg.max_ctx = args[i + 1].parse().unwrap_or(2048); i += 2; }
            _ => i += 1,
        }
    }
    let plan = gguf::parse_gguf_plan(path).unwrap_or_else(|e| { eprintln!("GGUF error: {}", e); process::exit(1); });
    let tok = GgufTokenizer::load_from_gguf(path).unwrap_or_else(|e| { eprintln!("Tokenizer error: {}", e); process::exit(1); });
    if let Err(e) = run_http_server(&plan, &tok, &cfg) {
        eprintln!("Server error: {}", e);
        process::exit(1);
    }
}

fn cmd_self_test() {
    match quant::run_vnni_self_test() {
        Ok((rel_q4, rel_q6, vnni)) => {
            println!(
                "{{\"self_test\":\"PASS\",\"engine\":\"slab-core\",\"version\":\"1.0.0\",\"avx512_vnni\":{},\"q4_k_rel_err\":{:.6},\"q6_k_rel_err\":{:.6},\"quants\":[\"F32\",\"F16\",\"BF16\",\"Q4_0\",\"Q5_0\",\"Q8_0\",\"Q4_K\",\"Q5_K\",\"Q6_K\"]}}",
                vnni, rel_q4, rel_q6
            );
        }
        Err(e) => {
            eprintln!("SELF-TEST FAILED: {}", e);
            process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("SlabLLM Core v1.0.0 — Zero-OS-Cache Direct-I/O NVMe + Bounded-RAM LLM Runtime\nSubcommands: self-test | inspect | bench-cache | infer-moe | infer-dense | serve");
        process::exit(2);
    }
    match args[1].as_str() {
        "self-test" => cmd_self_test(),
        "inspect" => cmd_inspect(&args[2..]),
        "bench-cache" => cmd_bench_cache(&args[2..]),
        "infer-moe" => cmd_infer_moe(&args[2..]),
        "infer-dense" => cmd_infer_dense(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        other => {
            eprintln!("Unknown subcommand: {}", other);
            process::exit(2);
        }
    }
}
