// SlabLLM Native Zero-Dependency Loopback OpenAI-Compatible HTTP Server + Tool-Calling Parser
// Endpoints:
//   GET  /health               -> live engine & system RAM/NVMe telemetry
//   GET  /v1/models            -> OpenAI model list with SlabLLM NVMe offload metadata
//   POST /v1/chat/completions  -> OpenAI chat completions (JSON + SSE stream) with native <tool_call> parsing!
// Security: loopback-only bind by default, strict Host header validation (anti DNS rebinding), body size limit <= 8 MB.

use crate::async_io::get_system_memory;
use crate::dense_engine::run_dense_nvme_inference;
use crate::gguf::GgufModelPlan;
use crate::moe_engine::{run_moe_nvme_inference, MoeCacheMode};
use crate::quant::has_avx512_vnni;
use crate::tokenizer::GgufTokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub ram_budget_gb: f64,
    pub max_sys_ram_pct: f64,
    pub mode: MoeCacheMode,
    pub speculate_k: usize,
    pub threads: usize,
    pub max_ctx: usize,
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Minimal safe JSON string extractor for simple fields (handles escaped quotes/newlines).
fn extract_json_string_after(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let idx = s.find(&pat)?;
    let rest = &s[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after_colon[1..].chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    other => out.push(other),
                }
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn extract_json_usize(s: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{}\"", key);
    let idx = s.find(&pat)?;
    let rest = &s[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn extract_json_bool(s: &str, key: &str) -> bool {
    let pat = format!("\"{}\"", key);
    let Some(idx) = s.find(&pat) else { return false; };
    let rest = &s[idx + pat.len()..];
    let Some(colon) = rest.find(':') else { return false; };
    rest[colon + 1..].trim_start().starts_with("true")
}

/// Extract ordered chat messages & optional OpenAI `tools` JSON block into a clean ChatML prompt!
fn build_prompt_from_openai_body(body: &str, arch: &str) -> (String, bool) {
    let mut sys_parts: Vec<String> = Vec::new();
    let mut turns: Vec<(String, String)> = Vec::new();

    // Check if OpenAI `tools` array is present; inject standard Qwen3/Hermes XML tool-calling contract
    let has_tools = body.contains("\"tools\"") && body.contains("\"function\"");
    if has_tools {
        if let Some(t_idx) = body.find("\"tools\"") {
            if let Some(br_open) = body[t_idx..].find('[') {
                let slice = &body[t_idx + br_open..];
                // Find balanced closing bracket
                let mut depth = 0i32;
                let mut in_str = false;
                let mut esc = false;
                let mut end = slice.len();
                for (i, b) in slice.bytes().enumerate() {
                    if esc { esc = false; continue; }
                    if b == b'\\' && in_str { esc = true; continue; }
                    if b == b'"' { in_str = !in_str; continue; }
                    if !in_str {
                        if b == b'[' { depth += 1; }
                        else if b == b']' {
                            depth -= 1;
                            if depth == 0 { end = i + 1; break; }
                        }
                    }
                }
                let tools_json = &slice[..end];
                sys_parts.push(format!(
                    "You are a helpful AI assistant with access to tools.\n# Tools\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{}\n</tools>\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>",
                    tools_json
                ));
            }
        }
    }

    // Parse messages array sequentially by finding each {"role":..., "content":...}
    if let Some(m_idx) = body.find("\"messages\"") {
        let mut cursor = &body[m_idx..];
        while let Some(r_pos) = cursor.find("\"role\"") {
            let sub = &cursor[r_pos..];
            // Scope search to the current message object (up to next "role" if present)
            let next_r = sub[6..].find("\"role\"").map(|n| n + 6).unwrap_or(sub.len());
            let msg_slice = &sub[..next_r];
            let role = extract_json_string_after(msg_slice, "role").unwrap_or_else(|| "user".into());
            let mut content = extract_json_string_after(msg_slice, "content").unwrap_or_default();
            if role == "assistant" && content.is_empty() && msg_slice.contains("\"tool_calls\"") {
                if let Some(fn_name) = extract_json_string_after(msg_slice, "name") {
                    let fn_args = extract_json_string_after(msg_slice, "arguments").unwrap_or_else(|| "{}".into());
                    content = format!("<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>", fn_name, fn_args);
                }
            }
            if role == "system" {
                sys_parts.push(content);
            } else {
                turns.push((role, content));
            }
            cursor = &sub[6..];
        }
    }

    if turns.is_empty() {
        let fallback = extract_json_string_after(body, "prompt").unwrap_or_else(|| "Hello!".into());
        turns.push(("user".into(), fallback));
    }

    if arch == "qwen3moe" || arch == "minicpm5_moe" {
        let mut prompt = String::new();
        if !sys_parts.is_empty() {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(&sys_parts.join("\n\n"));
            prompt.push_str("<|im_end|>\n");
        }
        for (role, content) in turns {
            if role == "tool" {
                prompt.push_str(&format!("<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n", content));
            } else {
                prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
            }
        }
        prompt.push_str("<|im_start|>assistant\n");
        (prompt, true)
    } else {
        let mut prompt = String::new();
        if !sys_parts.is_empty() {
            prompt.push_str(&sys_parts.join("\n"));
            prompt.push_str("\n\n");
        }
        for (role, content) in turns {
            prompt.push_str(&format!("{}: {}\n", role, content));
        }
        prompt.push_str("assistant:");
        (prompt, true)
    }
}

/// Extract OpenAI `tool_calls` JSON array if model emitted `<tool_call>{...}</tool_call>`!
fn parse_tool_calls(text: &str) -> (String, Vec<(String, String)>) {
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut clean = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let end = after.find("</tool_call>").unwrap_or(after.len());
        let inner = after[..end].trim();
        if let Some(name) = extract_json_string_after(inner, "name") {
            let args_json = if let Some(a_idx) = inner.find("\"arguments\"") {
                if let Some(b_open) = inner[a_idx..].find('{') {
                    let s = &inner[a_idx + b_open..];
                    let mut depth = 0i32;
                    let mut in_str = false;
                    let mut esc = false;
                    let mut b_end = s.len();
                    for (i, b) in s.bytes().enumerate() {
                        if esc { esc = false; continue; }
                        if b == b'\\' && in_str { esc = true; continue; }
                        if b == b'"' { in_str = !in_str; continue; }
                        if !in_str {
                            if b == b'{' { depth += 1; }
                            else if b == b'}' {
                                depth -= 1;
                                if depth == 0 { b_end = i + 1; break; }
                            }
                        }
                    }
                    s[..b_end].to_string()
                } else {
                    "{}".to_string()
                }
            } else {
                "{}".to_string()
            };
            calls.push((name, args_json));
        }
        rest = if end + "</tool_call>".len() <= after.len() {
            &after[end + "</tool_call>".len()..]
        } else {
            ""
        };
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

fn send_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{}",
        status,
        content_type,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn run_http_server(plan: &GgufModelPlan, tok: &GgufTokenizer, cfg: &ServeConfig) -> Result<(), String> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("Bind {} failed: {}", addr, e))?;
    let kind = if plan.is_moe { "moe" } else { "dense" };
    eprintln!(
        "[slab-core serve] Ready on http://{} | model={} ({}, {}) | max_sys_ram_pct={:.0}% | vnni={}",
        addr, plan.model_name, plan.architecture, kind, cfg.max_sys_ram_pct, has_avx512_vnni()
    );

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue; };
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let method = parts[0];
        let path = parts[1];

        let mut content_len = 0usize;
        let mut host_hdr = String::new();
        loop {
            let mut hline = String::new();
            if reader.read_line(&mut hline).is_err() {
                break;
            }
            let tr = hline.trim();
            if tr.is_empty() {
                break;
            }
            if let Some((k, v)) = tr.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                if kl == "content-length" {
                    content_len = v.trim().parse().unwrap_or(0);
                } else if kl == "host" {
                    host_hdr = v.trim().to_ascii_lowercase();
                }
            }
        }

        // Anti DNS-rebinding Host validation
        if !host_hdr.is_empty()
            && !host_hdr.starts_with("127.0.0.1")
            && !host_hdr.starts_with("localhost")
            && !host_hdr.starts_with("[::1]")
        {
            send_http(&mut stream, "403 Forbidden", "application/json", "{\"error\":\"Host header rejected (loopback only)\"}");
            continue;
        }
        if content_len > 8 * 1024 * 1024 {
            send_http(&mut stream, "413 Payload Too Large", "application/json", "{\"error\":\"Body exceeds 8MB limit\"}");
            continue;
        }
        let mut body_bytes = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body_bytes).is_err() {
            send_http(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"Incomplete request body\"}");
            continue;
        }
        let body_str = String::from_utf8_lossy(&body_bytes).into_owned();

        if method == "GET" && (path == "/health" || path == "/api/health") {
            let sys = get_system_memory();
            let payload = format!(
                "{{\"status\":\"ok\",\"engine\":\"slab-core\",\"version\":\"1.1.0\",\"model\":\"{}\",\"arch\":\"{}\",\"kind\":\"{}\",\"max_sys_ram_pct\":{:.0},\"sys_ram_used_pct\":{:.1},\"sys_ram_total_mb\":{:.1},\"avx512_vnni\":{}}}",
                json_esc(&plan.model_name), plan.architecture, kind, cfg.max_sys_ram_pct, sys.used_pct, sys.total_mb, has_avx512_vnni()
            );
            send_http(&mut stream, "200 OK", "application/json", &payload);
            continue;
        }

        if method == "GET" && path == "/v1/models" {
            let payload = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"slab-llm\",\"slab\":{{\"arch\":\"{}\",\"kind\":\"{}\",\"file_gb\":{:.2},\"max_sys_ram_pct\":{:.0},\"direct_io\":true}}}}]}}",
                json_esc(&plan.model_name), now_unix(), plan.architecture, kind,
                plan.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0), cfg.max_sys_ram_pct
            );
            send_http(&mut stream, "200 OK", "application/json", &payload);
            continue;
        }

        if method == "POST" && path == "/v1/chat/completions" {
            let max_tokens = extract_json_usize(&body_str, "max_tokens")
                .or_else(|| extract_json_usize(&body_str, "max_completion_tokens"))
                .unwrap_or(64)
                .clamp(1, 512);
            let want_stream = extract_json_bool(&body_str, "stream");
            let (prompt, raw_prompt) = build_prompt_from_openai_body(&body_str, &plan.architecture);

            let (gen_text, p_tok, g_tok, metrics_json) = if plan.is_moe {
                match run_moe_nvme_inference(
                    plan,
                    tok,
                    &prompt,
                    raw_prompt,
                    max_tokens,
                    cfg.ram_budget_gb,
                    cfg.max_sys_ram_pct,
                    cfg.mode,
                    cfg.threads,
                    cfg.max_ctx,
                ) {
                    Ok(r) => {
                        let m = format!(
                            "{{\"load_ms\":{:.1},\"ttft_ms\":{:.1},\"prefill_tps\":{:.2},\"decode_tps\":{:.2},\"decode_hit_pct\":{:.2},\"nvme_mb_per_tok\":{:.2},\"nvme_offload_pct\":{:.1},\"sys_ram_pct\":{:.1},\"private_ram_mb\":{:.1}}}",
                            r.load_ms, r.ttft_ms, r.prefill_tps, r.decode_tps, r.decode_hit_pct,
                            r.nvme_mb_per_decode_tok, r.nvme_offload_pct, r.sys_ram_after_pct, r.private_ram_mb
                        );
                        (r.generated_text, r.prompt_tokens, r.gen_tokens, m)
                    }
                    Err(e) => {
                        send_http(&mut stream, "500 Internal Server Error", "application/json", &format!("{{\"error\":\"{}\"}}", json_esc(&e)));
                        continue;
                    }
                }
            } else {
                match run_dense_nvme_inference(
                    plan,
                    tok,
                    &prompt,
                    max_tokens,
                    cfg.ram_budget_gb,
                    cfg.max_sys_ram_pct,
                    0.0,
                    cfg.speculate_k,
                    cfg.threads,
                    cfg.max_ctx,
                ) {
                    Ok(r) => {
                        let m = format!(
                            "{{\"load_ms\":{:.1},\"ttft_ms\":{:.1},\"prefill_tps\":{:.2},\"decode_tps\":{:.2},\"nvme_mb_per_tok\":{:.2},\"nvme_offload_pct\":{:.1},\"pinned_layers\":{},\"total_layers\":{},\"spec_accepted\":{},\"sys_ram_pct\":{:.1},\"private_ram_mb\":{:.1}}}",
                            r.load_ms, r.ttft_ms, r.prefill_tps, r.decode_tps,
                            r.nvme_mb_per_decode_tok, r.nvme_offload_pct, r.pinned_layers,
                            r.total_layers, r.spec_accepted, r.sys_ram_after_pct, r.private_ram_mb
                        );
                        (r.generated_text, r.prompt_tokens, r.gen_tokens, m)
                    }
                    Err(e) => {
                        send_http(&mut stream, "500 Internal Server Error", "application/json", &format!("{{\"error\":\"{}\"}}", json_esc(&e)));
                        continue;
                    }
                }
            };

            let (clean_text, tool_calls) = parse_tool_calls(&gen_text);
            eprintln!(
                "[slab-core serve] POST /v1/chat/completions | p_tok={} g_tok={} tool_calls={} metrics={}",
                p_tok, g_tok, tool_calls.len(), metrics_json
            );
            let ts = now_unix();
            let id = format!("chatcmpl-slab-{}", ts);

            if !tool_calls.is_empty() {
                let mut tc_items = Vec::with_capacity(tool_calls.len());
                for (i, (name, args_json)) in tool_calls.iter().enumerate() {
                    tc_items.push(format!(
                        "{{\"id\":\"call_slab_{}_{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                        ts, i, json_esc(name), json_esc(args_json)
                    ));
                }
                let tc_arr = tc_items.join(",");
                if want_stream {
                    let chunk1 = format!(
                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{}]}},\"finish_reason\":\"tool_calls\"}}],\"slab_metrics\":{}}}\n\ndata: [DONE]\n\n",
                        id, ts, json_esc(&plan.model_name), tc_arr, metrics_json
                    );
                    send_http(&mut stream, "200 OK", "text/event-stream", &chunk1);
                } else {
                    let resp = format!(
                        "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{},\"tool_calls\":[{}]}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"slab_metrics\":{}}}",
                        id, ts, json_esc(&plan.model_name),
                        if clean_text.is_empty() { "null".to_string() } else { format!("\"{}\"", json_esc(&clean_text)) },
                        tc_arr, p_tok, g_tok, p_tok + g_tok, metrics_json
                    );
                    send_http(&mut stream, "200 OK", "application/json", &resp);
                }
            } else if want_stream {
                let sse = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\ndata: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"slab_metrics\":{}}}\n\ndata: [DONE]\n\n",
                    id, ts, json_esc(&plan.model_name), json_esc(&clean_text),
                    id, ts, json_esc(&plan.model_name), p_tok, g_tok, p_tok + g_tok, metrics_json
                );
                send_http(&mut stream, "200 OK", "text/event-stream", &sse);
            } else {
                let resp = format!(
                    "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"slab_metrics\":{}}}",
                    id, ts, json_esc(&plan.model_name), json_esc(&clean_text),
                    p_tok, g_tok, p_tok + g_tok, metrics_json
                );
                send_http(&mut stream, "200 OK", "application/json", &resp);
            }
            continue;
        }

        send_http(&mut stream, "404 Not Found", "application/json", "{\"error\":\"Endpoint not found\"}");
    }
    Ok(())
}
