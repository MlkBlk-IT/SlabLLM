// Real End-to-End Unified DENSE Native AVX-512 VNNI + Low-RAM NVMe-First Ping-Pong Engine
// Supports BOTH:
//   - Llama Dense (`llama`: Nanbeige4.3-33B 18.67 GB, 52L)
//   - Muse-Glimmer Dense (`muse-glimmer`: Muse-Glimmer-1.5-30B 14.61 GB, 52L, QK-norm, attn_gate, post-norms, SWA-RoPE, softcap)
// ZERO Windows OS Page Cache: ALL pinned weights, output, token_embd rows & cold Ping-Pong layers use FILE_FLAG_NO_BUFFERING!
// Live System-RAM Guard (GlobalMemoryStatusEx) + Lossless Prompt-Lookup Multi-Token NVMe Verification!

use crate::async_io::{
    clamp_engine_budget_gb, get_process_memory, get_system_memory, AlignedSlab, DirectAsyncReader,
    ReadRequest,
};
use crate::gguf::{FileSlice, GgufModelPlan, TensorInfo};
use crate::quant::{
    bytes_to_f32_vec, dequant_row, matvec, matvec_active_rows, matvec_batch, matvec_sparse_inputs,
    rmsnorm, rmsnorm_inplace, rope_norm_inplace, row_stride_bytes, silu, softmax_inplace,
};
use crate::tokenizer::GgufTokenizer;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

fn rmsnorm_unit(x: &mut [f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0f32 / ((ss / (n as f32)) + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

struct DenseLayerMeta {
    attn_norm: Vec<f32>,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    attn_post_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_post_norm: Option<Vec<f32>>,
    q_slice: FileSlice,
    q_type: u32,
    k_slice: FileSlice,
    k_type: u32,
    v_slice: FileSlice,
    v_type: u32,
    attn_gate_slice: Option<(FileSlice, u32)>,
    o_slice: FileSlice,
    o_type: u32,
    gate_slice: FileSlice,
    gate_type: u32,
    up_slice: FileSlice,
    up_type: u32,
    down_slice: FileSlice,
    down_type: u32,
}

struct PinnedDenseLayer {
    q: Vec<u8>,
    k: Vec<u8>,
    v: Vec<u8>,
    attn_gate: Option<Vec<u8>>,
    o: Vec<u8>,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

struct ColdLayerLayout {
    q_off: usize,
    k_off: usize,
    v_off: usize,
    attn_gate_off: Option<usize>,
    o_off: usize,
    gate_off: usize,
    up_off: usize,
    down_off: usize,
    total_aligned: usize,
}

impl DenseLayerMeta {
    fn cold_layout(&self) -> ColdLayerLayout {
        let q_off = 0usize;
        let k_off = q_off + self.q_slice.aligned_len as usize;
        let v_off = k_off + self.k_slice.aligned_len as usize;
        let mut cursor = v_off + self.v_slice.aligned_len as usize;
        let attn_gate_off = if let Some((ref sl, _)) = self.attn_gate_slice {
            let off = cursor;
            cursor += sl.aligned_len as usize;
            Some(off)
        } else {
            None
        };
        let o_off = cursor;
        let gate_off = o_off + self.o_slice.aligned_len as usize;
        let up_off = gate_off + self.gate_slice.aligned_len as usize;
        let down_off = up_off + self.up_slice.aligned_len as usize;
        let total_aligned = down_off + self.down_slice.aligned_len as usize;
        ColdLayerLayout {
            q_off,
            k_off,
            v_off,
            attn_gate_off,
            o_off,
            gate_off,
            up_off,
            down_off,
            total_aligned,
        }
    }

    fn build_cold_reqs(&self, base_ptr: *mut u8) -> (ColdLayerLayout, Vec<ReadRequest>) {
        let lay = self.cold_layout();
        let mut reqs = Vec::with_capacity(8);
        let push = |reqs: &mut Vec<ReadRequest>, sl: &FileSlice, off: usize| {
            reqs.push(ReadRequest {
                aligned_offset: sl.aligned_offset,
                aligned_len: sl.aligned_len as usize,
                dst_ptr: unsafe { base_ptr.add(off) },
            });
        };
        push(&mut reqs, &self.q_slice, lay.q_off);
        push(&mut reqs, &self.k_slice, lay.k_off);
        push(&mut reqs, &self.v_slice, lay.v_off);
        if let (Some((ref sl, _)), Some(off)) = (&self.attn_gate_slice, lay.attn_gate_off) {
            push(&mut reqs, sl, off);
        }
        push(&mut reqs, &self.o_slice, lay.o_off);
        push(&mut reqs, &self.gate_slice, lay.gate_off);
        push(&mut reqs, &self.up_slice, lay.up_off);
        push(&mut reqs, &self.down_slice, lay.down_off);
        (lay, reqs)
    }

    unsafe fn slice_from<'a>(base: *const u8, off: usize, sl: &FileSlice) -> &'a [u8] {
        core::slice::from_raw_parts(base.add(off + sl.head_pad), sl.size_bytes as usize)
    }
}

fn apply_teal_mask(g: &mut [f32], sparsity: f32) -> (Vec<bool>, usize) {
    let n = g.len();
    if sparsity <= 0.01 {
        return (vec![true; n], n);
    }
    let mut mags: Vec<f32> = g.iter().map(|v| v.abs()).collect();
    let cut_idx = ((n as f32) * sparsity.clamp(0.0, 0.80)) as usize;
    let (_, nth, _) = mags.select_nth_unstable_by(cut_idx.min(n - 1), |a, b| a.partial_cmp(b).unwrap());
    let thresh = *nth;
    let mut active = vec![false; n];
    let mut kept = 0usize;
    for i in 0..n {
        if g[i].abs() > thresh {
            active[i] = true;
            kept += 1;
        } else {
            g[i] = 0.0;
        }
    }
    (active, kept)
}

fn propose_ngram_draft(history: &[u32], max_k: usize) -> Vec<u32> {
    if max_k == 0 || history.len() < 3 {
        return Vec::new();
    }
    let n = history.len();
    for gram in (2..=4usize).rev() {
        if n <= gram {
            continue;
        }
        let needle = &history[n - gram..n];
        for start in (0..(n - gram)).rev() {
            if &history[start..start + gram] == needle {
                let avail = (n - (start + gram)).min(max_k);
                if avail > 0 {
                    return history[start + gram..start + gram + avail].to_vec();
                }
            }
        }
    }
    Vec::new()
}

pub struct DenseInferenceReport {
    pub architecture: String,
    pub effective_ram_budget_gb: f64,
    pub nvme_offload_pct: f64,
    pub sys_ram_before_pct: f64,
    pub sys_ram_after_pct: f64,
    pub load_ms: f64,
    pub total_layers: usize,
    pub pinned_layers: usize,
    pub cold_nvme_layers: usize,
    pub teal_sparsity: f32,
    pub speculate_k: usize,
    pub spec_proposed: usize,
    pub spec_accepted: usize,
    pub decode_nvme_sweeps: usize,
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub nvme_mb_per_decode_tok: f64,
    pub nvme_mb_total_prefill: f64,
    pub io_wait_sec_decode: f64,
    pub private_ram_mb: f64,
    pub peak_ws_mb: f64,
    pub generated_text: String,
}

pub fn run_dense_nvme_inference(
    plan: &GgufModelPlan,
    tok: &GgufTokenizer,
    prompt: &str,
    max_gen: usize,
    requested_ram_budget_gb: f64,
    max_sys_ram_pct: f64,
    teal_sparsity: f32,
    speculate_k: usize,
    threads: usize,
    max_ctx: usize,
) -> Result<DenseInferenceReport, String> {
    let t_load0 = Instant::now();
    let is_muse = plan.architecture == "muse-glimmer";
    let d_model = plan.embedding_length as usize;
    let n_layers = plan.block_count as usize;
    let n_head = plan.head_count as usize;
    let n_head_kv = plan.head_count_kv as usize;
    let head_dim = plan.key_length as usize;
    let d_ff = plan.ffn_length as usize;
    let eps = plan.rms_eps;
    let post_norm_eps = 1e-8f32;
    let freq_base = plan.rope_freq_base;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;

    // Live system-RAM guard: NEVER let engine push PC RAM near 98%!
    let (ram_budget_gb, sys_before) = clamp_engine_budget_gb(requested_ram_budget_gb, max_sys_ram_pct, 2.0);

    // ZERO Windows OS Page Cache: read ALL pinned weights & token_embd rows via Direct-I/O!
    let mut loader = DirectAsyncReader::open(&plan.path, 4)?;
    let mut staging = AlignedSlab::alloc(16 * 1024 * 1024)?;

    let get_t = |name: &str| -> Result<&TensorInfo, String> {
        plan.tensors
            .get(name)
            .ok_or_else(|| format!("Missing dense tensor {}", name))
    };
    let read_t = |ldr: &mut DirectAsyncReader, stg: &mut AlignedSlab, t: &TensorInfo| -> Result<Vec<u8>, String> {
        ldr.read_unbuffered_vec(t.abs_offset, t.size_bytes as usize, stg)
    };

    let t_embd = get_t("token_embd.weight")?;
    let vocab_size = t_embd.dims[1] as usize;
    let embd_abs_offset = t_embd.abs_offset;
    let embd_type = t_embd.ggml_type;
    let embd_stride = row_stride_bytes(d_model, embd_type);
    let mut embd_row_scratch = vec![0u8; embd_stride];
    let mut embd_staging = AlignedSlab::alloc(64 * 1024)?;

    let out_norm = bytes_to_f32_vec(&read_t(&mut loader, &mut staging, get_t("output_norm.weight")?)?);
    let t_out = get_t("output.weight")?;
    let out_bytes = read_t(&mut loader, &mut staging, t_out)?;
    let out_type = t_out.ggml_type;

    let mut layer_metas: Vec<DenseLayerMeta> = Vec::with_capacity(n_layers);
    let mut max_cold_aligned = 0usize;
    let mut single_layer_bytes = 0u64;
    for l in 0..n_layers {
        let tn = |s: &str| format!("blk.{}.{}", l, s);
        let tq = get_t(&tn("attn_q.weight"))?;
        let tk = get_t(&tn("attn_k.weight"))?;
        let tv = get_t(&tn("attn_v.weight"))?;
        let to = get_t(&tn("attn_output.weight"))?;
        let tg = get_t(&tn("ffn_gate.weight"))?;
        let tu = get_t(&tn("ffn_up.weight"))?;
        let td = get_t(&tn("ffn_down.weight"))?;
        let t_ag = plan.tensors.get(&tn("attn_gate.weight"));

        let attn_q_norm = match plan.tensors.get(&tn("attn_q_norm.weight")) {
            Some(t) => Some(bytes_to_f32_vec(&read_t(&mut loader, &mut staging, t)?)),
            None => None,
        };
        let attn_k_norm = match plan.tensors.get(&tn("attn_k_norm.weight")) {
            Some(t) => Some(bytes_to_f32_vec(&read_t(&mut loader, &mut staging, t)?)),
            None => None,
        };
        let attn_post_norm = match plan.tensors.get(&tn("post_attention_norm.weight")) {
            Some(t) => Some(bytes_to_f32_vec(&read_t(&mut loader, &mut staging, t)?)),
            None => None,
        };
        let ffn_post_norm = match plan.tensors.get(&tn("post_ffw_norm.weight")) {
            Some(t) => Some(bytes_to_f32_vec(&read_t(&mut loader, &mut staging, t)?)),
            None => None,
        };

        let lm = DenseLayerMeta {
            attn_norm: bytes_to_f32_vec(&read_t(&mut loader, &mut staging, get_t(&tn("attn_norm.weight"))?)?),
            attn_q_norm,
            attn_k_norm,
            attn_post_norm,
            ffn_norm: bytes_to_f32_vec(&read_t(&mut loader, &mut staging, get_t(&tn("ffn_norm.weight"))?)?),
            ffn_post_norm,
            q_slice: FileSlice::new(tq.abs_offset, tq.size_bytes),
            q_type: tq.ggml_type,
            k_slice: FileSlice::new(tk.abs_offset, tk.size_bytes),
            k_type: tk.ggml_type,
            v_slice: FileSlice::new(tv.abs_offset, tv.size_bytes),
            v_type: tv.ggml_type,
            attn_gate_slice: t_ag.map(|t| (FileSlice::new(t.abs_offset, t.size_bytes), t.ggml_type)),
            o_slice: FileSlice::new(to.abs_offset, to.size_bytes),
            o_type: to.ggml_type,
            gate_slice: FileSlice::new(tg.abs_offset, tg.size_bytes),
            gate_type: tg.ggml_type,
            up_slice: FileSlice::new(tu.abs_offset, tu.size_bytes),
            up_type: tu.ggml_type,
            down_slice: FileSlice::new(td.abs_offset, td.size_bytes),
            down_type: td.ggml_type,
        };
        max_cold_aligned = max_cold_aligned.max(lm.cold_layout().total_aligned);
        single_layer_bytes = tq.size_bytes
            + tk.size_bytes
            + tv.size_bytes
            + t_ag.map(|t| t.size_bytes).unwrap_or(0)
            + to.size_bytes
            + tg.size_bytes
            + tu.size_bytes
            + td.size_bytes;
        layer_metas.push(lm);
    }

    let fixed_mb = (out_bytes.len()) as f64 / (1024.0 * 1024.0)
        + (2 * n_layers * max_ctx * kv_dim * 4) as f64 / (1024.0 * 1024.0)
        + 180.0;
    let pingpong_mb = (2 * max_cold_aligned) as f64 / (1024.0 * 1024.0);
    let layer_mb = (single_layer_bytes as f64 / (1024.0 * 1024.0)).max(1.0);
    let budget_mb = ram_budget_gb * 1024.0;

    let pinned_layers = if fixed_mb + (n_layers as f64) * layer_mb <= budget_mb {
        n_layers
    } else {
        let avail_for_pin = (budget_mb - fixed_mb - pingpong_mb).max(0.0);
        ((avail_for_pin / layer_mb).floor() as usize).min(n_layers)
    };
    let cold_layers = n_layers - pinned_layers;

    let mut pinned: Vec<PinnedDenseLayer> = Vec::with_capacity(pinned_layers);
    for l in 0..pinned_layers {
        let tn = |s: &str| format!("blk.{}.{}", l, s);
        let ag = match plan.tensors.get(&tn("attn_gate.weight")) {
            Some(t) => Some(read_t(&mut loader, &mut staging, t)?),
            None => None,
        };
        pinned.push(PinnedDenseLayer {
            q: read_t(&mut loader, &mut staging, get_t(&tn("attn_q.weight"))?)?,
            k: read_t(&mut loader, &mut staging, get_t(&tn("attn_k.weight"))?)?,
            v: read_t(&mut loader, &mut staging, get_t(&tn("attn_v.weight"))?)?,
            attn_gate: ag,
            o: read_t(&mut loader, &mut staging, get_t(&tn("attn_output.weight"))?)?,
            gate: read_t(&mut loader, &mut staging, get_t(&tn("ffn_gate.weight"))?)?,
            up: read_t(&mut loader, &mut staging, get_t(&tn("ffn_up.weight"))?)?,
            down: read_t(&mut loader, &mut staging, get_t(&tn("ffn_down.weight"))?)?,
        });
    }
    drop(staging); // Free 16 MB staging slab immediately!

    let resident_model_bytes = (out_bytes.len() as u64) + (pinned_layers as u64) * single_layer_bytes;
    let nvme_offload_pct = (1.0 - (resident_model_bytes as f64 / plan.file_size_bytes.max(1) as f64))
        .clamp(0.0, 1.0)
        * 100.0;

    let ping_bufs: Option<[AlignedSlab; 2]> = if cold_layers > 0 {
        Some([AlignedSlab::alloc(max_cold_aligned)?, AlignedSlab::alloc(max_cold_aligned)?])
    } else {
        None
    };

    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;
    let mut k_cache: Vec<Vec<f32>> = vec![vec![0.0f32; max_ctx * kv_dim]; n_layers];
    let mut v_cache: Vec<Vec<f32>> = vec![vec![0.0f32; max_ctx * kv_dim]; n_layers];

    let prompt_ids = tok.encode(prompt);
    let n_prompt = prompt_ids.len().min(max_ctx.saturating_sub(max_gen + 2)).max(1);
    let prompt_ids = &prompt_ids[..n_prompt];
    let gqa_ratio = (n_head / n_head_kv).max(1);
    let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();

    let read_embd = |ldr: &mut DirectAsyncReader,
                     scratch: &mut [u8],
                     stg: &mut AlignedSlab,
                     tid: u32,
                     out: &mut [f32]|
     -> Result<(), String> {
        let r_idx = (tid as usize).min(vocab_size - 1);
        ldr.read_unbuffered_into(
            embd_abs_offset + (r_idx as u64) * (embd_stride as u64),
            scratch,
            stg,
        )?;
        dequant_row(scratch, embd_type, out);
        if is_muse {
            rmsnorm_unit(out, eps);
        }
        Ok(())
    };

    let run_layer_weights = |l: usize,
                             lm: &DenseLayerMeta,
                             wq: &[u8],
                             wk: &[u8],
                             wv: &[u8],
                             wag: Option<(&[u8], u32)>,
                             wo: &[u8],
                             wgate: &[u8],
                             wup: &[u8],
                             wdown: &[u8],
                             states: &mut [Vec<f32>],
                             start_pos: usize,
                             k_cache: &mut [Vec<f32>],
                             v_cache: &mut [Vec<f32>]| {
        let bsz = states.len();
        let mut x_norms = vec![vec![0.0f32; d_model]; bsz];
        for i in 0..bsz {
            rmsnorm(&states[i], &lm.attn_norm, eps, &mut x_norms[i]);
        }
        let xn_refs: Vec<&[f32]> = x_norms.iter().map(|v| v.as_slice()).collect();
        let mut qs = vec![vec![0.0f32; q_dim]; bsz];
        let mut ks = vec![vec![0.0f32; kv_dim]; bsz];
        let mut vs = vec![vec![0.0f32; kv_dim]; bsz];
        matvec_batch(wq, q_dim, d_model, lm.q_type, &xn_refs, &mut qs, threads);
        matvec_batch(wk, kv_dim, d_model, lm.k_type, &xn_refs, &mut ks, threads);
        matvec_batch(wv, kv_dim, d_model, lm.v_type, &xn_refs, &mut vs, threads);

        let apply_rope = if is_muse {
            plan.swa_pattern.get(l).copied().unwrap_or(true)
        } else {
            true
        };

        let mut attn_outs = vec![vec![0.0f32; q_dim]; bsz];
        for i in 0..bsz {
            let p = start_pos + i;
            if let Some(ref qn) = lm.attn_q_norm {
                for h in 0..n_head {
                    rmsnorm_inplace(&mut qs[i][h * head_dim..(h + 1) * head_dim], qn, eps);
                }
            }
            if let Some(ref kn) = lm.attn_k_norm {
                for kh in 0..n_head_kv {
                    rmsnorm_inplace(&mut ks[i][kh * head_dim..(kh + 1) * head_dim], kn, eps);
                }
            }
            if apply_rope {
                rope_norm_inplace(&mut qs[i], n_head, head_dim, p, freq_base);
                rope_norm_inplace(&mut ks[i], n_head_kv, head_dim, p, freq_base);
            }
            k_cache[l][p * kv_dim..(p + 1) * kv_dim].copy_from_slice(&ks[i]);
            v_cache[l][p * kv_dim..(p + 1) * kv_dim].copy_from_slice(&vs[i]);

            let mut scores = vec![0.0f32; p + 1];
            for h in 0..n_head {
                let kh = h / gqa_ratio;
                let q_vec = &qs[i][h * head_dim..(h + 1) * head_dim];
                for t in 0..=p {
                    let k_vec = &k_cache[l][t * kv_dim + kh * head_dim..t * kv_dim + (kh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    scores[t] = dot * inv_sqrt_hd;
                }
                softmax_inplace(&mut scores);
                let out_h = &mut attn_outs[i][h * head_dim..(h + 1) * head_dim];
                for t in 0..=p {
                    let w = scores[t];
                    let v_vec = &v_cache[l][t * kv_dim + kh * head_dim..t * kv_dim + (kh + 1) * head_dim];
                    for d in 0..head_dim {
                        out_h[d] += w * v_vec[d];
                    }
                }
            }
        }

        if let Some((ag_bytes, ag_type)) = wag {
            let mut gates = vec![vec![0.0f32; q_dim]; bsz];
            matvec_batch(ag_bytes, q_dim, d_model, ag_type, &xn_refs, &mut gates, threads);
            for i in 0..bsz {
                for j in 0..q_dim {
                    attn_outs[i][j] *= sigmoid(gates[i][j]);
                }
            }
        }

        let ao_refs: Vec<&[f32]> = attn_outs.iter().map(|v| v.as_slice()).collect();
        let mut o_proj = vec![vec![0.0f32; d_model]; bsz];
        matvec_batch(wo, d_model, q_dim, lm.o_type, &ao_refs, &mut o_proj, threads);
        for i in 0..bsz {
            if let Some(ref pn) = lm.attn_post_norm {
                rmsnorm_inplace(&mut o_proj[i], pn, post_norm_eps);
            }
            for d in 0..d_model {
                states[i][d] += o_proj[i][d];
            }
        }

        let mut f_norms = vec![vec![0.0f32; d_model]; bsz];
        for i in 0..bsz {
            rmsnorm(&states[i], &lm.ffn_norm, eps, &mut f_norms[i]);
        }
        if bsz == 1 && teal_sparsity > 0.01 {
            let mut g_vec = vec![0.0f32; d_ff];
            let mut u_vec = vec![0.0f32; d_ff];
            let mut d_vec = vec![0.0f32; d_model];
            matvec(wgate, d_ff, d_model, lm.gate_type, &f_norms[0], &mut g_vec, threads);
            for v in &mut g_vec {
                *v = silu(*v);
            }
            let (active_mask, _kept) = apply_teal_mask(&mut g_vec, teal_sparsity);
            matvec_active_rows(wup, d_ff, d_model, lm.up_type, &f_norms[0], &active_mask, &mut u_vec, threads);
            for j in 0..d_ff {
                g_vec[j] *= u_vec[j];
            }
            matvec_sparse_inputs(wdown, d_model, d_ff, lm.down_type, &g_vec, threads, &mut d_vec);
            if let Some(ref pn) = lm.ffn_post_norm {
                rmsnorm_inplace(&mut d_vec, pn, post_norm_eps);
            }
            for d in 0..d_model {
                states[0][d] += d_vec[d];
            }
        } else {
            let fn_refs: Vec<&[f32]> = f_norms.iter().map(|v| v.as_slice()).collect();
            let mut gs = vec![vec![0.0f32; d_ff]; bsz];
            let mut us = vec![vec![0.0f32; d_ff]; bsz];
            matvec_batch(wgate, d_ff, d_model, lm.gate_type, &fn_refs, &mut gs, threads);
            matvec_batch(wup, d_ff, d_model, lm.up_type, &fn_refs, &mut us, threads);
            for i in 0..bsz {
                for j in 0..d_ff {
                    gs[i][j] = silu(gs[i][j]) * us[i][j];
                }
            }
            let mid_refs: Vec<&[f32]> = gs.iter().map(|v| v.as_slice()).collect();
            let mut ds = vec![vec![0.0f32; d_model]; bsz];
            matvec_batch(wdown, d_model, d_ff, lm.down_type, &mid_refs, &mut ds, threads);
            for i in 0..bsz {
                if let Some(ref pn) = lm.ffn_post_norm {
                    rmsnorm_inplace(&mut ds[i], pn, post_norm_eps);
                }
                for d in 0..d_model {
                    states[i][d] += ds[i][d];
                }
            }
        }
    };

    let apply_logit_post = |logits: &mut [f32]| {
        if (plan.logit_scale - 1.0).abs() > 1e-6 {
            let sc = plan.logit_scale;
            for v in logits.iter_mut() {
                *v *= sc;
            }
        }
        if plan.final_logit_softcapping > 0.0 {
            let cap = plan.final_logit_softcapping;
            let inv = 1.0f32 / cap;
            for v in logits.iter_mut() {
                *v = (*v * inv).tanh() * cap;
            }
        }
    };

    let mut prefill_nvme_bytes: u64 = 0;
    let mut prefill_io_wait: f64 = 0.0;
    let mut dec_nvme_bytes: u64 = 0;
    let mut dec_io_wait: f64 = 0.0;
    let mut ttft_ms = 0.0f64;
    let mut prefill_tps = 0.0f64;
    let mut decode_tps = 0.0f64;
    let mut generated_ids: Vec<u32> = Vec::with_capacity(max_gen);
    let mut spec_proposed = 0usize;
    let mut spec_accepted = 0usize;
    let mut decode_nvme_sweeps = 0usize;

    let metas_ref = &layer_metas;
    let path_owned = plan.path.clone();

    let scope_res: Result<(), String> = thread::scope(|s| {
        let mut tx_req_opt: Option<mpsc::Sender<(usize, usize)>> = None;
        let mut rx_done_opt: Option<mpsc::Receiver<Result<(usize, usize, ColdLayerLayout, u64), String>>> = None;
        let mut ptr0 = 0usize;
        let mut ptr1 = 0usize;
        let mut io_handle_opt = None;

        if let Some(ref bufs) = ping_bufs {
            ptr0 = bufs[0].ptr as usize;
            ptr1 = bufs[1].ptr as usize;
            let (tx_req, rx_req) = mpsc::channel::<(usize, usize)>();
            let (tx_done, rx_done) = mpsc::channel::<Result<(usize, usize, ColdLayerLayout, u64), String>>();
            let p_io = path_owned.clone();
            let handle = s.spawn(move || {
                let mut reader = match DirectAsyncReader::open(&p_io, 8) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx_done.send(Err(e));
                        return;
                    }
                };
                while let Ok((l_idx, slot)) = rx_req.recv() {
                    let base_ptr = (if slot == 0 { ptr0 } else { ptr1 }) as *mut u8;
                    let (lay, reqs) = metas_ref[l_idx].build_cold_reqs(base_ptr);
                    match reader.read_batch(&reqs) {
                        Ok(bytes) => {
                            let _ = tx_done.send(Ok((l_idx, slot, lay, bytes)));
                        }
                        Err(e) => {
                            let _ = tx_done.send(Err(e));
                            return;
                        }
                    }
                }
            });
            tx_req_opt = Some(tx_req);
            rx_done_opt = Some(rx_done);
            io_handle_opt = Some(handle);
        }

        let run_full_forward = |states: &mut [Vec<f32>],
                                start_pos: usize,
                                k_cache: &mut [Vec<f32>],
                                v_cache: &mut [Vec<f32>],
                                nvme_bytes_acc: &mut u64,
                                io_wait_acc: &mut f64|
         -> Result<(), String> {
            for l in 0..pinned_layers {
                if l + 1 == pinned_layers && cold_layers > 0 {
                    if let Some(ref tx) = tx_req_opt {
                        let _ = tx.send((pinned_layers, 0));
                    }
                }
                let pl = &pinned[l];
                let lm = &layer_metas[l];
                let wag = pl
                    .attn_gate
                    .as_deref()
                    .and_then(|b| lm.attn_gate_slice.as_ref().map(|(_, t)| (b, *t)));
                run_layer_weights(
                    l, lm, &pl.q, &pl.k, &pl.v, wag, &pl.o, &pl.gate, &pl.up, &pl.down, states,
                    start_pos, k_cache, v_cache,
                );
            }
            if cold_layers == 0 {
                return Ok(());
            }
            let tx_req = tx_req_opt.as_ref().unwrap();
            let rx_done = rx_done_opt.as_ref().unwrap();
            if pinned_layers == 0 {
                let _ = tx_req.send((0, 0));
            }
            for offset in 0..cold_layers {
                let l_cur = pinned_layers + offset;
                let cur_slot = offset & 1;
                let tw = Instant::now();
                let ready = rx_done
                    .recv()
                    .map_err(|_| "Ping-Pong I/O thread exited unexpectedly".to_string())??;
                *io_wait_acc += tw.elapsed().as_secs_f64();
                let (_l_got, _slot_got, lay, bytes) = ready;
                *nvme_bytes_acc += bytes;

                if offset + 1 < cold_layers {
                    let _ = tx_req.send((l_cur + 1, cur_slot ^ 1));
                }

                let base = (if cur_slot == 0 { ptr0 } else { ptr1 }) as *const u8;
                let lm = &layer_metas[l_cur];
                unsafe {
                    let wag = match (&lm.attn_gate_slice, lay.attn_gate_off) {
                        (Some((sl, ty)), Some(off)) => Some((DenseLayerMeta::slice_from(base, off, sl), *ty)),
                        _ => None,
                    };
                    run_layer_weights(
                        l_cur,
                        lm,
                        DenseLayerMeta::slice_from(base, lay.q_off, &lm.q_slice),
                        DenseLayerMeta::slice_from(base, lay.k_off, &lm.k_slice),
                        DenseLayerMeta::slice_from(base, lay.v_off, &lm.v_slice),
                        wag,
                        DenseLayerMeta::slice_from(base, lay.o_off, &lm.o_slice),
                        DenseLayerMeta::slice_from(base, lay.gate_off, &lm.gate_slice),
                        DenseLayerMeta::slice_from(base, lay.up_off, &lm.up_slice),
                        DenseLayerMeta::slice_from(base, lay.down_off, &lm.down_slice),
                        states,
                        start_pos,
                        k_cache,
                        v_cache,
                    );
                }
            }
            Ok(())
        };

        let t_pre0 = Instant::now();
        let mut states = Vec::with_capacity(n_prompt);
        for &tid in prompt_ids {
            let mut h = vec![0.0f32; d_model];
            read_embd(&mut loader, &mut embd_row_scratch, &mut embd_staging, tid, &mut h)?;
            states.push(h);
        }
        run_full_forward(
            &mut states,
            0,
            &mut k_cache,
            &mut v_cache,
            &mut prefill_nvme_bytes,
            &mut prefill_io_wait,
        )?;

        let last_state = states.pop().unwrap();
        let mut x_norm = vec![0.0f32; d_model];
        rmsnorm(&last_state, &out_norm, eps, &mut x_norm);
        let mut logits = vec![0.0f32; vocab_size];
        matvec(&out_bytes, vocab_size, d_model, out_type, &x_norm, &mut logits, threads);
        apply_logit_post(&mut logits);
        let mut next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(tok.eos_id);

        let prefill_sec = t_pre0.elapsed().as_secs_f64().max(1e-6);
        ttft_ms = prefill_sec * 1000.0;
        prefill_tps = n_prompt as f64 / prefill_sec;

        let mut all_tokens: Vec<u32> = prompt_ids.to_vec();
        if next_tok != tok.eos_id {
            generated_ids.push(next_tok);
            all_tokens.push(next_tok);
        }
        let t_dec0 = Instant::now();
        let mut pos = n_prompt;

        while generated_ids.len() < max_gen && next_tok != tok.eos_id && pos < max_ctx {
            let remain_budget = (max_gen - generated_ids.len()).min(max_ctx - pos - 1);
            let draft = if speculate_k > 0 && remain_budget > 1 {
                propose_ngram_draft(&all_tokens, speculate_k.min(remain_budget - 1))
            } else {
                Vec::new()
            };
            spec_proposed += draft.len();

            let bsz = 1 + draft.len();
            let mut batch_states = Vec::with_capacity(bsz);
            let mut h0 = vec![0.0f32; d_model];
            read_embd(&mut loader, &mut embd_row_scratch, &mut embd_staging, next_tok, &mut h0)?;
            batch_states.push(h0);
            for &dtok in &draft {
                let mut hd = vec![0.0f32; d_model];
                read_embd(&mut loader, &mut embd_row_scratch, &mut embd_staging, dtok, &mut hd)?;
                batch_states.push(hd);
            }

            run_full_forward(
                &mut batch_states,
                pos,
                &mut k_cache,
                &mut v_cache,
                &mut dec_nvme_bytes,
                &mut dec_io_wait,
            )?;
            decode_nvme_sweeps += 1;

            let mut x_norms_out = vec![vec![0.0f32; d_model]; bsz];
            for i in 0..bsz {
                rmsnorm(&batch_states[i], &out_norm, eps, &mut x_norms_out[i]);
            }
            let xn_refs: Vec<&[f32]> = x_norms_out.iter().map(|v| v.as_slice()).collect();
            let mut batch_logits = vec![vec![0.0f32; vocab_size]; bsz];
            matvec_batch(&out_bytes, vocab_size, d_model, out_type, &xn_refs, &mut batch_logits, threads);

            let mut preds = Vec::with_capacity(bsz);
            for i in 0..bsz {
                apply_logit_post(&mut batch_logits[i]);
                let tok_p = batch_logits[i]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(idx, _)| idx as u32)
                    .unwrap_or(tok.eos_id);
                preds.push(tok_p);
            }

            let mut matched = 0usize;
            while matched < draft.len() && preds[matched] == draft[matched] {
                let tok_ok = draft[matched];
                if tok_ok == tok.eos_id {
                    next_tok = tok.eos_id;
                    break;
                }
                generated_ids.push(tok_ok);
                all_tokens.push(tok_ok);
                matched += 1;
                spec_accepted += 1;
                if generated_ids.len() >= max_gen {
                    break;
                }
            }
            if next_tok == tok.eos_id || generated_ids.len() >= max_gen {
                break;
            }
            let bonus = preds[matched];
            pos += 1 + matched;
            next_tok = bonus;
            if next_tok == tok.eos_id {
                break;
            }
            generated_ids.push(next_tok);
            all_tokens.push(next_tok);
        }

        let dec_steps = generated_ids.len().saturating_sub(1);
        let dec_sec = t_dec0.elapsed().as_secs_f64().max(1e-6);
        decode_tps = if dec_steps > 0 { dec_steps as f64 / dec_sec } else { 0.0 };

        drop(tx_req_opt);
        if let Some(h) = io_handle_opt {
            let _ = h.join();
        }
        Ok(())
    });
    scope_res?;

    let dec_steps = generated_ids.len().saturating_sub(1);
    let nvme_mb_per_decode_tok = if dec_steps > 0 {
        (dec_nvme_bytes as f64 / (1024.0 * 1024.0)) / (dec_steps as f64)
    } else {
        0.0
    };
    let mem = get_process_memory();
    let sys_after = get_system_memory();

    Ok(DenseInferenceReport {
        architecture: plan.architecture.clone(),
        effective_ram_budget_gb: ram_budget_gb,
        nvme_offload_pct,
        sys_ram_before_pct: sys_before.used_pct,
        sys_ram_after_pct: sys_after.used_pct,
        load_ms,
        total_layers: n_layers,
        pinned_layers,
        cold_nvme_layers: cold_layers,
        teal_sparsity,
        speculate_k,
        spec_proposed,
        spec_accepted,
        decode_nvme_sweeps,
        prompt_tokens: n_prompt,
        gen_tokens: generated_ids.len(),
        ttft_ms,
        prefill_tps,
        decode_tps,
        nvme_mb_per_decode_tok,
        nvme_mb_total_prefill: prefill_nvme_bytes as f64 / (1024.0 * 1024.0),
        io_wait_sec_decode: dec_io_wait,
        private_ram_mb: mem.private_mb,
        peak_ws_mb: mem.peak_working_set_mb,
        generated_text: tok.decode(&generated_ids),
    })
}
