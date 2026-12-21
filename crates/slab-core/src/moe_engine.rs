// Real End-to-End Unified MoE Native AVX-512 VNNI + Win32 Direct-I/O Low-RAM NVMe-First Engine
// Supports BOTH:
//   - Qwen3-MoE (`qwen3moe`: Qwen3-Coder-30B-A3B 17.28 GB, 48L x 128E top-8, QK-norm)
//   - MiniCPM5-MoE (`minicpm5_moe`: MiniCPM5-15B-A2.5B 8.49 GB, 1 dense + 27 MoE x 160E top-16 + shared exp + attn_gate + sigmoid bias)
// ZERO Windows OS Page Cache: ALL weights (dense core + output + token_embd row + experts) read via FILE_FLAG_NO_BUFFERING!
// Live System-RAM Guard via GlobalMemoryStatusEx prevents total PC RAM from ever spiking!

use crate::async_io::{
    clamp_engine_budget_gb, get_process_memory, get_system_memory, AlignedSlab, DirectAsyncReader,
    ReadRequest,
};
use crate::gguf::{FileSlice, GgufModelPlan, TensorInfo};
use crate::quant::{
    bytes_to_f32_vec, dequant_row, dot_q4_k_q8_k_vnni, dot_q6_k_q8_k_vnni, dot_row, has_avx512_vnni,
    matvec, matvec_batch, parallel_for_range, quantize_row_q8_k, rmsnorm, rmsnorm_inplace,
    rope_neox_inplace, row_stride_bytes, silu, softmax_inplace, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
};
use crate::tokenizer::GgufTokenizer;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub enum MoeCacheMode {
    RamFull,
    CacheLru,
    CacheAdaptive,
}

impl MoeCacheMode {
    pub fn parse(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "ram" | "full" => Self::RamFull,
            "lru" | "cache-lru" => Self::CacheLru,
            _ => Self::CacheAdaptive,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::RamFull => "ram_full",
            Self::CacheLru => "cache_lru_direct_io",
            Self::CacheAdaptive => "cache_adaptive_prefetch_grouped",
        }
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

struct SharedOrDenseFfn {
    gate: Vec<u8>,
    gate_type: u32,
    up: Vec<u8>,
    up_type: u32,
    down: Vec<u8>,
    down_type: u32,
    ffn_dim: usize,
}

struct DenseLayerWeights {
    attn_norm: Vec<f32>,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    attn_q: Vec<u8>,
    attn_q_type: u32,
    attn_k: Vec<u8>,
    attn_k_type: u32,
    attn_v: Vec<u8>,
    attn_v_type: u32,
    attn_gate: Option<(Vec<u8>, u32)>,
    attn_output: Vec<u8>,
    attn_output_type: u32,
    ffn_norm: Vec<f32>,
    // Either leading dense FFN OR MoE router + NVMe expert offsets (+ optional shared expert)
    leading_dense_ffn: Option<SharedOrDenseFfn>,
    shared_exp_ffn: Option<SharedOrDenseFfn>,
    router: Vec<u8>,
    router_type: u32,
    exp_probs_b: Option<Vec<f32>>,
    gate_base_off: u64,
    gate_exp_bytes: u64,
    gate_type: u32,
    up_base_off: u64,
    up_exp_bytes: u64,
    up_type: u32,
    down_base_off: u64,
    down_exp_bytes: u64,
    down_type: u32,
}

struct ExpertSlotLayout {
    gate_pad: usize,
    gate_len: usize,
    up_slab_off: usize,
    up_pad: usize,
    up_len: usize,
    down_slab_off: usize,
    down_pad: usize,
    down_len: usize,
    total_aligned: usize,
}

struct SlotEntry {
    key: Option<(u32, u32)>,
    last_tick: u64,
    freq: f64,
    layer: u32,
    prefetched_unused: bool,
    layout: ExpertSlotLayout,
}

struct BoundedExpertCache {
    mode: MoeCacheMode,
    slab: AlignedSlab,
    slot_stride: usize,
    metas: Vec<SlotEntry>,
    key_to_slot: HashMap<(u32, u32), usize>,
    reader: DirectAsyncReader,
    layer_freq: Vec<HashMap<u32, u32>>,
    tick: u64,
    n_layers: u32,
    pub lookups: u64,
    pub hits: u64,
    pub misses: u64,
    pub nvme_bytes: u64,
    pub io_sec: f64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    pub prefetch_wasted_bytes: u64,
}

impl BoundedExpertCache {
    fn new(
        model_path: &str,
        n_layers: u32,
        slot_stride: usize,
        num_slots: usize,
        mode: MoeCacheMode,
        q_depth: usize,
    ) -> Result<Self, String> {
        let aligned_stride = ((slot_stride + 4095) / 4096) * 4096;
        let slab_bytes = num_slots
            .checked_mul(aligned_stride)
            .ok_or("Expert cache slab size overflow")?;
        let slab = AlignedSlab::alloc(slab_bytes)?;
        let reader = DirectAsyncReader::open(model_path, q_depth)?;
        let mut metas = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            metas.push(SlotEntry {
                key: None,
                last_tick: 0,
                freq: 0.0,
                layer: 0,
                prefetched_unused: false,
                layout: ExpertSlotLayout {
                    gate_pad: 0,
                    gate_len: 0,
                    up_slab_off: 0,
                    up_pad: 0,
                    up_len: 0,
                    down_slab_off: 0,
                    down_pad: 0,
                    down_len: 0,
                    total_aligned: 0,
                },
            });
        }
        Ok(Self {
            mode,
            slab,
            slot_stride: aligned_stride,
            metas,
            key_to_slot: HashMap::with_capacity(num_slots * 2),
            reader,
            layer_freq: vec![HashMap::new(); n_layers as usize],
            tick: 0,
            n_layers,
            lookups: 0,
            hits: 0,
            misses: 0,
            nvme_bytes: 0,
            io_sec: 0.0,
            prefetch_issued: 0,
            prefetch_hits: 0,
            prefetch_wasted_bytes: 0,
        })
    }

    fn reset_stats(&mut self) {
        self.lookups = 0;
        self.hits = 0;
        self.misses = 0;
        self.nvme_bytes = 0;
        self.io_sec = 0.0;
        self.prefetch_issued = 0;
        self.prefetch_hits = 0;
        self.prefetch_wasted_bytes = 0;
    }

    fn decay_frequencies(&mut self) {
        for m in &mut self.metas {
            m.freq *= 0.88;
        }
    }

    fn pick_victim(&self, locked: &[usize]) -> usize {
        for (idx, m) in self.metas.iter().enumerate() {
            if m.key.is_none() && !locked.contains(&idx) {
                return idx;
            }
        }
        let n_l = self.n_layers.max(1) as f64;
        let mut best_idx = 0usize;
        let mut best_score = f64::INFINITY;
        for (idx, m) in self.metas.iter().enumerate() {
            if locked.contains(&idx) {
                continue;
            }
            let score = match self.mode {
                MoeCacheMode::RamFull | MoeCacheMode::CacheLru => m.last_tick as f64,
                MoeCacheMode::CacheAdaptive => {
                    let layer_bonus = 1.0 + 0.35 * (1.0 - (m.layer as f64 / n_l));
                    (m.freq * layer_bonus) * 1_000_000.0 + (m.last_tick as f64) * 1e-3
                }
            };
            if score < best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        best_idx
    }

    fn ensure_experts(
        &mut self,
        layer: u32,
        lw: &DenseLayerWeights,
        next_lw: Option<&DenseLayerWeights>,
        experts: &[u32],
        allow_prefetch: bool,
    ) -> Result<Vec<usize>, String> {
        let mut out_slots = Vec::with_capacity(experts.len());
        let mut locked: Vec<usize> = Vec::with_capacity(experts.len() + 2);
        let mut reqs: Vec<ReadRequest> = Vec::new();

        for &exp_id in experts {
            self.tick += 1;
            self.lookups += 1;
            *self.layer_freq[layer as usize].entry(exp_id).or_insert(0) += 1;
            let key = (layer, exp_id);
            if let Some(&slot) = self.key_to_slot.get(&key) {
                self.hits += 1;
                if self.metas[slot].prefetched_unused {
                    self.prefetch_hits += 1;
                    self.metas[slot].prefetched_unused = false;
                }
                self.metas[slot].last_tick = self.tick;
                self.metas[slot].freq += 1.0;
                locked.push(slot);
                out_slots.push(slot);
                continue;
            }

            self.misses += 1;
            let victim = self.pick_victim(&locked);
            if let Some(old_k) = self.metas[victim].key.take() {
                if self.metas[victim].prefetched_unused {
                    self.prefetch_wasted_bytes += self.metas[victim].layout.total_aligned as u64;
                }
                self.key_to_slot.remove(&old_k);
            }

            let layout = self.queue_expert_load(victim, lw, exp_id, &mut reqs);
            self.metas[victim] = SlotEntry {
                key: Some(key),
                last_tick: self.tick,
                freq: 1.0,
                layer,
                prefetched_unused: false,
                layout,
            };
            self.key_to_slot.insert(key, victim);
            locked.push(victim);
            out_slots.push(victim);
        }

        if allow_prefetch && matches!(self.mode, MoeCacheMode::CacheAdaptive) {
            if let Some(nlw) = next_lw {
                if nlw.leading_dense_ffn.is_none() {
                    let nl = layer + 1;
                    if let Some((&pred_e, &cnt)) = self.layer_freq[nl as usize].iter().max_by_key(|&(_, c)| c) {
                        let pkey = (nl, pred_e);
                        if cnt >= 2 && !self.key_to_slot.contains_key(&pkey) && !reqs.is_empty() {
                            let victim = self.pick_victim(&locked);
                            if !locked.contains(&victim) {
                                if let Some(old_k) = self.metas[victim].key.take() {
                                    if self.metas[victim].prefetched_unused {
                                        self.prefetch_wasted_bytes += self.metas[victim].layout.total_aligned as u64;
                                    }
                                    self.key_to_slot.remove(&old_k);
                                }
                                let layout = self.queue_expert_load(victim, nlw, pred_e, &mut reqs);
                                self.metas[victim] = SlotEntry {
                                    key: Some(pkey),
                                    last_tick: self.tick,
                                    freq: 0.75,
                                    layer: nl,
                                    prefetched_unused: true,
                                    layout,
                                };
                                self.key_to_slot.insert(pkey, victim);
                                locked.push(victim);
                                self.prefetch_issued += 1;
                            }
                        }
                    }
                }
            }
        }

        if !reqs.is_empty() {
            let t0 = Instant::now();
            let bytes = self.reader.read_batch(&reqs)?;
            self.io_sec += t0.elapsed().as_secs_f64();
            self.nvme_bytes += bytes;
        }
        Ok(out_slots)
    }

    fn queue_expert_load(
        &self,
        slot: usize,
        lw: &DenseLayerWeights,
        exp_id: u32,
        reqs: &mut Vec<ReadRequest>,
    ) -> ExpertSlotLayout {
        let e = exp_id as u64;
        let s_gate = FileSlice::new(lw.gate_base_off + e * lw.gate_exp_bytes, lw.gate_exp_bytes);
        let s_up = FileSlice::new(lw.up_base_off + e * lw.up_exp_bytes, lw.up_exp_bytes);
        let s_down = FileSlice::new(lw.down_base_off + e * lw.down_exp_bytes, lw.down_exp_bytes);

        let base = unsafe { self.slab.ptr.add(slot * self.slot_stride) };
        let gate_aligned = s_gate.aligned_len as usize;
        let up_aligned = s_up.aligned_len as usize;
        let down_aligned = s_down.aligned_len as usize;
        let up_off = gate_aligned;
        let down_off = up_off + up_aligned;

        reqs.push(ReadRequest {
            aligned_offset: s_gate.aligned_offset,
            aligned_len: gate_aligned,
            dst_ptr: base,
        });
        reqs.push(ReadRequest {
            aligned_offset: s_up.aligned_offset,
            aligned_len: up_aligned,
            dst_ptr: unsafe { base.add(up_off) },
        });
        reqs.push(ReadRequest {
            aligned_offset: s_down.aligned_offset,
            aligned_len: down_aligned,
            dst_ptr: unsafe { base.add(down_off) },
        });

        ExpertSlotLayout {
            gate_pad: s_gate.head_pad,
            gate_len: lw.gate_exp_bytes as usize,
            up_slab_off: up_off,
            up_pad: s_up.head_pad,
            up_len: lw.up_exp_bytes as usize,
            down_slab_off: down_off,
            down_pad: s_down.head_pad,
            down_len: lw.down_exp_bytes as usize,
            total_aligned: gate_aligned + up_aligned + down_aligned,
        }
    }

    fn expert_slices(&self, slot: usize) -> (&[u8], &[u8], &[u8]) {
        let l = &self.metas[slot].layout;
        let base = unsafe { self.slab.ptr.add(slot * self.slot_stride) };
        unsafe {
            let g = core::slice::from_raw_parts(base.add(l.gate_pad), l.gate_len);
            let u = core::slice::from_raw_parts(base.add(l.up_slab_off + l.up_pad), l.up_len);
            let d = core::slice::from_raw_parts(base.add(l.down_slab_off + l.down_pad), l.down_len);
            (g, u, d)
        }
    }
}

fn route_topk(
    logits: &mut [f32],
    exp_probs_b: Option<&[f32]>,
    gating_func: u32,
    weights_norm: bool,
    weights_scale: f32,
    top_k: usize,
) -> Vec<(u32, f32)> {
    let n = logits.len();
    let mut probs = vec![0.0f32; n];
    if gating_func == 2 {
        // Sigmoid gating (MiniCPM5 / DeepSeek-V3)
        for i in 0..n {
            probs[i] = sigmoid(logits[i]);
        }
    } else {
        softmax_inplace(logits);
        probs.copy_from_slice(logits);
    }

    let mut ranked: Vec<(u32, f32, f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let sel = if let Some(b) = exp_probs_b {
            probs[i] + b[i]
        } else {
            probs[i]
        };
        ranked.push((i as u32, sel, probs[i]));
    }
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    ranked.truncate(top_k);

    let mut out: Vec<(u32, f32)> = ranked.into_iter().map(|(id, _, w)| (id, w)).collect();
    if weights_norm {
        let sum_w: f32 = out.iter().map(|x| x.1).sum::<f32>().max(1e-9);
        for x in &mut out {
            x.1 = (x.1 / sum_w) * weights_scale;
        }
    } else if (weights_scale - 1.0).abs() > 1e-6 {
        for x in &mut out {
            x.1 *= weights_scale;
        }
    }
    out
}

pub struct MoeInferenceReport {
    pub mode: &'static str,
    pub architecture: String,
    pub effective_ram_budget_gb: f64,
    pub nvme_offload_pct: f64,
    pub sys_ram_before_pct: f64,
    pub sys_ram_after_pct: f64,
    pub load_ms: f64,
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub cache_hit_pct: f64,
    pub prefill_hit_pct: f64,
    pub decode_hit_pct: f64,
    pub nvme_mb_per_decode_tok: f64,
    pub nvme_mb_total_prefill: f64,
    pub prefetch_hits: u64,
    pub prefetch_wasted_mb: f64,
    pub private_ram_mb: f64,
    pub peak_ws_mb: f64,
    pub ram_slots: usize,
    pub total_experts: usize,
    pub generated_text: String,
}

pub fn run_moe_nvme_inference(
    plan: &GgufModelPlan,
    tok: &GgufTokenizer,
    prompt: &str,
    raw_prompt: bool,
    max_gen: usize,
    requested_ram_budget_gb: f64,
    max_sys_ram_pct: f64,
    mode: MoeCacheMode,
    threads: usize,
    max_ctx: usize,
) -> Result<MoeInferenceReport, String> {
    let t_load0 = Instant::now();
    let d_model = plan.embedding_length as usize;
    let n_layers = plan.block_count as usize;
    let n_head = plan.head_count as usize;
    let n_head_kv = plan.head_count_kv as usize;
    let head_dim = plan.key_length as usize;
    let n_exp = plan.expert_count as usize;
    let top_k = plan.expert_used_count as usize;
    let d_exp_ff = plan.expert_ffn_length as usize;
    let d_dense_ff = plan.ffn_length as usize;
    let leading_dense = plan.leading_dense_block_count as usize;
    let eps = plan.rms_eps;
    let freq_base = plan.rope_freq_base;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;

    // Live system-RAM guard: NEVER let engine push PC RAM near 98%!
    let (ram_budget_gb, sys_before) = clamp_engine_budget_gb(requested_ram_budget_gb, max_sys_ram_pct, 1.5);

    // ZERO Windows OS Page Cache: read ALL dense weights via Direct-I/O FILE_FLAG_NO_BUFFERING!
    let mut loader = DirectAsyncReader::open(&plan.path, 4)?;
    let mut staging = AlignedSlab::alloc(16 * 1024 * 1024)?;

    let get_t = |name: &str| -> Result<&TensorInfo, String> {
        plan.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor {} in {}", name, plan.path))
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
    let t_out = plan.tensors.get("output.weight").unwrap_or(t_embd);
    let out_bytes = read_t(&mut loader, &mut staging, t_out)?;
    let out_type = t_out.ggml_type;

    let mut layers = Vec::with_capacity(n_layers);
    let mut moe_layer_count = 0usize;
    let mut pinned_bytes_actual: u64 = out_bytes.len() as u64;

    for l in 0..n_layers {
        let tn = |s: &str| format!("blk.{}.{}", l, s);
        let t_q = get_t(&tn("attn_q.weight"))?;
        let t_k = get_t(&tn("attn_k.weight"))?;
        let t_v = get_t(&tn("attn_v.weight"))?;
        let t_o = get_t(&tn("attn_output.weight"))?;

        let attn_q_norm = match plan.tensors.get(&tn("attn_q_norm.weight")) {
            Some(t) => Some(bytes_to_f32_vec(&read_t(&mut loader, &mut staging, t)?)),
            None => None,
        };
        let attn_k_norm = match plan.tensors.get(&tn("attn_k_norm.weight")) {
            Some(t) => Some(bytes_to_f32_vec(&read_t(&mut loader, &mut staging, t)?)),
            None => None,
        };
        let attn_gate = match plan.tensors.get(&tn("attn_gate.weight")) {
            Some(t) => {
                let b = read_t(&mut loader, &mut staging, t)?;
                pinned_bytes_actual += b.len() as u64;
                Some((b, t.ggml_type))
            }
            None => None,
        };

        let attn_q = read_t(&mut loader, &mut staging, t_q)?;
        let attn_k = read_t(&mut loader, &mut staging, t_k)?;
        let attn_v = read_t(&mut loader, &mut staging, t_v)?;
        let attn_output = read_t(&mut loader, &mut staging, t_o)?;
        pinned_bytes_actual += (attn_q.len() + attn_k.len() + attn_v.len() + attn_output.len()) as u64;

        let is_leading_dense = l < leading_dense || !plan.tensors.contains_key(&tn("ffn_gate_exps.weight"));
        let (
            leading_dense_ffn,
            shared_exp_ffn,
            router,
            router_type,
            exp_probs_b,
            gate_base_off,
            gate_exp_bytes,
            gate_type,
            up_base_off,
            up_exp_bytes,
            up_type,
            down_base_off,
            down_exp_bytes,
            down_type,
        ) = if is_leading_dense {
            let tg = get_t(&tn("ffn_gate.weight"))?;
            let tu = get_t(&tn("ffn_up.weight"))?;
            let td = get_t(&tn("ffn_down.weight"))?;
            let g = read_t(&mut loader, &mut staging, tg)?;
            let u = read_t(&mut loader, &mut staging, tu)?;
            let d = read_t(&mut loader, &mut staging, td)?;
            pinned_bytes_actual += (g.len() + u.len() + d.len()) as u64;
            let ffn_d = tg.dims.get(1).copied().unwrap_or(d_dense_ff as u64) as usize;
            (
                Some(SharedOrDenseFfn {
                    gate: g,
                    gate_type: tg.ggml_type,
                    up: u,
                    up_type: tu.ggml_type,
                    down: d,
                    down_type: td.ggml_type,
                    ffn_dim: ffn_d,
                }),
                None,
                Vec::new(),
                0,
                None,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        } else {
            moe_layer_count += 1;
            let t_r = get_t(&tn("ffn_gate_inp.weight"))?;
            let t_ge = get_t(&tn("ffn_gate_exps.weight"))?;
            let t_ue = get_t(&tn("ffn_up_exps.weight"))?;
            let t_de = get_t(&tn("ffn_down_exps.weight"))?;
            let r_bytes = read_t(&mut loader, &mut staging, t_r)?;
            pinned_bytes_actual += r_bytes.len() as u64;

            let bias_v = match plan.tensors.get(&tn("exp_probs_b.bias")) {
                Some(t) => Some(bytes_to_f32_vec(&read_t(&mut loader, &mut staging, t)?)),
                None => None,
            };
            let shexp = if let (Some(tsg), Some(tsu), Some(tsd)) = (
                plan.tensors.get(&tn("ffn_gate_shexp.weight")),
                plan.tensors.get(&tn("ffn_up_shexp.weight")),
                plan.tensors.get(&tn("ffn_down_shexp.weight")),
            ) {
                let g = read_t(&mut loader, &mut staging, tsg)?;
                let u = read_t(&mut loader, &mut staging, tsu)?;
                let d = read_t(&mut loader, &mut staging, tsd)?;
                pinned_bytes_actual += (g.len() + u.len() + d.len()) as u64;
                let sh_dim = tsg.dims.get(1).copied().unwrap_or(d_exp_ff as u64) as usize;
                Some(SharedOrDenseFfn {
                    gate: g,
                    gate_type: tsg.ggml_type,
                    up: u,
                    up_type: tsu.ggml_type,
                    down: d,
                    down_type: tsd.ggml_type,
                    ffn_dim: sh_dim,
                })
            } else {
                None
            };
            (
                None,
                shexp,
                r_bytes,
                t_r.ggml_type,
                bias_v,
                t_ge.abs_offset,
                t_ge.size_bytes / (n_exp as u64),
                t_ge.ggml_type,
                t_ue.abs_offset,
                t_ue.size_bytes / (n_exp as u64),
                t_ue.ggml_type,
                t_de.abs_offset,
                t_de.size_bytes / (n_exp as u64),
                t_de.ggml_type,
            )
        };

        layers.push(DenseLayerWeights {
            attn_norm: bytes_to_f32_vec(&read_t(&mut loader, &mut staging, get_t(&tn("attn_norm.weight"))?)?),
            attn_q_norm,
            attn_k_norm,
            attn_q,
            attn_q_type: t_q.ggml_type,
            attn_k,
            attn_k_type: t_k.ggml_type,
            attn_v,
            attn_v_type: t_v.ggml_type,
            attn_gate,
            attn_output,
            attn_output_type: t_o.ggml_type,
            ffn_norm: bytes_to_f32_vec(&read_t(&mut loader, &mut staging, get_t(&tn("ffn_norm.weight"))?)?),
            leading_dense_ffn,
            shared_exp_ffn,
            router,
            router_type,
            exp_probs_b,
            gate_base_off,
            gate_exp_bytes,
            gate_type,
            up_base_off,
            up_exp_bytes,
            up_type,
            down_base_off,
            down_exp_bytes,
            down_type,
        });
    }
    drop(staging); // Free 16 MB staging slab immediately after load!

    // Compute exact bounded expert cache slots strictly inside ram_budget_gb
    let total_experts = moe_layer_count * n_exp;
    let dense_mb = pinned_bytes_actual as f64 / (1024.0 * 1024.0);
    let kv_mb = (2 * n_layers * max_ctx * kv_dim * 4) as f64 / (1024.0 * 1024.0);
    let fixed_mb = dense_mb + kv_mb + 160.0;
    let slot_stride = (plan.expert_unit_max_aligned_bytes as usize).max(4096) + 8192;
    let slot_mb = slot_stride as f64 / (1024.0 * 1024.0);
    let min_slots = (top_k + 8).min(total_experts);
    let avail_pool_mb = (ram_budget_gb * 1024.0 - fixed_mb).max(slot_mb * (min_slots as f64));
    let num_slots = match mode {
        MoeCacheMode::RamFull => total_experts,
        _ => ((avail_pool_mb / slot_mb).floor() as usize).clamp(min_slots, total_experts),
    };

    let resident_model_bytes = pinned_bytes_actual + (num_slots as u64) * plan.expert_unit_max_bytes;
    let nvme_offload_pct = (1.0 - (resident_model_bytes as f64 / plan.file_size_bytes.max(1) as f64))
        .clamp(0.0, 1.0)
        * 100.0;

    let mut cache = BoundedExpertCache::new(&plan.path, n_layers as u32, slot_stride, num_slots, mode, 8)?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

    let mut k_cache: Vec<Vec<f32>> = vec![vec![0.0f32; max_ctx * kv_dim]; n_layers];
    let mut v_cache: Vec<Vec<f32>> = vec![vec![0.0f32; max_ctx * kv_dim]; n_layers];

    let formatted = if raw_prompt {
        prompt.to_string()
    } else if plan.architecture == "qwen3moe" {
        format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", prompt)
    } else {
        prompt.to_string()
    };
    let prompt_ids = tok.encode(&formatted);
    let n_prompt = prompt_ids.len().min(max_ctx.saturating_sub(max_gen + 2)).max(1);
    let prompt_ids = &prompt_ids[..n_prompt];

    // ===== PREFILL STAGE =====
    let t_prefill0 = Instant::now();
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(n_prompt);
    for &tid in prompt_ids {
        let mut h = vec![0.0f32; d_model];
        let r_idx = (tid as usize).min(vocab_size - 1);
        loader.read_unbuffered_into(
            embd_abs_offset + (r_idx as u64) * (embd_stride as u64),
            &mut embd_row_scratch,
            &mut embd_staging,
        )?;
        dequant_row(&embd_row_scratch, embd_type, &mut h);
        states.push(h);
    }

    let gqa_ratio = (n_head / n_head_kv).max(1);
    let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
    let use_grouped_prefill = matches!(mode, MoeCacheMode::CacheAdaptive);

    for l in 0..n_layers {
        let lw = &layers[l];
        let next_lw = layers.get(l + 1);

        let mut x_norms: Vec<Vec<f32>> = vec![vec![0.0; d_model]; n_prompt];
        for p in 0..n_prompt {
            rmsnorm(&states[p], &lw.attn_norm, eps, &mut x_norms[p]);
        }
        let xn_refs: Vec<&[f32]> = x_norms.iter().map(|v| v.as_slice()).collect();
        let mut qs = vec![vec![0.0f32; q_dim]; n_prompt];
        let mut ks = vec![vec![0.0f32; kv_dim]; n_prompt];
        let mut vs = vec![vec![0.0f32; kv_dim]; n_prompt];
        matvec_batch(&lw.attn_q, q_dim, d_model, lw.attn_q_type, &xn_refs, &mut qs, threads);
        matvec_batch(&lw.attn_k, kv_dim, d_model, lw.attn_k_type, &xn_refs, &mut ks, threads);
        matvec_batch(&lw.attn_v, kv_dim, d_model, lw.attn_v_type, &xn_refs, &mut vs, threads);

        let mut attn_outs = vec![vec![0.0f32; q_dim]; n_prompt];
        for p in 0..n_prompt {
            if let Some(ref qn) = lw.attn_q_norm {
                for h in 0..n_head {
                    rmsnorm_inplace(&mut qs[p][h * head_dim..(h + 1) * head_dim], qn, eps);
                }
            }
            if let Some(ref kn) = lw.attn_k_norm {
                for kh in 0..n_head_kv {
                    rmsnorm_inplace(&mut ks[p][kh * head_dim..(kh + 1) * head_dim], kn, eps);
                }
            }
            rope_neox_inplace(&mut qs[p], n_head, head_dim, p, freq_base);
            rope_neox_inplace(&mut ks[p], n_head_kv, head_dim, p, freq_base);

            k_cache[l][p * kv_dim..(p + 1) * kv_dim].copy_from_slice(&ks[p]);
            v_cache[l][p * kv_dim..(p + 1) * kv_dim].copy_from_slice(&vs[p]);

            let mut scores = vec![0.0f32; p + 1];
            for h in 0..n_head {
                let kh = h / gqa_ratio;
                let q_vec = &qs[p][h * head_dim..(h + 1) * head_dim];
                for t in 0..=p {
                    let k_vec = &k_cache[l][t * kv_dim + kh * head_dim..t * kv_dim + (kh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    scores[t] = dot * inv_sqrt_hd;
                }
                softmax_inplace(&mut scores);
                let out_h = &mut attn_outs[p][h * head_dim..(h + 1) * head_dim];
                for t in 0..=p {
                    let w = scores[t];
                    let v_vec = &v_cache[l][t * kv_dim + kh * head_dim..t * kv_dim + (kh + 1) * head_dim];
                    for d in 0..head_dim {
                        out_h[d] += w * v_vec[d];
                    }
                }
            }
        }

        // Optional attention gating (MiniCPM5): attn_out *= sigmoid(attn_gate @ attn_inp) BEFORE wo
        if let Some((ref wg, wg_type)) = lw.attn_gate {
            let mut gates = vec![vec![0.0f32; q_dim]; n_prompt];
            matvec_batch(wg, q_dim, d_model, wg_type, &xn_refs, &mut gates, threads);
            for p in 0..n_prompt {
                for j in 0..q_dim {
                    attn_outs[p][j] *= sigmoid(gates[p][j]);
                }
            }
        }

        let ao_refs: Vec<&[f32]> = attn_outs.iter().map(|v| v.as_slice()).collect();
        let mut o_proj = vec![vec![0.0f32; d_model]; n_prompt];
        matvec_batch(&lw.attn_output, d_model, q_dim, lw.attn_output_type, &ao_refs, &mut o_proj, threads);
        for p in 0..n_prompt {
            for d in 0..d_model {
                states[p][d] += o_proj[p][d];
            }
        }

        // 2) FFN block (Leading Dense OR MoE + optional Shared Expert)
        let mut f_norms: Vec<Vec<f32>> = vec![vec![0.0f32; d_model]; n_prompt];
        for p in 0..n_prompt {
            rmsnorm(&states[p], &lw.ffn_norm, eps, &mut f_norms[p]);
        }
        let fn_refs: Vec<&[f32]> = f_norms.iter().map(|v| v.as_slice()).collect();

        if let Some(ref df) = lw.leading_dense_ffn {
            let mut gs = vec![vec![0.0f32; df.ffn_dim]; n_prompt];
            let mut us = vec![vec![0.0f32; df.ffn_dim]; n_prompt];
            matvec_batch(&df.gate, df.ffn_dim, d_model, df.gate_type, &fn_refs, &mut gs, threads);
            matvec_batch(&df.up, df.ffn_dim, d_model, df.up_type, &fn_refs, &mut us, threads);
            for p in 0..n_prompt {
                for j in 0..df.ffn_dim {
                    gs[p][j] = silu(gs[p][j]) * us[p][j];
                }
            }
            let mid_refs: Vec<&[f32]> = gs.iter().map(|v| v.as_slice()).collect();
            let mut ds = vec![vec![0.0f32; d_model]; n_prompt];
            matvec_batch(&df.down, d_model, df.ffn_dim, df.down_type, &mid_refs, &mut ds, threads);
            for p in 0..n_prompt {
                for d in 0..d_model {
                    states[p][d] += ds[p][d];
                }
            }
            continue;
        }

        // Shared expert branch (MiniCPM5)
        if let Some(ref sf) = lw.shared_exp_ffn {
            let mut gs = vec![vec![0.0f32; sf.ffn_dim]; n_prompt];
            let mut us = vec![vec![0.0f32; sf.ffn_dim]; n_prompt];
            matvec_batch(&sf.gate, sf.ffn_dim, d_model, sf.gate_type, &fn_refs, &mut gs, threads);
            matvec_batch(&sf.up, sf.ffn_dim, d_model, sf.up_type, &fn_refs, &mut us, threads);
            for p in 0..n_prompt {
                for j in 0..sf.ffn_dim {
                    gs[p][j] = silu(gs[p][j]) * us[p][j];
                }
            }
            let mid_refs: Vec<&[f32]> = gs.iter().map(|v| v.as_slice()).collect();
            let mut ds = vec![vec![0.0f32; d_model]; n_prompt];
            matvec_batch(&sf.down, d_model, sf.ffn_dim, sf.down_type, &mid_refs, &mut ds, threads);
            for p in 0..n_prompt {
                for d in 0..d_model {
                    states[p][d] += ds[p][d];
                }
            }
        }

        let mut router_logits = vec![vec![0.0f32; n_exp]; n_prompt];
        matvec_batch(&lw.router, n_exp, d_model, lw.router_type, &fn_refs, &mut router_logits, threads);

        let mut tok_routing: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n_prompt);
        for p in 0..n_prompt {
            let idx_w = route_topk(
                &mut router_logits[p],
                lw.exp_probs_b.as_deref(),
                plan.expert_gating_func,
                plan.expert_weights_norm,
                plan.expert_weights_scale,
                top_k,
            );
            tok_routing.push(idx_w);
        }

        if use_grouped_prefill {
            let mut exp_groups: HashMap<u32, Vec<(usize, f32)>> = HashMap::new();
            for p in 0..n_prompt {
                for &(eid, w) in &tok_routing[p] {
                    exp_groups.entry(eid).or_default().push((p, w));
                }
            }
            let unique_exps: Vec<u32> = exp_groups.keys().copied().collect();
            for chunk in unique_exps.chunks(16) {
                let slots = cache.ensure_experts(l as u32, lw, next_lw, chunk, false)?;
                for (&eid, &slot) in chunk.iter().zip(slots.iter()) {
                    let (w_gate, w_up, w_down) = cache.expert_slices(slot);
                    let group = &exp_groups[&eid];
                    let g_xs: Vec<&[f32]> = group.iter().map(|&(p, _)| f_norms[p].as_slice()).collect();
                    let mut gs = vec![vec![0.0f32; d_exp_ff]; group.len()];
                    let mut us = vec![vec![0.0f32; d_exp_ff]; group.len()];
                    matvec_batch(w_gate, d_exp_ff, d_model, lw.gate_type, &g_xs, &mut gs, threads);
                    matvec_batch(w_up, d_exp_ff, d_model, lw.up_type, &g_xs, &mut us, threads);
                    for i in 0..group.len() {
                        for j in 0..d_exp_ff {
                            gs[i][j] = silu(gs[i][j]) * us[i][j];
                        }
                    }
                    let mid_refs: Vec<&[f32]> = gs.iter().map(|v| v.as_slice()).collect();
                    let mut ds = vec![vec![0.0f32; d_model]; group.len()];
                    matvec_batch(w_down, d_model, d_exp_ff, lw.down_type, &mid_refs, &mut ds, threads);
                    for (i, &(p, w)) in group.iter().enumerate() {
                        for d in 0..d_model {
                            states[p][d] += w * ds[i][d];
                        }
                    }
                }
            }
        } else {
            let mut g_buf = vec![0.0f32; d_exp_ff];
            let mut u_buf = vec![0.0f32; d_exp_ff];
            let mut d_buf = vec![0.0f32; d_model];
            for p in 0..n_prompt {
                let eids: Vec<u32> = tok_routing[p].iter().map(|x| x.0).collect();
                let slots = cache.ensure_experts(l as u32, lw, next_lw, &eids, false)?;
                for (&(_, w), &slot) in tok_routing[p].iter().zip(slots.iter()) {
                    let (w_gate, w_up, w_down) = cache.expert_slices(slot);
                    matvec(w_gate, d_exp_ff, d_model, lw.gate_type, &f_norms[p], &mut g_buf, threads);
                    matvec(w_up, d_exp_ff, d_model, lw.up_type, &f_norms[p], &mut u_buf, threads);
                    for j in 0..d_exp_ff {
                        g_buf[j] = silu(g_buf[j]) * u_buf[j];
                    }
                    matvec(w_down, d_model, d_exp_ff, lw.down_type, &g_buf, &mut d_buf, threads);
                    for d in 0..d_model {
                        states[p][d] += w * d_buf[d];
                    }
                }
            }
        }
    }

    let mut x_cur = states.pop().unwrap();
    let mut x_norm = vec![0.0f32; d_model];
    rmsnorm(&x_cur, &out_norm, eps, &mut x_norm);
    let mut logits = vec![0.0f32; vocab_size];
    matvec(&out_bytes, vocab_size, d_model, out_type, &x_norm, &mut logits, threads);
    let mut next_tok = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap_or(tok.eos_id);

    let prefill_sec = t_prefill0.elapsed().as_secs_f64().max(1e-6);
    let ttft_ms = prefill_sec * 1000.0;
    let prefill_tps = n_prompt as f64 / prefill_sec;
    let prefill_hit_pct = if cache.lookups > 0 {
        (cache.hits as f64 / cache.lookups as f64) * 100.0
    } else {
        0.0
    };
    let nvme_mb_total_prefill = cache.nvme_bytes as f64 / (1024.0 * 1024.0);
    let prefill_lookups = cache.lookups;
    let prefill_hits = cache.hits;

    cache.reset_stats();

    // ===== DECODE STAGE =====
    let mut generated_ids: Vec<u32> = Vec::with_capacity(max_gen);
    if next_tok != tok.eos_id {
        generated_ids.push(next_tok);
    }

    let t_dec0 = Instant::now();
    let mut q_buf = vec![0.0f32; q_dim];
    let mut k_buf = vec![0.0f32; kv_dim];
    let mut v_buf = vec![0.0f32; kv_dim];
    let mut gate_buf = vec![0.0f32; q_dim];
    let mut attn_out = vec![0.0f32; q_dim];
    let mut o_buf = vec![0.0f32; d_model];
    let mut r_logits = vec![0.0f32; n_exp];
    let mut exp_outs: Vec<Vec<f32>> = vec![vec![0.0f32; d_model]; top_k];
    let use_vnni = has_avx512_vnni();

    let mut pos = n_prompt;
    while generated_ids.len() < max_gen && next_tok != tok.eos_id && pos < max_ctx {
        if generated_ids.len() % 12 == 0 {
            cache.decay_frequencies();
        }
        let r_idx = (next_tok as usize).min(vocab_size - 1);
        loader.read_unbuffered_into(
            embd_abs_offset + (r_idx as u64) * (embd_stride as u64),
            &mut embd_row_scratch,
            &mut embd_staging,
        )?;
        dequant_row(&embd_row_scratch, embd_type, &mut x_cur);

        for l in 0..n_layers {
            let lw = &layers[l];
            let next_lw = layers.get(l + 1);
            rmsnorm(&x_cur, &lw.attn_norm, eps, &mut x_norm);
            matvec(&lw.attn_q, q_dim, d_model, lw.attn_q_type, &x_norm, &mut q_buf, threads);
            matvec(&lw.attn_k, kv_dim, d_model, lw.attn_k_type, &x_norm, &mut k_buf, threads);
            matvec(&lw.attn_v, kv_dim, d_model, lw.attn_v_type, &x_norm, &mut v_buf, threads);

            if let Some(ref qn) = lw.attn_q_norm {
                for h in 0..n_head {
                    rmsnorm_inplace(&mut q_buf[h * head_dim..(h + 1) * head_dim], qn, eps);
                }
            }
            if let Some(ref kn) = lw.attn_k_norm {
                for kh in 0..n_head_kv {
                    rmsnorm_inplace(&mut k_buf[kh * head_dim..(kh + 1) * head_dim], kn, eps);
                }
            }
            rope_neox_inplace(&mut q_buf, n_head, head_dim, pos, freq_base);
            rope_neox_inplace(&mut k_buf, n_head_kv, head_dim, pos, freq_base);

            k_cache[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k_buf);
            v_cache[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v_buf);

            attn_out.fill(0.0);
            let mut scores = vec![0.0f32; pos + 1];
            for h in 0..n_head {
                let kh = h / gqa_ratio;
                let q_vec = &q_buf[h * head_dim..(h + 1) * head_dim];
                for t in 0..=pos {
                    let k_vec = &k_cache[l][t * kv_dim + kh * head_dim..t * kv_dim + (kh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    scores[t] = dot * inv_sqrt_hd;
                }
                softmax_inplace(&mut scores);
                let out_h = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                for t in 0..=pos {
                    let w = scores[t];
                    let v_vec = &v_cache[l][t * kv_dim + kh * head_dim..t * kv_dim + (kh + 1) * head_dim];
                    for d in 0..head_dim {
                        out_h[d] += w * v_vec[d];
                    }
                }
            }

            if let Some((ref wg, wg_type)) = lw.attn_gate {
                matvec(wg, q_dim, d_model, wg_type, &x_norm, &mut gate_buf, threads);
                for j in 0..q_dim {
                    attn_out[j] *= sigmoid(gate_buf[j]);
                }
            }

            matvec(&lw.attn_output, d_model, q_dim, lw.attn_output_type, &attn_out, &mut o_buf, threads);
            for d in 0..d_model {
                x_cur[d] += o_buf[d];
            }

            rmsnorm(&x_cur, &lw.ffn_norm, eps, &mut x_norm);

            if let Some(ref df) = lw.leading_dense_ffn {
                let mut g = vec![0.0f32; df.ffn_dim];
                let mut u = vec![0.0f32; df.ffn_dim];
                let mut d_out = vec![0.0f32; d_model];
                matvec(&df.gate, df.ffn_dim, d_model, df.gate_type, &x_norm, &mut g, threads);
                matvec(&df.up, df.ffn_dim, d_model, df.up_type, &x_norm, &mut u, threads);
                for j in 0..df.ffn_dim {
                    g[j] = silu(g[j]) * u[j];
                }
                matvec(&df.down, d_model, df.ffn_dim, df.down_type, &g, &mut d_out, threads);
                for d in 0..d_model {
                    x_cur[d] += d_out[d];
                }
                continue;
            }

            if let Some(ref sf) = lw.shared_exp_ffn {
                let mut g = vec![0.0f32; sf.ffn_dim];
                let mut u = vec![0.0f32; sf.ffn_dim];
                let mut d_out = vec![0.0f32; d_model];
                matvec(&sf.gate, sf.ffn_dim, d_model, sf.gate_type, &x_norm, &mut g, threads);
                matvec(&sf.up, sf.ffn_dim, d_model, sf.up_type, &x_norm, &mut u, threads);
                for j in 0..sf.ffn_dim {
                    g[j] = silu(g[j]) * u[j];
                }
                matvec(&sf.down, d_model, sf.ffn_dim, sf.down_type, &g, &mut d_out, threads);
                for d in 0..d_model {
                    x_cur[d] += d_out[d];
                }
            }

            matvec(&lw.router, n_exp, d_model, lw.router_type, &x_norm, &mut r_logits, 1);
            let idx_w = route_topk(
                &mut r_logits,
                lw.exp_probs_b.as_deref(),
                plan.expert_gating_func,
                plan.expert_weights_norm,
                plan.expert_weights_scale,
                top_k,
            );
            let eids: Vec<u32> = idx_w.iter().map(|x| x.0).collect();

            let slots = cache.ensure_experts(l as u32, lw, next_lw, &eids, true)?;
            let q8_x = quantize_row_q8_k(&x_norm);
            let exp_slices: Vec<(&[u8], &[u8], &[u8])> =
                slots.iter().map(|&sl| cache.expert_slices(sl)).collect();
            let out_ptrs: Vec<usize> = exp_outs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
            let g_stride = row_stride_bytes(d_model, lw.gate_type);
            let u_stride = row_stride_bytes(d_model, lw.up_type);
            let d_stride = row_stride_bytes(d_exp_ff, lw.down_type);

            parallel_for_range(top_k, 2, threads, |e0, e1| {
                let mut g_loc = vec![0.0f32; d_exp_ff];
                for e in e0..e1 {
                    let (w_gate, w_up, w_down) = exp_slices[e];
                    if use_vnni && lw.gate_type == GGML_TYPE_Q4_K && lw.up_type == GGML_TYPE_Q4_K {
                        unsafe {
                            for r in 0..d_exp_ff {
                                let gv = dot_q4_k_q8_k_vnni(&w_gate[r * g_stride..(r + 1) * g_stride], &q8_x);
                                let uv = dot_q4_k_q8_k_vnni(&w_up[r * u_stride..(r + 1) * u_stride], &q8_x);
                                g_loc[r] = silu(gv) * uv;
                            }
                        }
                    } else {
                        for r in 0..d_exp_ff {
                            let gv = dot_row(&w_gate[r * g_stride..(r + 1) * g_stride], &x_norm, lw.gate_type);
                            let uv = dot_row(&w_up[r * u_stride..(r + 1) * u_stride], &x_norm, lw.up_type);
                            g_loc[r] = silu(gv) * uv;
                        }
                    }
                    let dst = out_ptrs[e] as *mut f32;
                    if use_vnni && (lw.down_type == GGML_TYPE_Q4_K || lw.down_type == GGML_TYPE_Q6_K) {
                        let q8_mid = quantize_row_q8_k(&g_loc);
                        unsafe {
                            if lw.down_type == GGML_TYPE_Q4_K {
                                for r in 0..d_model {
                                    *dst.add(r) =
                                        dot_q4_k_q8_k_vnni(&w_down[r * d_stride..(r + 1) * d_stride], &q8_mid);
                                }
                            } else {
                                for r in 0..d_model {
                                    *dst.add(r) =
                                        dot_q6_k_q8_k_vnni(&w_down[r * d_stride..(r + 1) * d_stride], &q8_mid);
                                }
                            }
                        }
                    } else {
                        unsafe {
                            for r in 0..d_model {
                                *dst.add(r) =
                                    dot_row(&w_down[r * d_stride..(r + 1) * d_stride], &g_loc, lw.down_type);
                            }
                        }
                    }
                }
            });

            for (e, &(_, w)) in idx_w.iter().enumerate() {
                let eo = &exp_outs[e];
                for d in 0..d_model {
                    x_cur[d] += w * eo[d];
                }
            }
        }

        rmsnorm(&x_cur, &out_norm, eps, &mut x_norm);
        matvec(&out_bytes, vocab_size, d_model, out_type, &x_norm, &mut logits, threads);
        next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(tok.eos_id);
        pos += 1;
        if next_tok == tok.eos_id {
            break;
        }
        generated_ids.push(next_tok);
    }

    let dec_steps = generated_ids.len().saturating_sub(1);
    let dec_sec = t_dec0.elapsed().as_secs_f64().max(1e-6);
    let decode_tps = if dec_steps > 0 { dec_steps as f64 / dec_sec } else { 0.0 };
    let decode_hit_pct = if cache.lookups > 0 {
        (cache.hits as f64 / cache.lookups as f64) * 100.0
    } else {
        0.0
    };
    let tot_lookups = prefill_lookups + cache.lookups;
    let tot_hits = prefill_hits + cache.hits;
    let cache_hit_pct = if tot_lookups > 0 {
        (tot_hits as f64 / tot_lookups as f64) * 100.0
    } else {
        0.0
    };
    let nvme_mb_per_decode_tok = if dec_steps > 0 {
        (cache.nvme_bytes as f64 / (1024.0 * 1024.0)) / (dec_steps as f64)
    } else {
        0.0
    };
    let mem = get_process_memory();
    let sys_after = get_system_memory();

    Ok(MoeInferenceReport {
        mode: mode.label(),
        architecture: plan.architecture.clone(),
        effective_ram_budget_gb: ram_budget_gb,
        nvme_offload_pct,
        sys_ram_before_pct: sys_before.used_pct,
        sys_ram_after_pct: sys_after.used_pct,
        load_ms,
        prompt_tokens: n_prompt,
        gen_tokens: generated_ids.len(),
        ttft_ms,
        prefill_tps,
        decode_tps,
        cache_hit_pct,
        prefill_hit_pct,
        decode_hit_pct,
        nvme_mb_per_decode_tok,
        nvme_mb_total_prefill,
        prefetch_hits: cache.prefetch_hits,
        prefetch_wasted_mb: cache.prefetch_wasted_bytes as f64 / (1024.0 * 1024.0),
        private_ram_mb: mem.private_mb,
        peak_ws_mb: mem.peak_working_set_mb,
        ram_slots: num_slots,
        total_experts,
        generated_text: tok.decode(&generated_ids),
    })
}
