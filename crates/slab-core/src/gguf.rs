// Native GGUF v2/v3 Binary Parser + Automatic Dense Core / MoE Expert Classifier
// Strictly read-only. Verified against ggml-org/llama.cpp ggml.h enum ggml_type.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct FileSlice {
    pub abs_offset: u64,
    pub size_bytes: u64,
    pub aligned_offset: u64,
    pub aligned_len: u64,
    pub head_pad: usize,
}

impl FileSlice {
    pub fn new(abs_offset: u64, size_bytes: u64) -> Self {
        let sector: u64 = 4096;
        let aligned_offset = (abs_offset / sector) * sector;
        let head_pad = (abs_offset - aligned_offset) as usize;
        let end = abs_offset + size_bytes;
        let aligned_end = ((end + sector - 1) / sector) * sector;
        let aligned_len = aligned_end - aligned_offset;
        Self {
            abs_offset,
            size_bytes,
            aligned_offset,
            aligned_len,
            head_pad,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub rel_offset: u64,
    pub abs_offset: u64,
    pub size_bytes: u64,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct ExpertUnit {
    pub layer: u32,
    pub expert_id: u32,
    pub slices: Vec<FileSlice>,
    pub total_bytes: u64,
    pub total_aligned_bytes: u64,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct GgufModelPlan {
    pub path: String,
    pub file_size_bytes: u64,
    pub gguf_version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub architecture: String,
    pub model_name: String,
    pub block_count: u32,
    pub context_length: u32,
    pub embedding_length: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_shared_count: u32,
    pub is_moe: bool,
    pub tensor_count: usize,
    pub dense_core_bytes: u64,
    pub dense_tensor_count: usize,
    pub routed_expert_bytes: u64,
    pub routed_tensor_count: usize,
    pub expert_units: Vec<ExpertUnit>,
    pub expert_unit_max_bytes: u64,
    pub expert_unit_max_aligned_bytes: u64,
    pub primary_expert_ggml_type: String,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub ffn_length: u32,
    pub expert_ffn_length: u32,
    pub leading_dense_block_count: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub expert_gating_func: u32,
    pub logit_scale: f32,
    pub final_logit_softcapping: f32,
    pub swa_pattern: Vec<bool>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

pub fn ggml_type_info(t: u32) -> (&'static str, u64, u64) {
    // Returns (name, block_elements, block_bytes) verified from ggml/include/ggml.h
    match t {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", 256, 54),
        35 => ("TQ2_0", 256, 66),
        39 => ("MXFP4", 32, 17),
        _ => ("UNKNOWN", 1, 2),
    }
}

fn tensor_size_bytes(dims: &[u64], ggml_type: u32) -> u64 {
    if dims.is_empty() {
        return 0;
    }
    let (_, blck_size, type_size) = ggml_type_info(ggml_type);
    let n0 = dims[0];
    let row_bytes = ((n0 + blck_size - 1) / blck_size) * type_size;
    let rest: u64 = dims[1..].iter().copied().product::<u64>().max(1);
    row_bytes.saturating_mul(rest)
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}

fn read_gguf_string<R: Read + Seek>(r: &mut R, keep_max: usize) -> Result<String, String> {
    let len = read_u64(r)?;
    if len > 64 * 1024 * 1024 {
        return Err(format!("GGUF string too large: {len}"));
    }
    let keep = (len as usize).min(keep_max);
    let mut buf = vec![0u8; keep];
    if keep > 0 {
        r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    }
    let rem = len as usize - keep;
    if rem > 0 {
        r.seek(SeekFrom::Current(rem as i64)).map_err(|e| e.to_string())?;
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

#[derive(Clone, Debug)]
enum MetaVal {
    U64(u64),
    F64(f64),
    Str(String),
    BoolVec(Vec<bool>),
    Skipped,
}

fn read_or_skip_value<R: Read + Seek>(r: &mut R, vtype: u32, keep: bool) -> Result<MetaVal, String> {
    match vtype {
        0 => {
            let v = read_u8(r)?;
            Ok(if keep { MetaVal::U64(v as u64) } else { MetaVal::Skipped })
        }
        1 => {
            let v = read_u8(r)? as i8;
            Ok(if keep { MetaVal::U64(v.max(0) as u64) } else { MetaVal::Skipped })
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(if keep { MetaVal::U64(u16::from_le_bytes(b) as u64) } else { MetaVal::Skipped })
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(if keep { MetaVal::U64(i16::from_le_bytes(b).max(0) as u64) } else { MetaVal::Skipped })
        }
        4 => {
            let v = read_u32(r)?;
            Ok(if keep { MetaVal::U64(v as u64) } else { MetaVal::Skipped })
        }
        5 => {
            let v = read_i32(r)?;
            Ok(if keep { MetaVal::U64(v.max(0) as u64) } else { MetaVal::Skipped })
        }
        6 => {
            let v = read_f32(r)?;
            Ok(if keep { MetaVal::F64(v as f64) } else { MetaVal::Skipped })
        }
        7 => {
            let v = read_u8(r)?;
            Ok(if keep { MetaVal::U64(v as u64) } else { MetaVal::Skipped })
        }
        8 => {
            if keep {
                Ok(MetaVal::Str(read_gguf_string(r, 512)?))
            } else {
                let len = read_u64(r)?;
                if len > 64 * 1024 * 1024 {
                    return Err(format!("GGUF skipped string too large: {len}"));
                }
                r.seek(SeekFrom::Current(len as i64)).map_err(|e| e.to_string())?;
                Ok(MetaVal::Skipped)
            }
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > 2_000_000 {
                return Err(format!("GGUF array count exceeds bound: {count}"));
            }
            if let Some(sz) = scalar_size(elem_type) {
                // If keeping a tiny array of u32/u64 (like per-layer head_count_kv), grab first value
                if keep && count > 0 && count <= 256 && (elem_type == 4 || elem_type == 5) {
                    let first = read_u32(r)?;
                    let rem = (count - 1) * sz;
                    if rem > 0 {
                        r.seek(SeekFrom::Current(rem as i64)).map_err(|e| e.to_string())?;
                    }
                    return Ok(MetaVal::U64(first as u64));
                }
                if keep && count > 0 && count <= 256 && elem_type == 7 {
                    let mut bv = Vec::with_capacity(count as usize);
                    for _ in 0..count {
                        bv.push(read_u8(r)? != 0);
                    }
                    return Ok(MetaVal::BoolVec(bv));
                }
                let total = sz.checked_mul(count).ok_or("array overflow")?;
                r.seek(SeekFrom::Current(total as i64)).map_err(|e| e.to_string())?;
                return Ok(MetaVal::Skipped);
            }
            for _ in 0..count {
                let _ = read_or_skip_value(r, elem_type, false)?;
            }
            Ok(MetaVal::Skipped)
        }
        10 => {
            let v = read_u64(r)?;
            Ok(if keep { MetaVal::U64(v) } else { MetaVal::Skipped })
        }
        11 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(if keep { MetaVal::U64(i64::from_le_bytes(b).max(0) as u64) } else { MetaVal::Skipped })
        }
        12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(if keep { MetaVal::F64(f64::from_le_bytes(b)) } else { MetaVal::Skipped })
        }
        _ => Err(format!("Unknown GGUF value type {vtype}")),
    }
}

fn want_key(k: &str) -> bool {
    k.starts_with("general.")
        || k.ends_with(".block_count")
        || k.ends_with(".context_length")
        || k.ends_with(".embedding_length")
        || k.ends_with(".attention.head_count")
        || k.ends_with(".attention.head_count_kv")
        || k.ends_with(".attention.key_length")
        || k.ends_with(".attention.value_length")
        || k.ends_with(".attention.layer_norm_rms_epsilon")
        || k.ends_with(".rope.freq_base")
        || k.ends_with(".expert_count")
        || k.ends_with(".expert_used_count")
        || k.ends_with(".expert_shared_count")
        || k.ends_with(".feed_forward_length")
        || k.ends_with(".expert_feed_forward_length")
        || k.ends_with(".leading_dense_block_count")
        || k.ends_with(".expert_weights_scale")
        || k.ends_with(".expert_weights_norm")
        || k.ends_with(".expert_gating_func")
        || k.ends_with(".logit_scale")
        || k.ends_with(".final_logit_softcapping")
        || k.ends_with(".attention.sliding_window_pattern")
}

fn parse_layer_idx(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse::<u32>().ok()
}

fn parse_split_expert_idx(name: &str) -> Option<u32> {
    // e.g. blk.0.ffn_gate.12.weight
    let parts: Vec<&str> = name.split('.').collect();
    if parts.len() >= 5 && parts[0] == "blk" && parts[2].starts_with("ffn_") && !parts[2].contains("shexp") {
        if let Ok(eid) = parts[3].parse::<u32>() {
            return Some(eid);
        }
    }
    None
}

fn is_packed_routed_expert(name: &str) -> bool {
    // Matches blk.L.ffn_gate_exps.weight, ffn_up_exps.weight, ffn_down_exps.weight, ffn_gate_up_exps.weight
    // Excludes shared experts (shexp) and router weights (ffn_gate_inp)
    name.contains("_exps.") && !name.contains("shexp") && !name.contains("gate_inp")
}

pub fn parse_gguf_plan(path: &str) -> Result<GgufModelPlan, String> {
    let f = File::open(path).map_err(|e| format!("Cannot open {path}: {e}"))?;
    let file_size_bytes = f.metadata().map_err(|e| e.to_string())?.len();
    let mut r = BufReader::with_capacity(256 * 1024, f);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err("Invalid GGUF magic header".into());
    }
    let gguf_version = read_u32(&mut r)?;
    if gguf_version < 2 || gguf_version > 3 {
        return Err(format!("Unsupported GGUF version {gguf_version}"));
    }
    let tensor_count = read_u64(&mut r)? as usize;
    let kv_count = read_u64(&mut r)? as usize;
    if tensor_count > 100_000 || kv_count > 10_000 {
        return Err(format!("GGUF header counts out of bounds: tensors={tensor_count} kv={kv_count}"));
    }

    let mut meta: BTreeMap<String, MetaVal> = BTreeMap::new();
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r, 256)?;
        let vtype = read_u32(&mut r)?;
        let keep = want_key(&key);
        let val = read_or_skip_value(&mut r, vtype, keep)?;
        if keep {
            meta.insert(key, val);
        }
    }

    let get_str = |k: &str| -> String {
        match meta.get(k) {
            Some(MetaVal::Str(s)) => s.clone(),
            _ => String::new(),
        }
    };
    let get_u32_suffix = |suffix: &str| -> u32 {
        for (k, v) in &meta {
            if k == suffix || k.ends_with(suffix) {
                if let MetaVal::U64(n) = v {
                    return *n as u32;
                }
            }
        }
        0
    };
    let get_f32_suffix = |suffix: &str, default_v: f32| -> f32 {
        for (k, v) in &meta {
            if k == suffix || k.ends_with(suffix) {
                if let MetaVal::F64(n) = v {
                    return *n as f32;
                }
            }
        }
        default_v
    };

    let architecture = get_str("general.architecture");
    let model_name = {
        let n = get_str("general.name");
        if n.is_empty() {
            std::path::Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".into())
        } else {
            n
        }
    };
    let alignment = match meta.get("general.alignment") {
        Some(MetaVal::U64(a)) if *a > 0 && (*a & (*a - 1)) == 0 => *a,
        _ => 32,
    };

    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut r, 256)?;
        let n_dims = read_u32(&mut r)? as usize;
        if n_dims > 8 {
            return Err(format!("Invalid tensor dims {n_dims} on {name}"));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut r)?);
        }
        let ggml_type = read_u32(&mut r)?;
        let rel_offset = read_u64(&mut r)?;
        let size_bytes = tensor_size_bytes(&dims, ggml_type);
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            rel_offset,
            abs_offset: 0,
            size_bytes,
        });
    }

    let pos_after_hdr = r.stream_position().map_err(|e| e.to_string())?;
    let data_offset = ((pos_after_hdr + alignment - 1) / alignment) * alignment;

    let mut dense_core_bytes: u64 = 0;
    let mut dense_tensor_count = 0usize;
    let mut routed_expert_bytes: u64 = 0;
    let mut routed_tensor_count = 0usize;
    let mut primary_expert_type: Option<u32> = None;

    // Map (layer, expert_id) -> list of FileSlice
    let mut expert_map: BTreeMap<(u32, u32), Vec<FileSlice>> = BTreeMap::new();
    let mut detected_max_layer = 0u32;
    let mut detected_max_expert = 0u32;

    for t in &mut tensors {
        t.abs_offset = data_offset + t.rel_offset;
        if let Some(layer) = parse_layer_idx(&t.name) {
            detected_max_layer = detected_max_layer.max(layer + 1);
            if is_packed_routed_expert(&t.name) && t.dims.len() >= 3 {
                let n_exp = t.dims[t.dims.len() - 1] as u32;
                if n_exp > 1 && t.size_bytes > 0 {
                    routed_expert_bytes += t.size_bytes;
                    routed_tensor_count += 1;
                    if primary_expert_type.is_none() {
                        primary_expert_type = Some(t.ggml_type);
                    }
                    detected_max_expert = detected_max_expert.max(n_exp);
                    let per_exp = t.size_bytes / (n_exp as u64);
                    for e in 0..n_exp {
                        let off = t.abs_offset + (e as u64) * per_exp;
                        expert_map
                            .entry((layer, e))
                            .or_default()
                            .push(FileSlice::new(off, per_exp));
                    }
                    continue;
                }
            }
            if let Some(eid) = parse_split_expert_idx(&t.name) {
                routed_expert_bytes += t.size_bytes;
                routed_tensor_count += 1;
                if primary_expert_type.is_none() {
                    primary_expert_type = Some(t.ggml_type);
                }
                detected_max_expert = detected_max_expert.max(eid + 1);
                expert_map
                    .entry((layer, eid))
                    .or_default()
                    .push(FileSlice::new(t.abs_offset, t.size_bytes));
                continue;
            }
        }
        dense_core_bytes += t.size_bytes;
        dense_tensor_count += 1;
    }

    let mut expert_units = Vec::with_capacity(expert_map.len());
    let mut expert_unit_max_bytes: u64 = 0;
    let mut expert_unit_max_aligned_bytes: u64 = 0;
    for ((layer, expert_id), slices) in expert_map {
        let total_bytes: u64 = slices.iter().map(|s| s.size_bytes).sum();
        let total_aligned_bytes: u64 = slices.iter().map(|s| s.aligned_len).sum();
        expert_unit_max_bytes = expert_unit_max_bytes.max(total_bytes);
        expert_unit_max_aligned_bytes = expert_unit_max_aligned_bytes.max(total_aligned_bytes);
        expert_units.push(ExpertUnit {
            layer,
            expert_id,
            slices,
            total_bytes,
            total_aligned_bytes,
        });
    }

    let block_count = get_u32_suffix(".block_count").max(detected_max_layer);
    let expert_count = get_u32_suffix(".expert_count").max(detected_max_expert);
    let expert_used_count = {
        let v = get_u32_suffix(".expert_used_count");
        if v > 0 { v } else if expert_count > 0 { 2 } else { 0 }
    };
    let expert_shared_count = get_u32_suffix(".expert_shared_count");
    let context_length = get_u32_suffix(".context_length");
    let embedding_length = get_u32_suffix(".embedding_length");
    let head_count = get_u32_suffix(".attention.head_count");
    let head_count_kv = {
        let kv = get_u32_suffix(".attention.head_count_kv");
        if kv > 0 { kv } else { head_count }
    };
    let key_length = {
        let kl = get_u32_suffix(".attention.key_length");
        if kl > 0 {
            kl
        } else if head_count > 0 {
            embedding_length / head_count
        } else {
            128
        }
    };
    let value_length = {
        let vl = get_u32_suffix(".attention.value_length");
        if vl > 0 { vl } else { key_length }
    };

    let is_moe = expert_count > 1 && !expert_units.is_empty();
    let primary_expert_ggml_type = primary_expert_type
        .map(|t| ggml_type_info(t).0.to_string())
        .unwrap_or_else(|| "NONE".into());

    let rms_eps = get_f32_suffix(".attention.layer_norm_rms_epsilon", 1e-6);
    let rope_freq_base = get_f32_suffix(".rope.freq_base", 10_000_000.0);
    let ffn_length = get_u32_suffix(".feed_forward_length");
    let expert_ffn_length = get_u32_suffix(".expert_feed_forward_length");
    let leading_dense_block_count = get_u32_suffix(".leading_dense_block_count");
    let expert_weights_scale = get_f32_suffix(".expert_weights_scale", 1.0);
    let expert_weights_norm = {
        let mut res = true;
        for (k, v) in &meta {
            if k.ends_with(".expert_weights_norm") {
                if let MetaVal::U64(n) = v {
                    res = *n != 0;
                }
            }
        }
        res
    };
    let expert_gating_func = {
        let g = get_u32_suffix(".expert_gating_func");
        if g > 0 { g } else { 1 }
    };
    let logit_scale = get_f32_suffix(".logit_scale", 1.0);
    let final_logit_softcapping = get_f32_suffix(".final_logit_softcapping", 0.0);
    let swa_pattern = {
        let mut res = Vec::new();
        for (k, v) in &meta {
            if k.ends_with(".attention.sliding_window_pattern") {
                if let MetaVal::BoolVec(bv) = v {
                    res = bv.clone();
                }
            }
        }
        res
    };
    let mut tensor_map = BTreeMap::new();
    for t in tensors {
        tensor_map.insert(t.name.clone(), t);
    }

    Ok(GgufModelPlan {
        path: path.to_string(),
        file_size_bytes,
        gguf_version,
        alignment,
        data_offset,
        architecture,
        model_name,
        block_count,
        context_length,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        expert_count,
        expert_used_count,
        expert_shared_count,
        is_moe,
        tensor_count,
        dense_core_bytes,
        dense_tensor_count,
        routed_expert_bytes,
        routed_tensor_count,
        expert_units,
        expert_unit_max_bytes,
        expert_unit_max_aligned_bytes,
        primary_expert_ggml_type,
        rms_eps,
        rope_freq_base,
        ffn_length,
        expert_ffn_length,
        leading_dense_block_count,
        expert_weights_scale,
        expert_weights_norm,
        expert_gating_func,
        logit_scale,
        final_logit_softcapping,
        swa_pattern,
        tensors: tensor_map,
    })
}
