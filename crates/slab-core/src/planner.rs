// Automatic RAM + NVMe Placement Planner
// Reads Phase 1 profiles/hardware_profile.json and computes exact deterministic tiering.

use crate::gguf::GgufModelPlan;
use std::fs;

#[derive(Clone, Debug)]
pub struct HardwareSpec {
    pub ram_total_gb: f64,
    pub ram_read_4t_gbs: f64,
    pub drive_d_best_mbs: f64,
    pub drive_d_sustained_mbs: f64,
    pub drive_e_best_mbs: f64,
    pub dual_drive_viable: bool,
    pub ioring_available: bool,
}

impl Default for HardwareSpec {
    fn default() -> Self {
        Self {
            ram_total_gb: 31.39,
            ram_read_4t_gbs: 34.47,
            drive_d_best_mbs: 1850.29,
            drive_d_sustained_mbs: 1571.0,
            drive_e_best_mbs: 958.32,
            dual_drive_viable: false,
            ioring_available: true,
        }
    }
}

fn extract_json_f64(text: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let colon = rest.find(':')?;
    let val_part = rest[colon + 1..].trim_start();
    let end = val_part
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(val_part.len());
    val_part[..end].parse::<f64>().ok()
}

pub fn load_hardware_spec(profile_path: Option<&str>) -> HardwareSpec {
    let mut hw = HardwareSpec::default();
    let Some(path) = profile_path else {
        return hw;
    };
    let Ok(txt) = fs::read_to_string(path) else {
        return hw;
    };
    if let Some(v) = extract_json_f64(&txt, "total_gb") {
        hw.ram_total_gb = v;
    }
    if let Some(v) = extract_json_f64(&txt, "read_4t_gbs") {
        hw.ram_read_4t_gbs = v;
    }
    if let Some(v) = extract_json_f64(&txt, "bestExpertIoMbs") {
        hw.drive_d_best_mbs = v;
    }
    if let Some(v) = extract_json_f64(&txt, "e_solo_ov8_mbs") {
        if v > 0.0 {
            hw.drive_e_best_mbs = v.max(hw.drive_e_best_mbs);
        }
    }
    hw.dual_drive_viable = txt.contains("\"dualDriveViable\": true");
    hw.ioring_available = txt.contains("\"available\": true");
    hw
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct PlacementPlan {
    pub storage_mode: String,
    pub selected_drive: String,
    pub selected_io_engine: String,
    pub effective_ssd_mbs: f64,
    pub ram_budget_mb: f64,
    pub dense_core_mb: f64,
    pub kv_cache_mb: f64,
    pub runtime_scratch_mb: f64,
    pub expert_pool_budget_mb: f64,
    pub routed_total_mb: f64,
    pub expert_unit_mb: f64,
    pub expert_unit_aligned_mb: f64,
    pub total_expert_units: usize,
    pub ram_expert_slots: usize,
    pub ram_expert_coverage_pct: f64,
    pub active_bytes_per_token_mb: f64,
    pub io_ceiling_0pct_hit: f64,
    pub io_ceiling_50pct_hit: f64,
    pub io_ceiling_75pct_hit: f64,
    pub io_ceiling_85pct_hit: f64,
}

pub fn build_placement_plan(
    model: &GgufModelPlan,
    hw: &HardwareSpec,
    ram_budget_gb: f64,
    ctx_length: u32,
    kv_quant: &str,
) -> PlacementPlan {
    let mib = 1024.0 * 1024.0;
    let ram_budget_mb = ram_budget_gb * 1024.0;
    let dense_core_mb = model.dense_core_bytes as f64 / mib;
    let routed_total_mb = model.routed_expert_bytes as f64 / mib;

    // Exact KV cache estimate: 2 (K+V) * layers * n_head_kv * head_dim * ctx * bytes_per_elem
    let kv_bpe = match kv_quant.to_lowercase().as_str() {
        "q4_0" | "q4_1" => 0.5625,
        "q8_0" => 1.0625,
        "f16" | "bf16" => 2.0,
        _ => 1.0625,
    };
    let head_dim = ((model.key_length + model.value_length) as f64 / 2.0).max(64.0);
    let kv_bytes = 2.0
        * (model.block_count.max(1) as f64)
        * (model.head_count_kv.max(1) as f64)
        * head_dim
        * (ctx_length.max(512) as f64)
        * kv_bpe;
    let kv_cache_mb = kv_bytes / mib;
    let runtime_scratch_mb = 320.0;

    let selected_drive = if model.path.to_uppercase().starts_with("E:") {
        "E".to_string()
    } else {
        "D".to_string()
    };
    let (selected_io_engine, effective_ssd_mbs) = if selected_drive == "E" {
        (
            if hw.ioring_available {
                "ioring_1mb_q16".to_string()
            } else {
                "overlapped_1mb_q16".to_string()
            },
            hw.drive_e_best_mbs,
        )
    } else {
        ("overlapped_1mb_q8".to_string(), hw.drive_d_sustained_mbs)
    };

    let fixed_ram_mb = dense_core_mb + kv_cache_mb + runtime_scratch_mb;
    let expert_pool_budget_mb = (ram_budget_mb - fixed_ram_mb).max(0.0);
    let expert_unit_mb = model.expert_unit_max_bytes as f64 / mib;
    let expert_unit_aligned_mb = model.expert_unit_max_aligned_bytes as f64 / mib;
    let total_expert_units = model.expert_units.len();

    let (storage_mode, ram_expert_slots, ram_expert_coverage_pct, active_bytes_per_token_mb) =
        if !model.is_moe {
            let total_mb = dense_core_mb + kv_cache_mb + runtime_scratch_mb;
            let mode = if total_mb <= ram_budget_mb {
                "FULL_RAM_DENSE"
            } else {
                "DENSE_NVME_OVERFLOW"
            };
            let overflow_mb = (total_mb - ram_budget_mb).max(0.0);
            (mode.to_string(), 0usize, 0.0, overflow_mb)
        } else if fixed_ram_mb + routed_total_mb <= ram_budget_mb {
            let active_mb = (model.block_count as f64)
                * (model.expert_used_count.max(1) as f64)
                * expert_unit_mb;
            ("FULL_RAM_MOE".to_string(), total_expert_units, 100.0, active_mb)
        } else {
            let slot_mb = expert_unit_aligned_mb.max(0.01);
            let slots = ((expert_pool_budget_mb / slot_mb).floor() as usize).min(total_expert_units);
            let cov = if total_expert_units > 0 {
                (slots as f64 / total_expert_units as f64) * 100.0
            } else {
                0.0
            };
            let active_mb = (model.block_count as f64)
                * (model.expert_used_count.max(1) as f64)
                * expert_unit_aligned_mb;
            ("HYBRID_RAM_NVME_MOE".to_string(), slots, cov, active_mb)
        };

    let ceiling = |hit_rate: f64| -> f64 {
        let miss_mb = active_bytes_per_token_mb * (1.0 - hit_rate);
        if miss_mb <= 0.01 {
            999.0
        } else {
            effective_ssd_mbs / miss_mb
        }
    };

    PlacementPlan {
        storage_mode,
        selected_drive,
        selected_io_engine,
        effective_ssd_mbs,
        ram_budget_mb,
        dense_core_mb,
        kv_cache_mb,
        runtime_scratch_mb,
        expert_pool_budget_mb,
        routed_total_mb,
        expert_unit_mb,
        expert_unit_aligned_mb,
        total_expert_units,
        ram_expert_slots,
        ram_expert_coverage_pct,
        active_bytes_per_token_mb,
        io_ceiling_0pct_hit: ceiling(0.0),
        io_ceiling_50pct_hit: ceiling(0.50),
        io_ceiling_75pct_hit: ceiling(0.75),
        io_ceiling_85pct_hit: ceiling(0.85),
    }
}
