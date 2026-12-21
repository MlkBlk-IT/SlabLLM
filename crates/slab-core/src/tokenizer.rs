// Pure-Rust GGUF Tokenizer (supports GPT-2 byte-level BPE for Qwen3 & SentencePiece Llama for Nanbeige)
// Reads tokenizer.ggml.* directly from the GGUF file (read-only, zero external crates).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

pub struct GgufTokenizer {
    pub model_kind: String, // "gpt2" or "llama"
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges_rank: HashMap<(String, String), usize>,
    pub scores: Vec<f32>,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub add_bos: bool,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::new();
    for b in 33u32..=126 {
        bs.push(b);
    }
    for b in 161u32..=172 {
        bs.push(b);
    }
    for b in 174u32..=255 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap_or('?');
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

fn r_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn r_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn r_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn r_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}
fn r_str<R: Read>(r: &mut R) -> Result<String, String> {
    let n = r_u64(r)? as usize;
    if n > 64 * 1024 * 1024 {
        return Err(format!("Tokenizer string too large: {n}"));
    }
    let mut buf = vec![0u8; n];
    if n > 0 {
        r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}
fn scalar_sz(vt: u32) -> Option<u64> {
    match vt {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}
fn skip_val<R: Read + Seek>(r: &mut R, vt: u32) -> Result<(), String> {
    if let Some(sz) = scalar_sz(vt) {
        r.seek(SeekFrom::Current(sz as i64)).map_err(|e| e.to_string())?;
        return Ok(());
    }
    if vt == 8 {
        let n = r_u64(r)?;
        r.seek(SeekFrom::Current(n as i64)).map_err(|e| e.to_string())?;
        return Ok(());
    }
    if vt == 9 {
        let et = r_u32(r)?;
        let cnt = r_u64(r)?;
        if let Some(sz) = scalar_sz(et) {
            r.seek(SeekFrom::Current((sz * cnt) as i64)).map_err(|e| e.to_string())?;
            return Ok(());
        }
        for _ in 0..cnt {
            skip_val(r, et)?;
        }
        return Ok(());
    }
    Err(format!("Unknown vt {vt}"))
}

impl GgufTokenizer {
    pub fn load_from_gguf(path: &str) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        let mut r = BufReader::with_capacity(512 * 1024, f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"GGUF" {
            return Err("Invalid GGUF".into());
        }
        let _ver = r_u32(&mut r)?;
        let _nt = r_u64(&mut r)?;
        let nkv = r_u64(&mut r)?;

        let mut model_kind = "gpt2".to_string();
        let mut vocab: Vec<String> = Vec::new();
        let mut merges_rank: HashMap<(String, String), usize> = HashMap::new();
        let mut scores: Vec<f32> = Vec::new();
        let mut bos_id: Option<u32> = None;
        let mut eos_id: u32 = 2;
        let mut add_bos = false;

        for _ in 0..nkv {
            let key = r_str(&mut r)?;
            let vt = r_u32(&mut r)?;
            match key.as_str() {
                "tokenizer.ggml.model" if vt == 8 => {
                    model_kind = r_str(&mut r)?;
                }
                "tokenizer.ggml.bos_token_id" if vt == 4 => {
                    bos_id = Some(r_u32(&mut r)?);
                }
                "tokenizer.ggml.eos_token_id" if vt == 4 => {
                    eos_id = r_u32(&mut r)?;
                }
                "tokenizer.ggml.add_bos_token" if vt == 7 => {
                    add_bos = r_u8(&mut r)? != 0;
                }
                "tokenizer.ggml.tokens" if vt == 9 => {
                    let et = r_u32(&mut r)?;
                    let cnt = r_u64(&mut r)? as usize;
                    if et == 8 {
                        vocab = Vec::with_capacity(cnt);
                        for _ in 0..cnt {
                            vocab.push(r_str(&mut r)?);
                        }
                    } else {
                        for _ in 0..cnt {
                            skip_val(&mut r, et)?;
                        }
                    }
                }
                "tokenizer.ggml.merges" if vt == 9 => {
                    let et = r_u32(&mut r)?;
                    let cnt = r_u64(&mut r)? as usize;
                    if et == 8 {
                        merges_rank.reserve(cnt);
                        for rank in 0..cnt {
                            let line = r_str(&mut r)?;
                            if let Some((a, b)) = line.split_once(' ') {
                                merges_rank.insert((a.to_string(), b.to_string()), rank);
                            }
                        }
                    } else {
                        for _ in 0..cnt {
                            skip_val(&mut r, et)?;
                        }
                    }
                }
                "tokenizer.ggml.scores" if vt == 9 => {
                    let et = r_u32(&mut r)?;
                    let cnt = r_u64(&mut r)? as usize;
                    if et == 6 {
                        scores = Vec::with_capacity(cnt);
                        for _ in 0..cnt {
                            scores.push(r_f32(&mut r)?);
                        }
                    } else {
                        for _ in 0..cnt {
                            skip_val(&mut r, et)?;
                        }
                    }
                }
                _ => skip_val(&mut r, vt)?,
            }
        }

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, t) in vocab.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            model_kind,
            vocab,
            token_to_id,
            merges_rank,
            scores,
            bos_id,
            eos_id,
            add_bos,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    fn bpe_encode_chunk(&self, chunk_bytes: &[u8]) -> Vec<u32> {
        let mut syms: Vec<String> = chunk_bytes
            .iter()
            .map(|&b| self.byte_to_unicode[b as usize].to_string())
            .collect();
        while syms.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..syms.len() - 1 {
                if let Some(&rk) = self.merges_rank.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if rk < best_rank {
                        best_rank = rk;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", syms[idx], syms[idx + 1]);
            syms[idx] = merged;
            syms.remove(idx + 1);
        }
        let mut out = Vec::with_capacity(syms.len());
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            }
        }
        out
    }

    fn spm_encode(&self, text: &str) -> Vec<u32> {
        // SentencePiece style (▁ for space) + greedy score-guided BPE merges
        let prepared = format!("▁{}", text.replace(' ', "▁"));
        let mut syms: Vec<String> = prepared.chars().map(|c| c.to_string()).collect();
        while syms.len() >= 2 {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = None;
            for i in 0..syms.len() - 1 {
                let cand = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(&id) = self.token_to_id.get(&cand) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if sc > best_score {
                        best_score = sc;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", syms[idx], syms[idx + 1]);
            syms[idx] = merged;
            syms.remove(idx + 1);
        }
        let mut out = Vec::with_capacity(syms.len());
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            } else {
                for b in s.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&bid) = self.token_to_id.get(&hex) {
                        out.push(bid);
                    }
                }
            }
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos {
            if let Some(b) = self.bos_id {
                ids.push(b);
            }
        }
        if self.model_kind == "llama" {
            ids.extend(self.spm_encode(text));
            return ids;
        }
        // GPT-2 / Qwen2 BPE: split out known ChatML special tokens if present, then encode words
        let mut rest = text;
        while !rest.is_empty() {
            let mut found_special: Option<(usize, &str, u32)> = None;
            for sp in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"] {
                if let Some(pos) = rest.find(sp) {
                    if let Some(&id) = self.token_to_id.get(sp) {
                        if found_special.map_or(true, |(bp, _, _)| pos < bp) {
                            found_special = Some((pos, sp, id));
                        }
                    }
                }
            }
            if let Some((pos, sp, sp_id)) = found_special {
                if pos > 0 {
                    ids.extend(self.encode_gpt2_plain(&rest[..pos]));
                }
                ids.push(sp_id);
                rest = &rest[pos + sp.len()..];
            } else {
                ids.extend(self.encode_gpt2_plain(rest));
                break;
            }
        }
        ids
    }

    fn encode_gpt2_plain(&self, s: &str) -> Vec<u32> {
        // Simple GPT-2/Qwen pre-tokenization: keep leading space attached to word, separate newlines & punctuation
        let mut chunks: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in s.chars() {
            if ch == '\n' || ch == '\r' {
                if !cur.is_empty() {
                    chunks.push(core::mem::take(&mut cur));
                }
                chunks.push(ch.to_string());
            } else if ch == ' ' {
                if !cur.is_empty() {
                    chunks.push(core::mem::take(&mut cur));
                }
                cur.push(' ');
            } else if ch.is_ascii_punctuation() {
                if !cur.is_empty() && cur != " " {
                    chunks.push(core::mem::take(&mut cur));
                }
                cur.push(ch);
                chunks.push(core::mem::take(&mut cur));
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }
        let mut out = Vec::new();
        for c in chunks {
            out.extend(self.bpe_encode_chunk(c.as_bytes()));
        }
        out
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(tok) = self.vocab.get(id as usize) else {
            return String::new();
        };
        if self.model_kind == "llama" {
            if tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6 {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    return String::from_utf8_lossy(&[b]).into_owned();
                }
            }
            return tok.replace('▁', " ");
        }
        if tok.starts_with("<|") && tok.ends_with("|>") {
            return String::new();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.unicode_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            s.push_str(&self.decode_token(id));
        }
        s
    }
}
