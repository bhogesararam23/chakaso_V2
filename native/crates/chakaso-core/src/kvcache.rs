//! A paged key/value cache, laid out for the memory it will live in.
//!
//! v1's `KeyValueCache` held one growing tensor per layer and concatenated on every step: each step copied
//! the whole past, and the cache could not be shared, bounded or quantized. This cache is a fixed pool of
//! blocks allocated up front, with a per-sequence block table (the paged-attention design):
//!
//! * **Block = `block_tokens` positions of one (layer, kv head)**, stored contiguously as
//!   `[block_tokens][head_dim]`. A decode step for one head streams its blocks front to back, so every
//!   DRAM burst it triggers is fully used. At the defaults (16 tokens x 32 dims) a float32 block is 2 KiB
//!   and an int8 block 512 B: multiples of the 64 B cache line and of the 32/64 B bursts of LPDDR5X and
//!   HBM3E/HBM4 pseudo-channels (docs/v2/hardware-memory-plan.md).
//! * **Fixed pool, no allocation while decoding.** Memory is reserved once; running out is a typed error,
//!   never a reallocation that doubles peak usage mid-generation.
//! * **int8 storage** (per-row symmetric scale) quarters the bytes read per decode step against float32 —
//!   at batch size 1 decode is bandwidth-bound, so bytes are time.
//! * **Grouped-query attention** shrinks it by `num_heads / num_kv_heads` before any of the above.

use crate::config::DecoderConfig;
use crate::error::{CoreError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    F32,
    Int8,
}

impl KvDtype {
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Int8 => 1,
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "f32" | "float32" => Ok(Self::F32),
            "int8" | "i8" => Ok(Self::Int8),
            other => Err(CoreError::Config(format!("unknown kv dtype {other:?} (f32, int8)"))),
        }
    }
}

#[derive(Clone, Debug)]
pub struct KvCacheConfig {
    pub block_tokens: usize,
    pub num_blocks: usize,
    pub dtype: KvDtype,
}

impl KvCacheConfig {
    /// Enough blocks for `sequences` sequences of `tokens` positions each.
    pub fn for_tokens(tokens: usize, sequences: usize, dtype: KvDtype) -> Self {
        let block_tokens = 16;
        Self { block_tokens, num_blocks: tokens.div_ceil(block_tokens) * sequences.max(1), dtype }
    }
}

/// One layer's pool. `F32`: `k`/`v` hold the values. `Int8`: `kq`/`vq` hold them, `ks`/`vs` the row scales.
struct LayerPool {
    k: Vec<f32>,
    v: Vec<f32>,
    kq: Vec<i8>,
    vq: Vec<i8>,
    ks: Vec<f32>,
    vs: Vec<f32>,
}

pub type SeqId = usize;

#[derive(Default, Clone)]
struct Sequence {
    blocks: Vec<u32>,
    len: usize,
}

pub struct PagedKvCache {
    pub layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block_tokens: usize,
    pub dtype: KvDtype,
    num_blocks: usize,
    pools: Vec<LayerPool>,
    free: Vec<u32>,
    sequences: Vec<Option<Sequence>>,
}

impl PagedKvCache {
    pub fn new(model: &DecoderConfig, cfg: &KvCacheConfig) -> Result<Self> {
        if cfg.block_tokens == 0 || cfg.num_blocks == 0 {
            return Err(CoreError::Cache("a cache needs at least one block of at least one token".into()));
        }
        let (kvh, hd) = (model.kv_heads(), model.head_dim());
        let per_layer = cfg.num_blocks * kvh * cfg.block_tokens * hd;
        let rows = cfg.num_blocks * kvh * cfg.block_tokens;
        let pools = (0..model.num_layers)
            .map(|_| match cfg.dtype {
                KvDtype::F32 => LayerPool {
                    k: vec![0.0; per_layer],
                    v: vec![0.0; per_layer],
                    kq: vec![],
                    vq: vec![],
                    ks: vec![],
                    vs: vec![],
                },
                KvDtype::Int8 => LayerPool {
                    k: vec![],
                    v: vec![],
                    kq: vec![0; per_layer],
                    vq: vec![0; per_layer],
                    ks: vec![0.0; rows],
                    vs: vec![0.0; rows],
                },
            })
            .collect();
        Ok(Self {
            layers: model.num_layers,
            kv_heads: kvh,
            head_dim: hd,
            block_tokens: cfg.block_tokens,
            dtype: cfg.dtype,
            num_blocks: cfg.num_blocks,
            pools,
            free: (0..cfg.num_blocks as u32).rev().collect(),
            sequences: Vec::new(),
        })
    }

    /// Bytes reserved by the pool (values and scales), all layers.
    pub fn reserved_bytes(&self) -> usize {
        let values =
            self.num_blocks * self.kv_heads * self.block_tokens * self.head_dim * 2 * self.layers * self.dtype.bytes();
        let scales = if self.dtype == KvDtype::Int8 {
            self.num_blocks * self.kv_heads * self.block_tokens * 2 * self.layers * 4
        } else {
            0
        };
        values + scales
    }

    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }

    pub fn new_sequence(&mut self) -> SeqId {
        if let Some(i) = self.sequences.iter().position(Option::is_none) {
            self.sequences[i] = Some(Sequence::default());
            return i;
        }
        self.sequences.push(Some(Sequence::default()));
        self.sequences.len() - 1
    }

    /// Return a sequence's blocks to the pool.
    pub fn release(&mut self, seq: SeqId) {
        if let Some(Some(s)) = self.sequences.get_mut(seq).map(Option::take) {
            self.free.extend(s.blocks.into_iter().rev());
        }
    }

    pub fn len(&self, seq: SeqId) -> usize {
        self.sequences.get(seq).and_then(Option::as_ref).map_or(0, |s| s.len)
    }

    pub fn is_empty(&self, seq: SeqId) -> bool {
        self.len(seq) == 0
    }

    /// Make room for `extra` more positions, taking blocks from the pool as needed.
    pub fn reserve(&mut self, seq: SeqId, extra: usize) -> Result<()> {
        let bt = self.block_tokens;
        let s = self
            .sequences
            .get_mut(seq)
            .and_then(Option::as_mut)
            .ok_or_else(|| CoreError::Cache(format!("no sequence {seq}")))?;
        let needed = (s.len + extra).div_ceil(bt);
        while s.blocks.len() < needed {
            let b = self.free.pop().ok_or_else(|| {
                CoreError::Cache(format!("out of blocks: the pool holds {} block(s) of {bt} tokens", self.num_blocks))
            })?;
            s.blocks.push(b);
        }
        Ok(())
    }

    /// Mark `n` reserved positions as written (after [`PagedKvCache::write`] filled every layer).
    pub fn advance(&mut self, seq: SeqId, n: usize) {
        if let Some(Some(s)) = self.sequences.get_mut(seq) {
            s.len += n;
        }
    }

    fn row_index(&self, block: u32, head: usize, row: usize) -> usize {
        (block as usize * self.kv_heads + head) * self.block_tokens + row
    }

    /// Store one position's keys and values (each `[kv_heads * head_dim]`) for `layer` at `pos`.
    pub fn write(&mut self, seq: SeqId, layer: usize, pos: usize, key: &[f32], value: &[f32]) -> Result<()> {
        let (bt, hd, kvh) = (self.block_tokens, self.head_dim, self.kv_heads);
        let s = self
            .sequences
            .get(seq)
            .and_then(Option::as_ref)
            .ok_or_else(|| CoreError::Cache(format!("no sequence {seq}")))?;
        let block =
            *s.blocks.get(pos / bt).ok_or_else(|| CoreError::Cache(format!("position {pos} was not reserved")))?;
        let row = pos % bt;
        let rows: Vec<usize> = (0..kvh).map(|h| self.row_index(block, h, row)).collect();
        let pool = &mut self.pools[layer];
        for h in 0..kvh {
            let r = rows[h];
            let (ks, vs) = (&key[h * hd..(h + 1) * hd], &value[h * hd..(h + 1) * hd]);
            match self.dtype {
                KvDtype::F32 => {
                    pool.k[r * hd..(r + 1) * hd].copy_from_slice(ks);
                    pool.v[r * hd..(r + 1) * hd].copy_from_slice(vs);
                }
                KvDtype::Int8 => {
                    pool.ks[r] = chakaso_kernels::quantize_i8(ks, &mut pool.kq[r * hd..(r + 1) * hd]);
                    pool.vs[r] = chakaso_kernels::quantize_i8(vs, &mut pool.vq[r * hd..(r + 1) * hd]);
                }
            }
        }
        Ok(())
    }

    /// Attention output for one query head against positions `0..n_tokens` of `seq`, kv head `head`.
    pub fn attend(
        &self,
        seq: SeqId,
        layer: usize,
        head: usize,
        q: &[f32],
        n_tokens: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<()> {
        let (bt, hd) = (self.block_tokens, self.head_dim);
        let s = self
            .sequences
            .get(seq)
            .and_then(Option::as_ref)
            .ok_or_else(|| CoreError::Cache(format!("no sequence {seq}")))?;
        let blocks = n_tokens.div_ceil(bt);
        if blocks > s.blocks.len() {
            return Err(CoreError::Cache(format!("{n_tokens} positions requested, {} reserved", s.blocks.len() * bt)));
        }
        let pool = &self.pools[layer];
        let span = bt * hd;
        let bases: Vec<usize> = s.blocks[..blocks].iter().map(|&b| self.row_index(b, head, 0)).collect();
        match self.dtype {
            KvDtype::F32 => {
                let kb: Vec<&[f32]> = bases.iter().map(|&r| &pool.k[r * hd..r * hd + span]).collect();
                let vb: Vec<&[f32]> = bases.iter().map(|&r| &pool.v[r * hd..r * hd + span]).collect();
                chakaso_kernels::attention_decode_f32(q, &kb, &vb, n_tokens, bt, scale, out);
            }
            KvDtype::Int8 => {
                let kb: Vec<&[i8]> = bases.iter().map(|&r| &pool.kq[r * hd..r * hd + span]).collect();
                let vb: Vec<&[i8]> = bases.iter().map(|&r| &pool.vq[r * hd..r * hd + span]).collect();
                let ks: Vec<&[f32]> = bases.iter().map(|&r| &pool.ks[r..r + bt]).collect();
                let vs: Vec<&[f32]> = bases.iter().map(|&r| &pool.vs[r..r + bt]).collect();
                chakaso_kernels::attention_decode_i8(q, &kb, &vb, &ks, &vs, n_tokens, bt, scale, out);
            }
        }
        Ok(())
    }
}
