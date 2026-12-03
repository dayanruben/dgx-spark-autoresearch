//! Text decode with BF16 queries and paged E4M3 KV on GB10.

use std::{
    collections::{HashMap, HashSet},
    ptr::null_mut,
};

use anyhow::{Result, ensure};
use ds_config::qwen35::{
    CONTEXT_LENGTH, FULL_ATTENTION_INTERVAL, HEAD_DIM, NUM_ATTENTION_HEADS, NUM_KEY_VALUE_HEADS,
    NUM_TRUNK_LAYERS, ROPE_DIM,
};

use crate::{
    cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream},
    nvfp4::Qwen38Checkpoint,
};

/// Tokens per physical KV page.
pub const PAGE_TOKENS: usize = 16;
/// E4M3 bytes per page and layer, storing K and V together for each head and token.
pub const PAGE_BYTES: usize = 2 * NUM_KEY_VALUE_HEADS * PAGE_TOKENS * HEAD_DIM;
/// BF16 width of the attention result.
pub const ATTENTION_WIDTH: usize = NUM_ATTENTION_HEADS * HEAD_DIM;
/// BF16 width of the merged query, output gate, key, and value projection.
pub const QKV_WIDTH: usize = 2 * (NUM_ATTENTION_HEADS + NUM_KEY_VALUE_HEADS) * HEAD_DIM;

const MAX_ROWS: usize = 16;
pub(crate) const MAX_PAGES: usize = MAX_ROWS * CONTEXT_LENGTH.div_ceil(PAGE_TOKENS);
const MAX_SPLITS: usize = ds_config::hw::SM_COUNT / NUM_KEY_VALUE_HEADS;
const SPLIT_TILE: usize = 256;

unsafe extern "C" {
    fn qwen38_attention_rope(out: *mut u16, positions: i32, stream: Qwen35Stream) -> i32;
    fn qwen38_prepare_attention(
        qkv: *const u16,
        q_weight: *const u16,
        k_weight: *const u16,
        cos_sin: *const u16,
        pages: *const i32,
        page_stride: i32,
        lengths: *const i32,
        q: *mut u16,
        gate: *mut u16,
        kv: *mut u8,
        debug_k: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_paged_attention(
        q: *const u16,
        gate: *const u16,
        kv: *const u8,
        pages: *const i32,
        page_stride: i32,
        lengths: *const i32,
        output: *mut u16,
        debug_out: *mut u16,
        partials: *mut f32,
        rows: i32,
        splits: i32,
        context: i32,
        stream: Qwen35Stream,
    ) -> i32;
}

impl Qwen38Checkpoint {
    pub(crate) fn attention_norms(&self, layer: usize) -> Result<(&[u8], &[u8])> {
        ensure!(
            layer < NUM_TRUNK_LAYERS && (layer + 1).is_multiple_of(FULL_ATTENTION_INTERVAL),
            "layer {layer} is not a Qwen full-attention layer"
        );
        let base = format!("model.language_model.layers.{layer}.self_attn");
        Ok((
            self.bf16_tensor(&format!("{base}.q_norm.weight"), &[HEAD_DIM])?,
            self.bf16_tensor(&format!("{base}.k_norm.weight"), &[HEAD_DIM])?,
        ))
    }
}

/// Shared BF16 sine and cosine table for text positions.
#[derive(Debug)]
pub struct AttentionRope {
    table: Q35Buf<u16>,
    positions: usize,
}

impl AttentionRope {
    /// Build a table on the initialized GB10 up to the given native text position limit.
    ///
    /// # Errors
    /// Returns an error for an invalid position limit or failed CUDA operation.
    pub fn alloc(positions: usize, stream: &Q35Stream) -> Result<Self> {
        ensure!(
            (1..=CONTEXT_LENGTH).contains(&positions),
            "invalid Qwen text position capacity {positions}"
        );
        let mut table = Q35Buf::alloc(positions * ROPE_DIM)?;
        // SAFETY: The buffer spans all cosine and sine elements for these positions.
        let code = unsafe {
            qwen38_attention_rope(table.as_mut_ptr(), i32::try_from(positions)?, stream.raw())
        };
        check_cuda(code, "initialize Qwen text rotary table")?;
        Ok(Self { table, positions })
    }
}

/// One layer's physical E4M3 page arena.
#[derive(Debug)]
pub struct AttentionCache {
    data: Q35Buf<u8>,
    pages: usize,
}

impl AttentionCache {
    /// Allocate a page arena after checking device headroom.
    ///
    /// # Errors
    /// Returns an error for an invalid page count or failed CUDA operation.
    pub fn alloc(pages: usize, stream: &Q35Stream) -> Result<Self> {
        ensure!(
            (1..=MAX_PAGES).contains(&pages),
            "invalid Qwen attention arena size {pages} pages"
        );
        Ok(Self {
            data: Q35Buf::alloc_zeroed(pages * PAGE_BYTES, stream)?,
            pages,
        })
    }
}

/// Physical page assignment and the length after appending the current token.
#[derive(Debug)]
pub struct AttentionRow<'a> {
    /// Physical page IDs in logical sequence order.
    pub pages: &'a [usize],
    /// Completed immutable prefix pages that can be shared with other rows.
    pub shared_prefix_pages: usize,
    /// Number of visible tokens, including this step's new token.
    pub length: usize,
}

/// Stable page table for a decode batch. Lengths can advance on the same CUDA graph.
#[derive(Debug)]
pub struct AttentionBatch {
    table: Q35Buf<i32>,
    lengths: Q35Buf<i32>,
    ranges: Vec<(usize, usize)>,
    arena_pages: usize,
    context: usize,
    stride: usize,
}

impl AttentionBatch {
    /// Upload page assignments. A writable page belongs to exactly one logical slot.
    /// Reserve new pages or replace an assignment before advancing into that space.
    ///
    /// # Errors
    /// Returns an error for incompatible page ownership, lengths, or device operations.
    pub fn upload(
        rows: &[AttentionRow<'_>],
        arena_pages: usize,
        context: usize,
        stream: &Q35Stream,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows.len()),
            "invalid attention batch size"
        );
        ensure!(
            (1..=CONTEXT_LENGTH).contains(&context),
            "invalid attention context {context}"
        );
        ensure!(
            (1..=MAX_PAGES).contains(&arena_pages),
            "invalid attention arena size {arena_pages} pages"
        );
        let stride = rows.iter().map(|row| row.pages.len()).max().unwrap_or(0);
        ensure!(
            (1..=context.div_ceil(PAGE_TOKENS)).contains(&stride),
            "invalid page table stride"
        );
        let mut words = vec![0; rows.len() * stride];
        let mut ranges = Vec::with_capacity(rows.len());
        let mut shared = HashMap::new();
        let mut writable = HashSet::new();
        for (i, row) in rows.iter().enumerate() {
            ensure!(
                row.shared_prefix_pages < row.pages.len(),
                "attention row {i} lacks a private page"
            );
            let mut unique = HashSet::new();
            for (j, &page) in row.pages.iter().enumerate() {
                ensure!(
                    page < arena_pages && unique.insert(page),
                    "invalid page {page} in attention row {i}"
                );
                if j < row.shared_prefix_pages {
                    let position = shared.entry(page).or_insert(j);
                    ensure!(
                        *position == j,
                        "shared attention page {page} has different logical positions"
                    );
                } else {
                    ensure!(
                        writable.insert(page),
                        "attention page {page} has multiple writers"
                    );
                }
                words[i * stride + j] = i32::try_from(page)?;
            }
            ranges.push((
                row.shared_prefix_pages * PAGE_TOKENS + 1,
                context.min(row.pages.len() * PAGE_TOKENS),
            ));
        }
        ensure!(
            shared.keys().all(|page| !writable.contains(page)),
            "an immutable attention prefix page has a writer"
        );
        let mut result = Self {
            table: Q35Buf::alloc(words.len())?,
            lengths: Q35Buf::alloc(rows.len())?,
            ranges,
            arena_pages,
            context,
            stride,
        };
        result.table.copy_from_host(&words, stream)?;
        let lengths: Vec<_> = rows.iter().map(|row| row.length).collect();
        result.set_lengths(&lengths, stream)?;
        stream.sync()?;
        Ok(result)
    }

    /// Select the token to append in each row without replacing the page table.
    /// All earlier visible tokens must already have valid KV data.
    ///
    /// # Errors
    /// Returns an error for lengths outside their writable page ranges or a failed upload.
    pub fn set_lengths(&mut self, lengths: &[usize], stream: &Q35Stream) -> Result<()> {
        ensure!(
            lengths.len() == self.ranges.len(),
            "attention length count does not match the table"
        );
        let mut words = [0; MAX_ROWS];
        for (i, (&length, &(min, max))) in lengths.iter().zip(&self.ranges).enumerate() {
            ensure!(
                (min..=max).contains(&length),
                "attention row {i} length {length} is outside {min}..={max}"
            );
            words[i] = i32::try_from(length)?;
        }
        self.lengths.copy_from_host(&words[..lengths.len()], stream)
    }

    /// Active row count.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.ranges.len()
    }

    pub(crate) fn validate_arena(
        &self,
        rows: usize,
        arena_pages: usize,
        positions: usize,
    ) -> Result<()> {
        ensure!(
            self.rows() == rows && self.arena_pages == arena_pages && self.context <= positions,
            "attention table does not match the Qwen decode arena"
        );
        Ok(())
    }

    pub(crate) fn validate_buffers(
        &self,
        qkv: &Q35Buf<u16>,
        rope: &AttentionRope,
        cache: &AttentionCache,
        scratch: &AttentionScratch,
    ) -> Result<()> {
        ensure!(
            self.rows() <= scratch.rows
                && qkv.len() >= self.rows() * QKV_WIDTH
                && cache.pages == self.arena_pages
                && rope.positions >= self.context,
            "attention buffers are incompatible with the page table"
        );
        Ok(())
    }
}

/// BF16 preparation and intermediate reduction buffers shared by full-attention layers.
#[derive(Debug)]
pub struct AttentionScratch {
    q: Q35Buf<u16>,
    gate: Q35Buf<u16>,
    output: Q35Buf<u16>,
    partials: Q35Buf<f32>,
    rows: usize,
}

impl AttentionScratch {
    /// Allocate attention scratch for the maximum active row count.
    ///
    /// # Errors
    /// Returns an error for an invalid row count or failed device allocation.
    pub fn alloc(rows: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "invalid attention scratch row count {rows}"
        );
        Ok(Self {
            q: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            gate: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            output: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            partials: Q35Buf::alloc(rows.max(MAX_SPLITS) * NUM_ATTENTION_HEADS * (HEAD_DIM + 2))?,
            rows,
        })
    }

    /// Gated BF16 output for the active rows.
    #[must_use]
    pub fn output(&self) -> &Q35Buf<u16> {
        &self.output
    }
}

/// Head normalization weights for a full-attention layer.
#[derive(Debug)]
pub struct PagedAttention {
    q_weight: Q35Buf<u16>,
    k_weight: Q35Buf<u16>,
}

impl PagedAttention {
    /// Upload validated head normalization weights from the fixed checkpoint.
    ///
    /// # Errors
    /// Returns an error for an incompatible layer or a failed device operation.
    pub fn upload(checkpoint: &Qwen38Checkpoint, layer: usize, stream: &Q35Stream) -> Result<Self> {
        let (q, k) = checkpoint.attention_norms(layer)?;
        let mut q_weight = Q35Buf::alloc(HEAD_DIM)?;
        let mut k_weight = Q35Buf::alloc(HEAD_DIM)?;
        q_weight.copy_from_bytes(q, stream)?;
        k_weight.copy_from_bytes(k, stream)?;
        stream.sync()?;
        Ok(Self { q_weight, k_weight })
    }

    /// Append one token per row and compute causal grouped-query attention.
    ///
    /// # Errors
    /// Returns an error for incompatible buffers, pages, context, or a failed CUDA launch.
    pub fn decode(
        &self,
        qkv: &Q35Buf<u16>,
        batch: &AttentionBatch,
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut AttentionScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = batch.rows();
        batch.validate_buffers(qkv, rope, cache, scratch)?;
        let m = i32::try_from(rows)?;
        let stride = i32::try_from(batch.stride)?;
        // Keep the same split and tile ordering as the pinned XQA reference.
        let splits = i32::try_from(
            (MAX_SPLITS / rows)
                .max(1)
                .min(batch.context.div_ceil(SPLIT_TILE)),
        )?;
        // SAFETY: Active rows, context and all reachable pages were checked above
        // and before the table and lengths were uploaded. Outputs are distinct.
        let code = unsafe {
            qwen38_prepare_attention(
                qkv.as_ptr(),
                self.q_weight.as_ptr(),
                self.k_weight.as_ptr(),
                rope.table.as_ptr(),
                batch.table.as_ptr(),
                stride,
                batch.lengths.as_ptr(),
                scratch.q.as_mut_ptr(),
                scratch.gate.as_mut_ptr(),
                cache.data.as_mut_ptr(),
                null_mut(),
                m,
                stream.raw(),
            )
        };
        check_cuda(code, "prepare Qwen BF16 query and append E4M3 KV")?;
        // SAFETY: Preparation completed in stream order. The scratch allocation
        // has room for every row's output and for the computed number of splits.
        let code = unsafe {
            qwen38_paged_attention(
                scratch.q.as_ptr(),
                scratch.gate.as_ptr(),
                cache.data.as_ptr(),
                batch.table.as_ptr(),
                stride,
                batch.lengths.as_ptr(),
                scratch.output.as_mut_ptr(),
                null_mut(),
                scratch.partials.as_mut_ptr(),
                m,
                splits,
                i32::try_from(batch.context)?,
                stream.raw(),
            )
        };
        check_cuda(code, "compute Qwen paged FP8 attention")
    }
}
