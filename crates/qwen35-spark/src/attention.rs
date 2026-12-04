//! Text attention with BF16 queries and paged E4M3 KV on GB10.

use std::{
    collections::{HashMap, HashSet},
    ptr::null_mut,
};

use anyhow::{Context, Result, ensure};
use ds_config::{
    hw::L2_CACHE_BYTES,
    qwen35::{
        CONTEXT_LENGTH, FULL_ATTENTION_INTERVAL, HEAD_DIM, NUM_ATTENTION_HEADS, NUM_KEY_VALUE_HEADS,
        NUM_TRUNK_LAYERS, ROPE_DIM,
    },
};

use crate::{
    QWEN38_MAX_SLOTS, QWEN38_PREFILL_CHUNK_ROWS, QWEN38_VERIFICATION_ROWS,
    cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream},
    nvfp4::Qwen38Checkpoint,
};

/// Tokens per physical KV page.
pub const PAGE_TOKENS: usize = 16;
/// E4M3 bytes per page and layer, storing K and V together for each head and token.
pub const PAGE_BYTES: usize = 2 * NUM_KEY_VALUE_HEADS * PAGE_TOKENS * HEAD_DIM;
pub(crate) const TREE_NODES: usize = 21;
pub(crate) const SHARED_VERIFIER_SLOTS: usize = 4;
const SHARED_PRIMARY_ROWS: usize = 7;
const SHARED_FORK_ROWS: usize = 2;
pub(crate) const MAX_TREE_LINEAGE: usize = MAX_ROWS;
pub(crate) const VERIFICATION_SHADOW_PAGES: usize = 2 * QWEN38_MAX_SLOTS;
const TREE_SHADOW_PAGES: usize = 2 * TREE_NODES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerificationMode {
    Fork,
    Tree,
}

impl VerificationMode {
    pub(crate) fn shadow_pages(self) -> usize {
        match self {
            Self::Fork => VERIFICATION_SHADOW_PAGES,
            Self::Tree => TREE_SHADOW_PAGES,
        }
    }

    fn partial_rows(self) -> usize {
        match self {
            Self::Fork => MAX_ROWS,
            Self::Tree => TREE_NODES.max(MAX_ROWS),
        }
    }
}
/// BF16 width of the attention result.
pub const ATTENTION_WIDTH: usize = NUM_ATTENTION_HEADS * HEAD_DIM;
/// BF16 width of the merged query, output gate, key, and value projection.
pub const QKV_WIDTH: usize = 2 * (NUM_ATTENTION_HEADS + NUM_KEY_VALUE_HEADS) * HEAD_DIM;

const MAX_ROWS: usize = 16;
pub(crate) const MAX_PAGES: usize = MAX_ROWS * CONTEXT_LENGTH.div_ceil(PAGE_TOKENS);
const MAX_SPLITS: usize = ds_config::hw::SM_COUNT / NUM_KEY_VALUE_HEADS;
const SPLIT_TILE: usize = 256;
pub(crate) const OVERLAP_CONTEXT_TOKENS: usize =
    L2_CACHE_BYTES / (2 * NUM_KEY_VALUE_HEADS * HEAD_DIM);
const QUERY_GROUP: usize = NUM_ATTENTION_HEADS / NUM_KEY_VALUE_HEADS;
const PREFILL_SPLITS: usize = 2 * MAX_SPLITS;
const MIN_PREFILL_SPLIT_PAGES: usize = 128 / PAGE_TOKENS;
// The reference creates at most PREFILL_SPLITS groups of 64 packed queries
// when partitioning KV across blocks.
const PREFILL_PARTIAL_ROWS: usize = PREFILL_SPLITS * 64 / QUERY_GROUP;

unsafe extern "C" {
    fn qwen38_tree_page_table(
        live: *const i32,
        tree: *mut i32,
        lengths: *const i32,
        first_page: i32,
        stride: i32,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_tree_attention(
        input: *const u16,
        q_weight: *const u16,
        k_weight: *const u16,
        rope: *const u16,
        live_table: *const i32,
        tree_table: *const i32,
        stride: i32,
        lengths: *const i32,
        parents: *const i32,
        q: *mut u16,
        gate: *mut u16,
        cache: *mut u8,
        output: *mut u16,
        partials: *mut f32,
        rows: i32,
        splits: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_tree_cache_commit(
        cache: *mut u8,
        live: *const i32,
        first_page: i32,
        prefix: i32,
        accepted: i32,
        nodes: *const i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_branch_page_table(
        table: *const i32,
        lengths: *const i32,
        stride: i32,
        first_shadow: i32,
        shadow: *mut i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_branch_copy_prefix(
        kv: *mut std::ffi::c_void,
        table: *const i32,
        lengths: *const i32,
        first_shadow: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_branch_commit(
        kv: *mut std::ffi::c_void,
        table: *const i32,
        prefix: i32,
        count: i32,
        first_shadow: i32,
        stream: Qwen35Stream,
    ) -> i32;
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
    fn qwen38_grouped_verifier_attention(
        q: *const u16,
        gate: *const u16,
        kv: *const u8,
        table: *const i32,
        stride: i32,
        lengths: *const i32,
        output: *mut u16,
        partials: *mut f32,
        requests: i32,
        width: i32,
        context: i32,
        slot_order: u32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_configure_paged_prefill() -> i32;
    fn qwen38_prepare_attention_prefill(
        qkv: *const u16,
        q_weight: *const u16,
        k_weight: *const u16,
        cos_sin: *const u16,
        pages: *const i32,
        prefix: i32,
        q: *mut u16,
        gate: *mut u16,
        kv: *mut u8,
        debug_k: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_paged_prefill(
        q: *const u16,
        gate: *const u16,
        kv: *const u8,
        pages: *const i32,
        output: *mut u16,
        debug_out: *mut u16,
        partials: *mut u16,
        lse: *mut f32,
        rows: i32,
        prefix: i32,
        chunk: i32,
        splits: i32,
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
        Self::alloc_with_shadow(pages, VERIFICATION_SHADOW_PAGES, stream)
    }

    pub(crate) fn alloc_with_shadow(
        pages: usize,
        shadow_pages: usize,
        stream: &Q35Stream,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_PAGES).contains(&pages),
            "invalid Qwen attention arena size {pages} pages"
        );
        Ok(Self {
            data: Q35Buf::alloc_zeroed((pages + shadow_pages) * PAGE_BYTES, stream)?,
            pages,
        })
    }

    pub(crate) fn commit_tree(
        &mut self,
        layout: &VerificationLayout<'_>,
        path: &[i32],
        stream: &Q35Stream,
    ) -> Result<()> {
        let batch = layout.batch;
        let span = &layout.spans()[0];
        ensure!(
            layout.count == 1
                && layout.rows == TREE_NODES
                && layout.fork_rows == 0
                && batch.arena_pages == self.pages
                && span.prefix + path.len() <= batch.context,
            "invalid Qwen KV tree commit"
        );
        // SAFETY: The caller validated the accepted tree path. The private
        // source pages and the destination slot are disjoint.
        let code = unsafe {
            qwen38_tree_cache_commit(
                self.data.as_mut_ptr(),
                batch.table.as_ptr().wrapping_add(span.slot * batch.stride),
                i32::try_from(self.pages)?,
                i32::try_from(span.prefix)?,
                i32::try_from(path.len())?,
                path.as_ptr(),
                stream.raw(),
            )
        };
        check_cuda(code, "commit verified Qwen attention tree")
    }

    pub(crate) fn commit_fork(
        &mut self,
        layout: &VerificationLayout<'_>,
        index: usize,
        shared: usize,
        count: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let batch = layout.batch;
        let span = layout
            .spans()
            .get(index)
            .context("missing forked attention span")?;
        ensure!(
            batch.arena_pages == self.pages
                && (1..=span.rows).contains(&shared)
                && (1..=layout.fork_rows).contains(&count)
                && index < QWEN38_MAX_SLOTS,
            "invalid forked attention commit"
        );
        // SAFETY: The checked arena slot owns the destination. The two extra
        // physical pages hold only this fork's tentative KV data.
        let code = unsafe {
            qwen38_branch_commit(
                self.data.as_mut_ptr().cast(),
                batch.table.as_ptr().wrapping_add(span.slot * batch.stride),
                i32::try_from(span.prefix + shared)?,
                i32::try_from(count)?,
                i32::try_from(self.pages + 2 * index)?,
                stream.raw(),
            )
        };
        check_cuda(code, "retain forked Qwen attention cache")
    }

    pub(crate) fn copy_pages(
        &mut self, source: std::ops::Range<usize>, dst: usize, stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            source.end <= self.pages && dst < self.pages,
            "invalid Qwen prefix page range"
        );
        self.data.copy_within_device(
            source.start * PAGE_BYTES..source.end * PAGE_BYTES,
            dst * PAGE_BYTES,
            stream,
        )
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
    pub(crate) interleaved_verification: bool,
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
            interleaved_verification: false,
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

    #[cfg(test)]
    pub(crate) fn read_test_pages(&self, stream: &Q35Stream) -> Result<Vec<i32>> {
        let mut pages = vec![0; self.table.len()];
        self.table.copy_to_host(&mut pages, stream)?;
        stream.sync()?;
        Ok(pages)
    }

    /// Remap pages proven to contain identical prefix bytes in the private table.
    /// All verification suffix writes must start after the remapped prefix.
    pub(crate) fn mirror_prefix_pages(
        &mut self,
        private: &Self,
        destination: usize,
        source: usize,
        pages: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            self.rows() == private.rows()
                && self.arena_pages == private.arena_pages
                && self.context == private.context
                && self.stride == private.stride
                && destination < self.rows()
                && source < private.rows()
                && private.ranges[source].0 == 1
                && (1..self.stride).contains(&pages)
                && pages * PAGE_TOKENS < self.ranges[destination].1,
            "invalid verification KV prefix mapping"
        );
        self.table.copy_range_from_device(
            destination * self.stride,
            &private.table,
            source * self.stride,
            pages,
            stream,
        )?;
        self.ranges[destination].0 = if source == destination { 1 } else { pages * PAGE_TOKENS + 1 };
        Ok(())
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

/// Chronological prompt rows for one request in an existing page table.
#[derive(Debug)]
pub struct AttentionChunk<'batch> {
    batch: &'batch AttentionBatch,
    slot: usize,
    prefix: usize,
    rows: usize,
    reference_rows: usize,
    chunk: usize,
    splits: usize,
}

impl<'batch> AttentionChunk<'batch> {
    /// Select contiguous writable KV positions following a populated prefix.
    ///
    /// The same physical pages can be used by the next prompt or decode call.
    ///
    /// # Errors
    /// Returns an error for an invalid row or chunk, or if any writes would
    /// exceed the context or touch a shared prefix page.
    pub fn new(
        batch: &'batch AttentionBatch,
        slot: usize,
        prefix: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows),
            "invalid attention prompt row count {rows}"
        );
        let &(min, max) = batch
            .ranges
            .get(slot)
            .ok_or_else(|| anyhow::anyhow!("invalid attention prompt slot {slot}"))?;
        ensure!(
            prefix >= min - 1 && prefix <= max && rows <= max - prefix,
            "attention prompt cannot append {rows} tokens after position {prefix} in slot {slot}"
        );
        let (chunk, splits) = prefill_partition(rows, prefix + rows);
        Ok(Self {
            batch,
            slot,
            prefix,
            rows,
            reference_rows: rows,
            chunk,
            splits,
        })
    }

    pub(crate) fn use_unsplit_prompt_shape(mut self, start: usize, end: usize) -> Result<Self> {
        ensure!(
            start <= self.prefix
                && self.prefix + self.rows <= end
                && end - start <= QWEN38_PREFILL_CHUNK_ROWS
                && end <= self.batch.context,
            "invalid attention reference partition"
        );
        self.reference_rows = end - start;
        (self.chunk, self.splits) = prefill_partition(self.reference_rows, end);
        Ok(self)
    }

    pub(crate) fn shares_batch(&self, other: &Self) -> bool {
        std::ptr::eq(self.batch, other.batch)
    }

    pub(crate) const fn reference_rows(&self) -> usize {
        self.reference_rows
    }

    /// Number of new tokens in the chunk.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) const fn slot(&self) -> usize {
        self.slot
    }

    pub(crate) const fn prefix(&self) -> usize {
        self.prefix
    }

    pub(crate) fn validate_arena(
        &self,
        rows: usize,
        arena_pages: usize,
        positions: usize,
    ) -> Result<()> {
        self.batch.validate_arena(rows, arena_pages, positions)
    }

    pub(crate) fn validate_buffers(
        &self,
        qkv: &Q35Buf<u16>,
        rope: &AttentionRope,
        cache: &AttentionCache,
        scratch: &AttentionPrefillScratch,
    ) -> Result<()> {
        ensure!(
            self.rows <= scratch.rows
                && qkv.len() >= self.rows * QKV_WIDTH
                && cache.pages == self.batch.arena_pages
                && rope.positions >= self.batch.context,
            "attention buffers are incompatible with the prompt chunk"
        );
        Ok(())
    }

}

/// One independent chronological suffix within the packed projections.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VerificationSpan {
    pub(crate) slot: usize,
    pub(crate) offset: usize,
    pub(crate) rows: usize,
    prefix: usize,
}

/// Packed rows with unique writable cache slots in one arena.
#[derive(Debug)]
pub(crate) struct VerificationLayout<'a> {
    batch: &'a AttentionBatch,
    spans: [VerificationSpan; QWEN38_MAX_SLOTS],
    count: usize,
    pub(crate) rows: usize,
    pub(crate) fork_rows: usize,
}

impl<'a> VerificationLayout<'a> {
    pub(crate) fn new(chunks: &[AttentionChunk<'a>]) -> Result<Self> {
        Self::with_span_capacity(chunks, MAX_ROWS)
    }

    pub(crate) fn new_tree(chunks: &[AttentionChunk<'a>]) -> Result<Self> {
        ensure!(
            chunks.len() == 1 && chunks[0].rows == TREE_NODES,
            "invalid single-request verification tree"
        );
        Self::with_span_capacity(chunks, TREE_NODES)
    }

    fn with_span_capacity(chunks: &[AttentionChunk<'a>], max_span: usize) -> Result<Self> {
        let first = chunks.first().context("missing verification suffix")?;
        ensure!(chunks.len() <= QWEN38_MAX_SLOTS, "too many verification suffixes");
        let mut spans = [VerificationSpan::default(); QWEN38_MAX_SLOTS];
        let mut slots = [false; MAX_ROWS];
        let mut rows = 0;
        for (span, chunk) in spans.iter_mut().zip(chunks) {
            let slot = chunk.slot;
            ensure!(
                std::ptr::eq(first.batch, chunk.batch) && !slots[slot] && chunk.rows <= max_span,
                "verification suffixes must have distinct slots in the same arena"
            );
            slots[slot] = true;
            *span = VerificationSpan { slot, offset: rows, rows: chunk.rows, prefix: chunk.prefix };
            rows += chunk.rows;
        }
        ensure!(
            rows <= QWEN38_VERIFICATION_ROWS,
            "verification batch exceeds its row limit"
        );
        Ok(Self {
            batch: first.batch,
            spans,
            count: chunks.len(),
            rows,
            fork_rows: 0,
        })
    }

    pub(crate) fn with_forks(mut self, primary_rows: usize, fork_rows: usize) -> Result<Self> {
        ensure!(
            self.fork_rows == 0
                && primary_rows >= 2
                && (1..=PAGE_TOKENS).contains(&fork_rows)
                && self
                    .spans()
                    .iter()
                    .all(|span| span.rows == primary_rows + fork_rows),
            "invalid Qwen fork geometry"
        );
        // Keep packed offsets and the total row budget. The last rows in each
        // span hold the private continuation of the shared prefix.
        for span in &mut self.spans[..self.count] {
            span.rows = primary_rows;
        }
        self.fork_rows = fork_rows;
        Ok(self)
    }

    pub(crate) fn prepare<'b>(
        &'b self,
        lengths: &'b Q35Buf<i32>,
        ancestors: &'b Q35Buf<i32>,
        shadow: &'b mut Q35Buf<i32>,
        stream: &Q35Stream,
    ) -> Result<VerificationPlan<'b, 'a>> {
        if self.fork_rows != 0 {
            let batch = self.batch;
            ensure!(
                shadow.len() >= self.count * batch.stride
                    && lengths.len() >= self.rows
                    && ancestors.len() >= self.count,
                "incomplete forked verification workspace"
            );
            for (request, span) in self.spans().iter().enumerate() {
                // SAFETY: The draft selector populated the fork lengths.
                // Each request has a private copy of its page table.
                let code = unsafe {
                    qwen38_branch_page_table(
                        batch.table.as_ptr().wrapping_add(span.slot * batch.stride),
                        lengths.as_ptr().wrapping_add(span.offset + span.rows),
                        i32::try_from(batch.stride)?,
                        i32::try_from(batch.arena_pages + 2 * request)?,
                        shadow.as_mut_ptr().wrapping_add(request * batch.stride),
                        stream.raw(),
                    )
                };
                check_cuda(code, "stage forked Qwen attention pages")?;
            }
        }
        Ok(VerificationPlan {
            layout: self,
            lengths,
            shadow,
            ancestors,
            tree: None,
        })
    }

    pub(crate) fn prepare_tree<'b>(
        &'b self,
        lengths: &'b Q35Buf<i32>,
        ancestors: &'b Q35Buf<i32>,
        shadow: &'b mut Q35Buf<i32>,
        tree: TreeMetadata<'b>,
        stream: &Q35Stream,
    ) -> Result<VerificationPlan<'b, 'a>> {
        let batch = self.batch;
        ensure!(
            self.count == 1
                && self.fork_rows == 0
                && self.rows == TREE_NODES
                && shadow.len() >= self.rows * batch.stride
                && lengths.len() >= self.rows
                && tree.parents.len() >= self.rows
                && tree.lineage.len() >= self.rows * MAX_ROWS,
            "incompatible Qwen tree workspace"
        );
        let slot = self.spans()[0].slot;
        // SAFETY: Buffers cover the fixed tree and the validated slot's arena.
        let code = unsafe {
            qwen38_tree_page_table(
                batch.table.as_ptr().wrapping_add(slot * batch.stride),
                shadow.as_mut_ptr(),
                lengths.as_ptr(),
                i32::try_from(batch.arena_pages)?,
                i32::try_from(batch.stride)?,
                i32::try_from(self.rows)?,
                stream.raw(),
            )
        };
        check_cuda(code, "stage the speculative tree page table")?;
        Ok(VerificationPlan {
            layout: self,
            lengths,
            shadow,
            ancestors,
            tree: Some(tree),
        })
    }

    pub(crate) fn validate_arena(&self, slots: usize, pages: usize, context: usize) -> Result<()> {
        self.batch.validate_arena(slots, pages, context)
    }

    pub(crate) fn spans(&self) -> &[VerificationSpan] {
        &self.spans[..self.count]
    }

    pub(crate) fn uses_interleaving(&self) -> bool {
        self.batch.interleaved_verification
            && self.spans().len() == SHARED_VERIFIER_SLOTS
            && self.fork_rows == SHARED_FORK_ROWS
            && self.spans().iter().enumerate().all(|(index, span)| {
                span.rows == SHARED_PRIMARY_ROWS
                    && span.offset == index * (SHARED_PRIMARY_ROWS + SHARED_FORK_ROWS)
            })
    }

    pub(crate) fn uses_overlap(&self) -> bool {
        self.spans()
            .iter()
            .all(|span| span.prefix + span.rows + self.fork_rows <= OVERLAP_CONTEXT_TOKENS)
    }

    pub(crate) fn stage(&self, lengths: &mut Q35Buf<i32>, stream: &Q35Stream) -> Result<()> {
        let mut host = [0; QWEN38_VERIFICATION_ROWS];
        for &VerificationSpan { offset, rows, prefix, .. } in self.spans() {
            for (i, length) in host[offset..offset + rows].iter_mut().enumerate() {
                *length = i32::try_from(prefix + i + 1)?;
            }
        }
        lengths.copy_from_host(&host[..self.rows], stream)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TreeMetadata<'a> {
    pub(crate) parents: &'a Q35Buf<i32>,
    pub(crate) lineage: &'a Q35Buf<i32>,
}

pub(crate) struct VerificationPlan<'a, 'batch> {
    pub(crate) layout: &'a VerificationLayout<'batch>,
    lengths: &'a Q35Buf<i32>,
    shadow: &'a Q35Buf<i32>,
    pub(crate) ancestors: &'a Q35Buf<i32>,
    pub(crate) tree: Option<TreeMetadata<'a>>,
}

struct AttentionQuery {
    table: *const i32,
    lengths: *const i32,
    stride: usize,
    offset: usize,
    rows: usize,
    sequences: usize,
    context: usize,
    pipeline_context: usize,
}

pub(crate) fn same_prefill_partition(start: usize, previous: usize, next: usize) -> bool {
    let previous = prefill_partition(previous - start, previous);
    let next = prefill_partition(next - start, next);
    (previous.1 == 1 && next.1 == 1) || previous == next
}

fn prefill_partition(rows: usize, end: usize) -> (usize, usize) {
    // Match the pinned short and regular FA2 query packing and split boundary.
    let query_tile = if rows <= 2 { 16 } else { 64 };
    let query_tiles = (rows * QUERY_GROUP).div_ceil(query_tile);
    let max_splits = (PREFILL_SPLITS / query_tiles).max(1);
    let pages = end.div_ceil(PAGE_TOKENS);
    let pages_per_split = pages.div_ceil(max_splits).max(MIN_PREFILL_SPLIT_PAGES);
    (
        pages_per_split * PAGE_TOKENS,
        pages.div_ceil(pages_per_split),
    )
}

/// Reusable query, output, and split-KV buffers for one prompt chunk.
#[derive(Debug)]
pub struct AttentionPrefillScratch {
    q: Q35Buf<u16>,
    gate: Q35Buf<u16>,
    output: Q35Buf<u16>,
    partial: Q35Buf<u16>,
    lse: Q35Buf<f32>,
    rows: usize,
}

impl AttentionPrefillScratch {
    /// Reserve prompt buffers on the initialized GB10 before graph capture.
    ///
    /// # Errors
    /// Returns an error for an invalid capacity or failed CUDA operation.
    pub fn alloc(rows: usize) -> Result<Self> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows),
            "invalid attention prompt scratch row count {rows}"
        );
        // SAFETY: Like the allocations below, this requires Q35Device::init.
        let code = unsafe { qwen38_configure_paged_prefill() };
        check_cuda(code, "configure NVIDIA Qwen prompt attention kernels")?;
        let partial_rows = (rows * PREFILL_SPLITS).min(PREFILL_PARTIAL_ROWS);
        Ok(Self {
            q: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            gate: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            output: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            partial: Q35Buf::alloc(partial_rows * ATTENTION_WIDTH)?,
            lse: Q35Buf::alloc(partial_rows * NUM_ATTENTION_HEADS)?,
            rows,
        })
    }

    /// Gated BF16 attention output for the chunk.
    #[must_use]
    pub fn output(&self) -> &Q35Buf<u16> {
        &self.output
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
        ensure!((1..=MAX_ROWS).contains(&rows), "invalid attention scratch row count {rows}");
        Self::alloc_with_partials(rows, rows.max(MAX_SPLITS))
    }

    pub(crate) fn alloc_verification(rows: usize, mode: VerificationMode) -> Result<Self> {
        ensure!(
            (1..=QWEN38_VERIFICATION_ROWS).contains(&rows),
            "invalid verification attention row count {rows}"
        );
        let mut partial_rows = mode.partial_rows();
        if std::env::var_os("QWEN38_TRIAL_SHARED_VERIFIER").is_some_and(|flag| flag == "1") {
            partial_rows = partial_rows.max(SHARED_VERIFIER_SLOTS * SHARED_PRIMARY_ROWS);
        }
        Self::alloc_with_partials(rows, rows.min(partial_rows) * MAX_SPLITS)
    }

    fn alloc_with_partials(rows: usize, partial_rows: usize) -> Result<Self> {
        Ok(Self {
            q: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            gate: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            output: Q35Buf::alloc(rows * ATTENTION_WIDTH)?,
            partials: Q35Buf::alloc(partial_rows * NUM_ATTENTION_HEADS * (HEAD_DIM + 2))?,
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
        let query = AttentionQuery {
            table: batch.table.as_ptr(),
            lengths: batch.lengths.as_ptr(),
            stride: batch.stride,
            offset: 0,
            rows,
            sequences: rows,
            context: batch.context,
            pipeline_context: batch.context,
        };
        self.decode_queries(qkv, &query, rope, cache, scratch, stream)
    }

    pub(crate) fn verify(
        &self,
        qkv: &Q35Buf<u16>,
        plan: &VerificationPlan<'_, '_>,
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut AttentionScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let batch = plan.layout.batch;
        let rows = plan.layout.rows;
        ensure!(
            rows <= scratch.rows && plan.lengths.len() >= rows && qkv.len() >= rows * QKV_WIDTH
                && cache.pages == batch.arena_pages && rope.positions >= batch.context,
            "incompatible Qwen verification attention buffers"
        );
        if let Some(tree) = plan.tree {
            let splits = MAX_SPLITS.min(batch.context.div_ceil(SPLIT_TILE));
            ensure!(
                scratch.partials.len() >= rows * splits * NUM_ATTENTION_HEADS * (HEAD_DIM + 2),
                "incompatible Qwen tree attention reductions"
            );
            let slot = plan.layout.spans()[0].slot;
            // SAFETY: prepare_tree checked the fixed topology storage and cache rows.
            let code = unsafe {
                qwen38_tree_attention(
                    qkv.as_ptr(),
                    self.q_weight.as_ptr(),
                    self.k_weight.as_ptr(),
                    rope.table.as_ptr(),
                    batch.table.as_ptr().wrapping_add(slot * batch.stride),
                    plan.shadow.as_ptr(),
                    i32::try_from(batch.stride)?,
                    plan.lengths.as_ptr(),
                    tree.parents.as_ptr(),
                    scratch.q.as_mut_ptr(),
                    scratch.gate.as_mut_ptr(),
                    cache.data.as_mut_ptr(),
                    scratch.output.as_mut_ptr(),
                    scratch.partials.as_mut_ptr(),
                    i32::try_from(rows)?,
                    i32::try_from(splits)?,
                    stream.raw(),
                )
            };
            return check_cuda(code, "verify Qwen tree attention");
        }
        let pipeline_context = if plan.layout.uses_overlap() {
            batch.context.min(OVERLAP_CONTEXT_TOKENS)
        } else {
            batch.context
        };
        let spans = plan.layout.spans();
        let interleaved = plan.layout.uses_interleaving();
        let mut slot_order = 0_u32;
        for (index, &VerificationSpan { slot, offset, rows, .. }) in spans.iter().enumerate() {
            let query = AttentionQuery {
                table: batch.table.as_ptr().wrapping_add(slot * batch.stride),
                lengths: plan.lengths.as_ptr().wrapping_add(offset),
                stride: 0,
                offset,
                rows,
                sequences: 1,
                context: batch.context,
                pipeline_context,
            };
            if interleaved {
                slot_order |= u32::try_from(slot)? << (4 * index);
                self.prepare_query(qkv, &query, rope, cache, scratch, stream)?;
            } else {
                self.decode_queries(qkv, &query, rope, cache, scratch, stream)?;
            }
            if plan.layout.fork_rows != 0 {
                let offset = offset + rows;
                let lengths = plan.lengths.as_ptr().wrapping_add(offset);
                // SAFETY: The prepared primary wrote the shared prefix.
                // Only the two private fork pages receive copies.
                let code = unsafe {
                    qwen38_branch_copy_prefix(
                        cache.data.as_mut_ptr().cast(),
                        query.table,
                        lengths,
                        i32::try_from(cache.pages + 2 * index)?,
                        stream.raw(),
                    )
                };
                check_cuda(code, "copy the shared Qwen KV page into the fork")?;
                let fork = AttentionQuery {
                    table: plan.shadow.as_ptr().wrapping_add(index * batch.stride),
                    lengths,
                    offset,
                    rows: plan.layout.fork_rows,
                    ..query
                };
                if interleaved {
                    self.prepare_query(qkv, &fork, rope, cache, scratch, stream)?;
                } else {
                    self.decode_queries(qkv, &fork, rope, cache, scratch, stream)?;
                }
            }
        }
        if interleaved {
            Self::interleaved_queries(plan, cache, scratch, slot_order, pipeline_context, stream)?;
        }
        Ok(())
    }

    fn interleaved_queries(
        plan: &VerificationPlan<'_, '_>,
        cache: &AttentionCache,
        scratch: &mut AttentionScratch,
        slot_order: u32,
        context: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let batch = plan.layout.batch;
        let requests = plan.layout.spans().len();
        ensure!(
            scratch.partials.len() >= requests * SHARED_PRIMARY_ROWS * MAX_SPLITS * NUM_ATTENTION_HEADS * (HEAD_DIM + 2),
            "insufficient interleaved Qwen verification scratch"
        );
        for (offset, width, table, ordering) in [
            (0, SHARED_PRIMARY_ROWS, batch.table.as_ptr(), slot_order),
            (SHARED_PRIMARY_ROWS, SHARED_FORK_ROWS, plan.shadow.as_ptr(), 0x0054_3210_u32),
        ] {
            let q_offset = offset * ATTENTION_WIDTH;
            // SAFETY: The fork and primary rows were appended already.
            // Each input and output word stays in the original packed row.
            let code = unsafe {
                qwen38_grouped_verifier_attention(
                    scratch.q.as_ptr().wrapping_add(q_offset),
                    scratch.gate.as_ptr().wrapping_add(q_offset),
                    cache.data.as_ptr(),
                    table,
                    i32::try_from(batch.stride)?,
                    plan.lengths.as_ptr().wrapping_add(offset),
                    scratch.output.as_mut_ptr().wrapping_add(q_offset),
                    scratch.partials.as_mut_ptr(),
                    i32::try_from(requests)?,
                    i32::try_from(width)?,
                    i32::try_from(context)?,
                    ordering,
                    stream.raw(),
                )
            };
            check_cuda(code, "compute interleaved Qwen verification attention")?;
        }
        Ok(())
    }

    fn prepare_query(
        &self,
        qkv: &Q35Buf<u16>,
        query: &AttentionQuery,
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut AttentionScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let offset = query.offset * ATTENTION_WIDTH;
        // SAFETY: The layouts validate all reachable pages and output rows.
        let code = unsafe {
            qwen38_prepare_attention(
                qkv.as_ptr().wrapping_add(query.offset * QKV_WIDTH),
                self.q_weight.as_ptr(),
                self.k_weight.as_ptr(),
                rope.table.as_ptr(),
                query.table,
                i32::try_from(query.stride)?,
                query.lengths,
                scratch.q.as_mut_ptr().wrapping_add(offset),
                scratch.gate.as_mut_ptr().wrapping_add(offset),
                cache.data.as_mut_ptr(),
                null_mut(),
                i32::try_from(query.rows)?,
                stream.raw(),
            )
        };
        check_cuda(code, "prepare Qwen BF16 query and append E4M3 KV")
    }

    fn decode_queries(
        &self,
        qkv: &Q35Buf<u16>,
        query: &AttentionQuery,
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut AttentionScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let m = i32::try_from(query.rows)?;
        let stride = i32::try_from(query.stride)?;
        // Keep the pinned split and tile order.
        let splits = (MAX_SPLITS / query.sequences).max(1).min(query.context.div_ceil(SPLIT_TILE));
        ensure!(
            scratch.partials.len() >= query.rows * splits * NUM_ATTENTION_HEADS * (HEAD_DIM + 2),
            "insufficient Qwen decode attention reduction scratch"
        );
        self.prepare_query(qkv, query, rope, cache, scratch, stream)?;
        let offset = query.offset * ATTENTION_WIDTH;
        // SAFETY: Preparation ran on this stream. Reduction scratch and the
        // projected row allocations bound every CUDA read and write.
        let code = unsafe {
            qwen38_paged_attention(
                scratch.q.as_ptr().wrapping_add(offset),
                scratch.gate.as_ptr().wrapping_add(offset),
                cache.data.as_ptr(),
                query.table,
                stride,
                query.lengths,
                scratch.output.as_mut_ptr().wrapping_add(offset),
                null_mut(),
                scratch.partials.as_mut_ptr(),
                m,
                i32::try_from(splits)?,
                i32::try_from(query.pipeline_context)?,
                stream.raw(),
            )
        };
        check_cuda(code, "compute Qwen paged FP8 attention")
    }

    /// Append a chronological prompt chunk and compute causal grouped-query attention.
    ///
    /// # Errors
    /// Returns an error for incompatible buffers or a failed CUDA launch.
    pub fn prefill(
        &self,
        qkv: &Q35Buf<u16>,
        chunk: &AttentionChunk<'_>,
        rope: &AttentionRope,
        cache: &mut AttentionCache,
        scratch: &mut AttentionPrefillScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        chunk.validate_buffers(qkv, rope, cache, scratch)?;
        let table = chunk
            .batch
            .table
            .as_ptr()
            .wrapping_add(chunk.slot * chunk.batch.stride);
        let prefix = i32::try_from(chunk.prefix)?;
        let rows = i32::try_from(chunk.rows)?;
        // SAFETY: The chunk restricts all writes to this slot's private pages.
        // The table, weights and scratch cover every element used by the launch.
        let code = unsafe {
            qwen38_prepare_attention_prefill(
                qkv.as_ptr(),
                self.q_weight.as_ptr(),
                self.k_weight.as_ptr(),
                rope.table.as_ptr(),
                table,
                prefix,
                scratch.q.as_mut_ptr(),
                scratch.gate.as_mut_ptr(),
                cache.data.as_mut_ptr(),
                null_mut(),
                rows,
                stream.raw(),
            )
        };
        check_cuda(code, "prepare Qwen prompt queries and append FP8 KV")?;
        // SAFETY: The same stream sees the prepared queries and KV. The split
        // capacity covers the plan for the validated chunk and page table.
        let code = unsafe {
            qwen38_paged_prefill(
                scratch.q.as_ptr(),
                scratch.gate.as_ptr(),
                cache.data.as_ptr(),
                table,
                scratch.output.as_mut_ptr(),
                null_mut(),
                scratch.partial.as_mut_ptr(),
                scratch.lse.as_mut_ptr(),
                rows,
                prefix,
                i32::try_from(chunk.chunk)?,
                i32::try_from(chunk.splits)?,
                stream.raw(),
            )
        };
        check_cuda(code, "compute Qwen causal paged prompt attention")
    }
}

#[cfg(test)]
mod tests {
    use super::prefill_partition;

    #[test]
    fn prompt_partition_matches_pinned_fa2_plans() {
        for (rows, end, expected) in [
            (1, 1, (128, 1)),
            (17, 17, (128, 1)),
            (65, 129, (128, 2)),
            (64, 8256, (2064, 4)),
            (512, 8704, (8704, 1)),
            (2, 32770, (1376, 24)),
        ] {
            assert_eq!(prefill_partition(rows, end), expected);
        }
    }
}
