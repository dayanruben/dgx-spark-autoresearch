//! Stateful BF16 and FP32 Gated `DeltaNet` for NVIDIA Qwen3.8.

use std::{ops::Range, ptr::null_mut};

use anyhow::{Context, Result, ensure};
use ds_config::{hw, qwen35};

use crate::{
    QWEN38_PREFILL_CHUNK_ROWS, QWEN38_VERIFICATION_ROWS,
    cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream},
    nvfp4::Qwen38Checkpoint,
};

/// Number of BF16 elements per row in the merged Q, K, V, Z projection.
pub const QKVZ_WIDTH: usize = CONV_WIDTH + qwen35::SSM_INNER_SIZE;
/// Number of BF16 elements per row in the merged B, A projection.
pub const BA_WIDTH: usize = 2 * qwen35::SSM_TIME_STEP_RANK;

const KEY_WIDTH: usize = qwen35::SSM_GROUP_COUNT * qwen35::SSM_STATE_SIZE;
const CONV_WIDTH: usize = 2 * KEY_WIDTH + qwen35::SSM_INNER_SIZE;
const HISTORY_ELEMENTS: usize = (qwen35::SSM_CONV_KERNEL - 1) * CONV_WIDTH;
const STATE_ELEMENTS: usize = qwen35::SSM_INNER_SIZE * qwen35::SSM_STATE_SIZE;
// Matches the 16-byte aligned RecurrentUpdate in qwen38_gdn.cu.
const UPDATE_ELEMENTS: usize = qwen35::SSM_TIME_STEP_RANK * (2 * qwen35::SSM_STATE_SIZE + 4);
const MAX_ROWS: usize = 16;
const COMMIT_LAYERS: usize =
    qwen35::NUM_TRUNK_LAYERS - qwen35::NUM_TRUNK_LAYERS / qwen35::FULL_ATTENTION_INTERVAL;
pub(crate) const PREFILL_TILE_ROWS: usize = 64;

unsafe extern "C" {
    fn qwen38_configure_gdn_prefill() -> i32;
    fn qwen38_gdn_prefill_prepare(
        qkvz: *const u16,
        ba: *const u16,
        conv_weight: *const u16,
        a_log: *const f32,
        dt_bias: *const u16,
        history: *const u16,
        q: *mut u16,
        k: *mut u16,
        v: *mut u16,
        alpha: *mut f32,
        beta: *mut f32,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gdn_prefill_checkpoint(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        alpha: *const f32,
        beta: *const f32,
        initial_state: *const f32,
        final_state: *mut f32,
        output: *mut u16,
        rows: i32,
        checkpoint: *mut f32,
        capture_rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gdn_prefill_finish(
        qkvz: *const u16,
        norm_weight: *const u16,
        history: *mut u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gdn_decode_indexed(
        qkvz: *const u16,
        ba: *const u16,
        conv_weight: *const u16,
        a_log: *const f32,
        dt_bias: *const u16,
        norm_weight: *const u16,
        history: *mut u16,
        recurrent: *mut f32,
        convolved: *mut u16,
        output: *mut u16,
        slots: *const i32,
        rows: i32,
        stream_state: bool,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gdn_verify_fork(
        qkvz: *const u16,
        ba: *const u16,
        conv_weight: *const u16,
        a_log: *const f32,
        dt_bias: *const u16,
        norm_weight: *const u16,
        initial_history: *const u16,
        initial_state: *const f32,
        histories: *mut u16,
        updates: *mut f32,
        convolved: *mut u16,
        output: *mut u16,
        rows: i32,
        fork_rows: i32,
        ancestor_rows: *const i32,
        lineage: *const i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gdn_commit_path(
        updates: *const f32,
        history_snapshot: *const u16,
        state: *mut f32,
        history: *mut u16,
        accepted: i32,
        shared: i32,
        gap: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_tree_recurrent_commit(
        layers: *const GdnCommitLayer,
        slot: i32,
        accepted: i32,
        nodes: *const i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_gdn_commit_batch(
        layers: *const GdnCommitLayer,
        paths: *const GdnCommitPath,
        requests: i32,
        stream: Qwen35Stream,
    ) -> i32;
}

/// Maps packed decode rows to distinct recurrent slots in a fixed arena.
#[derive(Debug)]
pub struct GdnSlotMap {
    indices: Q35Buf<i32>,
    capacity: usize,
}

impl GdnSlotMap {
    /// Upload the state slot for each packed row, in output order.
    ///
    /// # Errors
    /// Returns an error for repeated or out-of-range slots or a failed upload.
    pub fn upload(slots: &[usize], capacity: usize, stream: &Q35Stream) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&capacity) && (1..=capacity).contains(&slots.len()),
            "invalid Gated DeltaNet slot map capacity"
        );
        let mut seen = [false; MAX_ROWS];
        let mut indices = [0; MAX_ROWS];
        for (index, &slot) in slots.iter().enumerate() {
            ensure!(slot < capacity && !seen[slot], "invalid or repeated GDN slot {slot}");
            seen[slot] = true;
            indices[index] = i32::try_from(slot)?;
        }
        let mut map = Self {
            indices: Q35Buf::alloc(slots.len())?,
            capacity,
        };
        map.indices.copy_from_host(&indices[..slots.len()], stream)?;
        stream.sync()?;
        Ok(map)
    }

    pub(crate) fn matches(&self, rows: usize, capacity: usize) -> bool {
        self.indices.len() == rows && self.capacity == capacity
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GdnStep<'a> {
    pub(crate) rows: usize,
    pub(crate) slots: Option<&'a GdnSlotMap>,
}

pub(crate) struct GdnWeights<'a> {
    conv: &'a [u8],
    a_log: &'a [u8],
    dt_bias: &'a [u8],
    norm: &'a [u8],
}

impl Qwen38Checkpoint {
    pub(crate) fn gdn_weights(&self, layer: usize) -> Result<GdnWeights<'_>> {
        ensure!(
            layer < qwen35::NUM_TRUNK_LAYERS
                && !(layer + 1).is_multiple_of(qwen35::FULL_ATTENTION_INTERVAL),
            "Qwen layer {layer} must be a Gated DeltaNet layer"
        );
        let prefix = format!("model.language_model.layers.{layer}.linear_attn");
        Ok(GdnWeights {
            conv: self.bf16_tensor(
                &format!("{prefix}.conv1d.weight"),
                &[CONV_WIDTH, 1, qwen35::SSM_CONV_KERNEL],
            )?,
            a_log: self.bf16_tensor(&format!("{prefix}.A_log"), &[qwen35::SSM_TIME_STEP_RANK])?,
            dt_bias: self
                .bf16_tensor(&format!("{prefix}.dt_bias"), &[qwen35::SSM_TIME_STEP_RANK])?,
            norm: self.bf16_tensor(&format!("{prefix}.norm.weight"), &[qwen35::SSM_STATE_SIZE])?,
        })
    }
}

/// Gated `DeltaNet` weights for one text layer.
#[derive(Debug)]
pub struct GdnLayer {
    conv: Q35Buf<u16>,
    a_log: Q35Buf<f32>,
    dt_bias: Q35Buf<u16>,
    norm: Q35Buf<u16>,
}

impl GdnLayer {
    /// Upload validated convolution and recurrent parameters to the initialized GB10.
    ///
    /// # Errors
    /// Returns an error for an incompatible layer or a failed allocation or copy.
    pub fn upload(checkpoint: &Qwen38Checkpoint, layer: usize, stream: &Q35Stream) -> Result<Self> {
        let weights = checkpoint.gdn_weights(layer)?;
        let a_log: Vec<_> = weights
            .a_log
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&word| f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16))
            .collect();
        let mut result = Self {
            conv: Q35Buf::alloc(CONV_WIDTH * qwen35::SSM_CONV_KERNEL)?,
            a_log: Q35Buf::alloc(qwen35::SSM_TIME_STEP_RANK)?,
            dt_bias: Q35Buf::alloc(qwen35::SSM_TIME_STEP_RANK)?,
            norm: Q35Buf::alloc(qwen35::SSM_STATE_SIZE)?,
        };
        result.conv.copy_from_bytes(weights.conv, stream)?;
        result.dt_bias.copy_from_bytes(weights.dt_bias, stream)?;
        result.norm.copy_from_bytes(weights.norm, stream)?;
        result.a_log.copy_from_host(&a_log, stream)?;
        stream.sync()?;
        Ok(result)
    }

    /// Advance one token in each of the first `rows` state slots on the supplied stream.
    /// Each input row maps to the slot at the same index. QKVZ and BA are row-major.
    ///
    /// # Errors
    /// Returns an error for incompatible inputs, state or scratch, or a failed CUDA launch.
    pub fn decode(
        &self,
        qkvz: &Q35Buf<u16>,
        ba: &Q35Buf<u16>,
        rows: usize,
        state: &mut GdnState,
        scratch: &mut GdnScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.decode_step(qkvz, ba, GdnStep { rows, slots: None }, state, scratch, stream)
    }

    pub(crate) fn decode_step(
        &self,
        qkvz: &Q35Buf<u16>,
        ba: &Q35Buf<u16>,
        step: GdnStep<'_>,
        state: &mut GdnState,
        scratch: &mut GdnScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        let GdnStep { rows, slots } = step;
        ensure!(
            rows > 0 && rows <= state.rows && rows <= scratch.rows,
            "Gated DeltaNet decode has {rows} rows with state capacity {} and scratch capacity {}",
            state.rows,
            scratch.rows,
        );
        ensure!(
            qkvz.len() >= rows * QKVZ_WIDTH && ba.len() >= rows * BA_WIDTH,
            "Gated DeltaNet input is too small for {rows} rows"
        );
        let indices = if let Some(slots) = slots {
            ensure!(
                slots.matches(rows, state.rows),
                "Gated DeltaNet slot map does not match state and decode rows"
            );
            slots.indices.as_ptr()
        } else {
            std::ptr::null()
        };
        // SAFETY: State slots are unique and in range. Scratch and inputs span the
        // packed rows. The optional map is immutable and covers every packed row.
        let code = unsafe {
            qwen38_gdn_decode_indexed(
                qkvz.as_ptr(),
                ba.as_ptr(),
                self.conv.as_ptr(),
                self.a_log.as_ptr(),
                self.dt_bias.as_ptr(),
                self.norm.as_ptr(),
                state.history.as_mut_ptr(),
                state.recurrent.as_mut_ptr(),
                scratch.convolved.as_mut_ptr(),
                scratch.output.as_mut_ptr(),
                indices,
                i32::try_from(rows)?,
                state.stream_state,
                stream.raw(),
            )
        };
        check_cuda(code, "advance NVIDIA Qwen Gated DeltaNet state")
    }

    pub(crate) fn verify(
        &self,
        input: &GdnPrefillInput<'_>,
        state: &GdnState,
        verified: &mut GdnVerification,
        scratch: &mut GdnScratch,
        source: GdnVerificationRows<'_>,
        stream: &Q35Stream,
    ) -> Result<()> {
        let GdnPrefillInput {
            qkvz,
            ba,
            rows,
            slot,
        } = *input;
        let GdnVerificationRows {
            offset,
            fork,
            lineage,
        } = source;
        let (fork_rows, ancestor_rows) = if let Some(fork) = fork {
            ensure!(fork.rows > 0 && fork.request < fork.ancestors.len(), "invalid GDN fork");
            (fork.rows, fork.ancestors.as_ptr().wrapping_add(fork.request))
        } else {
            (0, std::ptr::null())
        };
        let end = offset + rows + fork_rows;
        let capacity = if lineage.is_some() {
            crate::attention::TREE_NODES
        } else {
            MAX_ROWS
        };
        ensure!(
            lineage.is_none_or(|route| fork_rows == 0 && route.len() >= rows * MAX_ROWS),
            "incompatible Gated DeltaNet tree lineage"
        );
        let lineage = lineage.map_or(std::ptr::null(), Q35Buf::as_ptr);
        ensure!(
            (1..=capacity).contains(&(rows + fork_rows))
                && end <= scratch.rows
                && end <= verified.rows
                && slot < state.rows
                && qkvz.len() >= end * QKVZ_WIDTH
                && ba.len() >= end * BA_WIDTH,
            "incompatible Gated DeltaNet verification inputs"
        );
        // SAFETY: The source slot and chronological updates fit separate
        // allocations. Projection and scratch buffers cover the entire suffix.
        let code = unsafe {
            qwen38_gdn_verify_fork(
                qkvz.as_ptr().wrapping_add(offset * QKVZ_WIDTH),
                ba.as_ptr().wrapping_add(offset * BA_WIDTH),
                self.conv.as_ptr(),
                self.a_log.as_ptr(),
                self.dt_bias.as_ptr(),
                self.norm.as_ptr(),
                state.history.as_ptr().wrapping_add(slot * HISTORY_ELEMENTS),
                state.recurrent.as_ptr().wrapping_add(slot * STATE_ELEMENTS),
                verified.history.as_mut_ptr().wrapping_add(offset * HISTORY_ELEMENTS),
                verified.updates.as_mut_ptr().wrapping_add(offset * UPDATE_ELEMENTS),
                scratch.convolved.as_mut_ptr().wrapping_add(offset * CONV_WIDTH),
                scratch.output.as_mut_ptr().wrapping_add(offset * qwen35::SSM_INNER_SIZE),
                i32::try_from(rows)?,
                i32::try_from(fork_rows)?,
                ancestor_rows,
                lineage,
                stream.raw(),
            )
        };
        check_cuda(code, "verify chronological NVIDIA Qwen Gated DeltaNet state")
    }

    /// Process prompt rows in time order and update the selected request state.
    ///
    /// Use the same state and stream for subsequent chunks or decode. A fresh slot
    /// starts from zeroed history and state. Use multiples of 64 for nonfinal
    /// chunks to match the reference's recurrent tile boundaries.
    ///
    /// # Errors
    /// Returns an error for incompatible buffers, chunk length, slot, or device launch failure.
    pub fn prefill(
        &self,
        input: &GdnPrefillInput<'_>,
        state: &mut GdnState,
        scratch: &mut GdnPrefillScratch,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.prefill_with_checkpoint(input, state, scratch, None, stream)
    }

    pub(crate) fn prefill_with_checkpoint(
        &self,
        input: &GdnPrefillInput<'_>,
        state: &mut GdnState,
        scratch: &mut GdnPrefillScratch,
        checkpoint: Option<(&mut GdnState, usize)>,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = input.rows;
        ensure!(
            (1..=scratch.rows).contains(&rows) && input.slot < state.rows,
            "invalid Gated DeltaNet prefill geometry for slot {} and {rows} rows",
            input.slot
        );
        ensure!(
            input.qkvz.len() >= rows * QKVZ_WIDTH && input.ba.len() >= rows * BA_WIDTH,
            "Gated DeltaNet prefill inputs are too small for {rows} rows"
        );
        let rows = i32::try_from(rows)?;
        let history = state
            .history
            .as_mut_ptr()
            .wrapping_add(input.slot * HISTORY_ELEMENTS);
        let recurrent = state
            .recurrent
            .as_mut_ptr()
            .wrapping_add(input.slot * STATE_ELEMENTS);

        // SAFETY: The checked inputs, selected history slot and scratch buffers span
        // the complete tensor shapes. Preparation leaves the state read-only.
        let code = unsafe {
            qwen38_gdn_prefill_prepare(
                input.qkvz.as_ptr(),
                input.ba.as_ptr(),
                self.conv.as_ptr(),
                self.a_log.as_ptr(),
                self.dt_bias.as_ptr(),
                history,
                scratch.q.as_mut_ptr(),
                scratch.k.as_mut_ptr(),
                scratch.v.as_mut_ptr(),
                scratch.alpha.as_mut_ptr(),
                scratch.beta.as_mut_ptr(),
                rows,
                stream.raw(),
            )
        };
        check_cuda(
            code,
            "prepare NVIDIA Qwen Gated DeltaNet prompt activations",
        )?;
        let (captured, capture_rows) = if let Some((saved, capture_rows)) = checkpoint {
            const HISTORY_ROWS: usize = qwen35::SSM_CONV_KERNEL - 1;
            ensure!(
                input.slot < saved.rows
                    && (PREFILL_TILE_ROWS..=input.rows).contains(&capture_rows)
                    && capture_rows.is_multiple_of(PREFILL_TILE_ROWS),
                "invalid Gated DeltaNet prompt checkpoint"
            );
            for (dst, src) in (capture_rows - HISTORY_ROWS..capture_rows).enumerate() {
                saved.history.copy_range_from_device(
                    input.slot * HISTORY_ELEMENTS + dst * CONV_WIDTH,
                    input.qkvz,
                    src * QKVZ_WIDTH,
                    CONV_WIDTH,
                    stream,
                )?;
            }
            let captured = saved
                .recurrent
                .as_mut_ptr()
                .wrapping_add(input.slot * STATE_ELEMENTS);
            (captured, i32::try_from(capture_rows)?)
        } else {
            (null_mut(), 0)
        };
        // SAFETY: Each block reads and updates its own head. The initial and final
        // state share storage, and the optional checkpoint is a separate checked slot.
        let code = unsafe {
            qwen38_gdn_prefill_checkpoint(
                scratch.q.as_ptr(),
                scratch.k.as_ptr(),
                scratch.v.as_ptr(),
                scratch.alpha.as_ptr(),
                scratch.beta.as_ptr(),
                recurrent,
                recurrent,
                scratch.output.as_mut_ptr(),
                rows,
                captured,
                capture_rows,
                stream.raw(),
            )
        };
        check_cuda(code, "advance NVIDIA Qwen Gated DeltaNet prompt state")?;
        // SAFETY: The preceding launches have consumed the selected history and
        // initialized the raw output on this stream.
        let code = unsafe {
            qwen38_gdn_prefill_finish(
                input.qkvz.as_ptr(),
                self.norm.as_ptr(),
                history,
                scratch.output.as_mut_ptr(),
                rows,
                stream.raw(),
            )
        };
        check_cuda(code, "normalize NVIDIA Qwen Gated DeltaNet prompt outputs")
    }
}

/// One request's prompt activations and destination state slot.
#[derive(Debug)]
pub struct GdnPrefillInput<'a> {
    /// Merged BF16 QKVZ rows in time order.
    pub qkvz: &'a Q35Buf<u16>,
    /// Merged BF16 B and A rows in the same order.
    pub ba: &'a Q35Buf<u16>,
    /// Number of rows to consume.
    pub rows: usize,
    /// State slot owned by the request.
    pub slot: usize,
}

/// Prompt workspace shared across Gated `DeltaNet` layers on one stream.
#[derive(Debug)]
pub struct GdnPrefillScratch {
    q: Q35Buf<u16>,
    k: Q35Buf<u16>,
    v: Q35Buf<u16>,
    alpha: Q35Buf<f32>,
    beta: Q35Buf<f32>,
    output: Q35Buf<u16>,
    rows: usize,
}

impl GdnPrefillScratch {
    /// Allocate a prompt chunk workspace on the initialized GB10.
    ///
    /// # Errors
    /// Returns an error for unsupported capacity, device setup, or CUDA allocation failure.
    pub fn alloc(rows: usize) -> Result<Self> {
        ensure!(
            (1..=QWEN38_PREFILL_CHUNK_ROWS).contains(&rows),
            "invalid Gated DeltaNet prefill scratch capacity {rows}"
        );
        let workspace = Self {
            q: Q35Buf::alloc(rows * KEY_WIDTH)?,
            k: Q35Buf::alloc(rows * KEY_WIDTH)?,
            v: Q35Buf::alloc(rows * qwen35::SSM_INNER_SIZE)?,
            alpha: Q35Buf::alloc(rows * qwen35::SSM_TIME_STEP_RANK)?,
            beta: Q35Buf::alloc(rows * qwen35::SSM_TIME_STEP_RANK)?,
            output: Q35Buf::alloc(rows * qwen35::SSM_INNER_SIZE)?,
            rows,
        };
        // SAFETY: Allocating the buffers requires an initialized, fixed CUDA device.
        let code = unsafe { qwen38_configure_gdn_prefill() };
        check_cuda(code, "configure NVIDIA Qwen GDN prefill")?;
        Ok(workspace)
    }

    /// Gated BF16 output for the most recent prompt chunk.
    #[must_use]
    pub fn output(&self) -> &Q35Buf<u16> {
        &self.output
    }
}

/// Per-layer state for independent decode rows. Convolution history is BF16
/// and the recurrent state is FP32 in value-by-key order within each head.
#[derive(Debug)]
pub struct GdnState {
    history: Q35Buf<u16>,
    recurrent: Q35Buf<f32>,
    rows: usize,
    stream_state: bool,
}

impl GdnState {
    pub(crate) const fn bytes(rows: usize) -> usize {
        rows * (HISTORY_ELEMENTS * size_of::<u16>() + STATE_ELEMENTS * size_of::<f32>())
    }

    pub(crate) fn capacity(&self) -> usize {
        self.rows
    }

    /// Allocate and zero state for one through sixteen streams.
    /// `active_layers` counts the recurrent layers visited between uses of this
    /// state. Streaming stores reduce cache pressure when that state fills L2.
    ///
    /// # Errors
    /// Returns an error for an unsupported capacity or a failed CUDA operation.
    pub fn alloc(rows: usize, active_layers: usize, stream: &Q35Stream) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "invalid Gated DeltaNet state capacity {rows}"
        );
        Self::allocate(rows, active_layers, stream)
    }

    fn allocate(rows: usize, active_layers: usize, stream: &Q35Stream) -> Result<Self> {
        ensure!(
            (1..=qwen35::NUM_TRUNK_LAYERS).contains(&active_layers),
            "invalid Gated DeltaNet active layer count {active_layers}"
        );
        let working_set = rows * active_layers * STATE_ELEMENTS * size_of::<f32>();
        Ok(Self {
            history: Q35Buf::alloc_zeroed(rows * HISTORY_ELEMENTS, stream)?,
            recurrent: Q35Buf::alloc_zeroed(rows * STATE_ELEMENTS, stream)?,
            rows,
            stream_state: working_set >= hw::L2_CACHE_BYTES,
        })
    }

    /// Reset one request slot in stream order for reuse.
    ///
    /// # Errors
    /// Returns an error for an out-of-range slot or a failed CUDA operation.
    pub fn reset(&mut self, row: usize, stream: &Q35Stream) -> Result<()> {
        ensure!(row < self.rows, "invalid Gated DeltaNet state row {row}");
        self.history
            .zero_range(row * HISTORY_ELEMENTS, HISTORY_ELEMENTS, stream)?;
        self.recurrent
            .zero_range(row * STATE_ELEMENTS, STATE_ELEMENTS, stream)
    }

    pub(crate) fn copy_slot_from(
        &mut self, dst: usize, src: &Self, from: usize, stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(dst < self.rows && from < src.rows, "invalid GDN snapshot rows");
        self.history.copy_range_from_device(
            dst * HISTORY_ELEMENTS, &src.history, from * HISTORY_ELEMENTS, HISTORY_ELEMENTS, stream,
        )?;
        self.recurrent.copy_range_from_device(
            dst * STATE_ELEMENTS, &src.recurrent, from * STATE_ELEMENTS, STATE_ELEMENTS, stream,
        )
    }

    pub(crate) fn copy_slot(&mut self, from: usize, dst: usize, stream: &Q35Stream) -> Result<()> {
        ensure!(from < self.rows && dst < self.rows && from != dst, "invalid GDN slot copy");
        self.history.copy_within_device(
            from * HISTORY_ELEMENTS..(from + 1) * HISTORY_ELEMENTS, dst * HISTORY_ELEMENTS, stream,
        )?;
        self.recurrent.copy_within_device(
            from * STATE_ELEMENTS..(from + 1) * STATE_ELEMENTS, dst * STATE_ELEMENTS, stream,
        )
    }

    #[cfg(test)]
    pub(crate) fn compare_slots(&self, a: usize, b: usize, stream: &Q35Stream) -> Result<usize> {
        let rows = a.max(b) + 1;
        ensure!(rows <= self.rows, "GDN comparison slot exceeds capacity");
        let mut history = vec![0_u16; rows * HISTORY_ELEMENTS];
        let mut state = vec![0_f32; rows * STATE_ELEMENTS];
        self.history.copy_to_host(&mut history, stream)?;
        self.recurrent.copy_to_host(&mut state, stream)?;
        stream.sync()?;
        ensure!(
            history[a * HISTORY_ELEMENTS..(a + 1) * HISTORY_ELEMENTS]
                == history[b * HISTORY_ELEMENTS..(b + 1) * HISTORY_ELEMENTS],
            "BF16 convolution histories differ"
        );
        let a_state = &state[a * STATE_ELEMENTS..(a + 1) * STATE_ELEMENTS];
        let b_state = &state[b * STATE_ELEMENTS..(b + 1) * STATE_ELEMENTS];
        ensure!(
            a_state.iter().zip(b_state).all(|(&x, &y)| x.to_bits() == y.to_bits()),
            "FP32 recurrent states differ"
        );
        Ok(HISTORY_ELEMENTS + STATE_ELEMENTS)
    }
}

/// Convolution history and the exact FP32 recurrence operands for verified rows.
#[derive(Debug)]
pub(crate) struct GdnVerification {
    history: Q35Buf<u16>,
    updates: Q35Buf<f32>,
    rows: usize,
}

pub(crate) struct GdnFork<'a> {
    pub(crate) rows: usize,
    pub(crate) request: usize,
    pub(crate) ancestors: &'a Q35Buf<i32>,
}

pub(crate) struct GdnVerificationRows<'a> {
    pub(crate) offset: usize,
    pub(crate) fork: Option<GdnFork<'a>>,
    pub(crate) lineage: Option<&'a Q35Buf<i32>>,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct GdnCommitPath {
    slot: i32,
    first: i32,
    last: i32,
    accepted: i32,
    shared: i32,
    gap: i32,
}

impl GdnCommitPath {
    pub(crate) fn new(slot: usize, primary: Range<usize>, fork: Range<usize>) -> Result<Self> {
        let accepted = primary.len().saturating_add(fork.len());
        ensure!(
            (1..=MAX_ROWS).contains(&accepted)
                && !primary.is_empty()
                && (fork.is_empty() || fork.start >= primary.end),
            "invalid Gated DeltaNet verified prefix"
        );
        let (last, gap) = if fork.is_empty() {
            (primary.end - 1, 0)
        } else {
            (fork.end - 1, fork.start - primary.end)
        };
        Ok(Self {
            slot: i32::try_from(slot)?,
            first: i32::try_from(primary.start)?,
            last: i32::try_from(last)?,
            accepted: i32::try_from(accepted)?,
            shared: i32::try_from(primary.len())?,
            gap: i32::try_from(gap)?,
        })
    }

    fn fits(self, state: &GdnState, updates: &GdnVerification) -> bool {
        usize::try_from(self.slot).is_ok_and(|slot| slot < state.rows)
            && usize::try_from(self.last).is_ok_and(|last| last < updates.rows)
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct GdnCommitLayer {
    updates: *const f32,
    snapshots: *const u16,
    state: *mut f32,
    history: *mut u16,
}

impl GdnVerification {
    pub(crate) const fn bytes(rows: usize) -> usize {
        rows * (HISTORY_ELEMENTS * size_of::<u16>() + UPDATE_ELEMENTS * size_of::<f32>())
    }

    pub(crate) fn alloc(rows: usize) -> Result<Self> {
        ensure!(
            (1..=QWEN38_VERIFICATION_ROWS).contains(&rows),
            "invalid Gated DeltaNet verification capacity {rows}"
        );
        Ok(Self {
            history: Q35Buf::alloc(rows * HISTORY_ELEMENTS)?,
            updates: Q35Buf::alloc(rows * UPDATE_ELEMENTS)?,
            rows,
        })
    }

    pub(crate) fn commit(
        &self,
        state: &mut GdnState,
        slot: usize,
        primary: Range<usize>,
        fork: Range<usize>,
        stream: &Q35Stream,
    ) -> Result<()> {
        let path = GdnCommitPath::new(slot, primary, fork)?;
        ensure!(path.fits(state, self), "invalid Gated DeltaNet verified prefix");
        // SAFETY: The source rows and destination state are valid, disjoint
        // allocations ordered after verification on the model stream.
        let code = unsafe {
            qwen38_gdn_commit_path(
                self.updates
                    .as_ptr()
                    .wrapping_add(usize::try_from(path.first)? * UPDATE_ELEMENTS),
                self.history.as_ptr().wrapping_add(usize::try_from(path.last)? * HISTORY_ELEMENTS),
                state.recurrent.as_mut_ptr().wrapping_add(slot * STATE_ELEMENTS),
                state.history.as_mut_ptr().wrapping_add(slot * HISTORY_ELEMENTS),
                path.accepted,
                path.shared,
                path.gap,
                stream.raw(),
            )
        };
        check_cuda(code, "commit verified NVIDIA Qwen Gated DeltaNet state")
    }

    pub(crate) fn commit_tree<'a>(
        mut layers: impl Iterator<Item = (&'a mut GdnState, &'a Self)>,
        slot: usize,
        path: &[i32],
        stream: &Q35Stream,
    ) -> Result<()> {
        let last = usize::try_from(*path.last().context("missing accepted GDN tree path")?)?;
        let mut descriptors = [GdnCommitLayer {
            updates: std::ptr::null(),
            snapshots: std::ptr::null(),
            state: null_mut(),
            history: null_mut(),
        }; COMMIT_LAYERS];
        for entry in &mut descriptors {
            let (state, updates) = layers.next().context("missing verified GDN layer")?;
            ensure!(
                slot < state.rows && last < updates.rows,
                "invalid GDN tree state"
            );
            *entry = GdnCommitLayer {
                updates: updates.updates.as_ptr(),
                snapshots: updates.history.as_ptr(),
                state: state.recurrent.as_mut_ptr(),
                history: state.history.as_mut_ptr(),
            };
        }
        ensure!(layers.next().is_none(), "unexpected recurrent layer");
        // SAFETY: The complete tree path and all device buffers were
        // validated. The launcher copies the stack descriptors and path.
        let code = unsafe {
            qwen38_tree_recurrent_commit(
                descriptors.as_ptr(),
                i32::try_from(slot)?,
                i32::try_from(path.len())?,
                path.as_ptr(),
                stream.raw(),
            )
        };
        check_cuda(code, "commit verified NVIDIA Qwen recurrent tree")
    }

    pub(crate) fn commit_batch<'a>(
        mut layers: impl Iterator<Item = (&'a mut GdnState, &'a Self)>,
        paths: &[GdnCommitPath],
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(!paths.is_empty(), "missing Gated DeltaNet commit paths");
        let mut slots = 0_u16;
        for path in paths {
            let slot = usize::try_from(path.slot)?;
            ensure!(slot < MAX_ROWS, "invalid Gated DeltaNet commit slot");
            let bit = 1 << slot;
            ensure!(slots & bit == 0, "repeated Gated DeltaNet commit slot");
            slots |= bit;
        }
        let mut descriptors = [GdnCommitLayer {
            updates: std::ptr::null(),
            snapshots: std::ptr::null(),
            state: null_mut(),
            history: null_mut(),
        }; COMMIT_LAYERS];
        for descriptor in &mut descriptors {
            let (state, verified) = layers.next().context("missing Gated DeltaNet commit layer")?;
            ensure!(
                paths.iter().all(|&path| path.fits(state, verified)),
                "invalid Gated DeltaNet batched verified prefix"
            );
            *descriptor = GdnCommitLayer {
                updates: verified.updates.as_ptr(),
                snapshots: verified.history.as_ptr(),
                state: state.recurrent.as_mut_ptr(),
                history: state.history.as_mut_ptr(),
            };
        }
        ensure!(layers.next().is_none(), "too many Gated DeltaNet commit layers");
        // SAFETY: The launch copies the descriptors. Their device allocations
        // remain live on this stream, with a distinct state slot for each path.
        let code = unsafe {
            qwen38_gdn_commit_batch(
                descriptors.as_ptr(),
                paths.as_ptr(),
                i32::try_from(paths.len())?,
                stream.raw(),
            )
        };
        check_cuda(code, "commit batched verified NVIDIA Qwen Gated DeltaNet state")
    }
}

/// Scratch shared by Gated `DeltaNet` layers on the same stream.
#[derive(Debug)]
pub struct GdnScratch {
    convolved: Q35Buf<u16>,
    output: Q35Buf<u16>,
    rows: usize,
}

impl GdnScratch {
    /// Allocate convolution and gated output space for up to sixteen decode rows.
    ///
    /// # Errors
    /// Returns an error for an unsupported capacity or a failed allocation.
    pub fn alloc(rows: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "invalid Gated DeltaNet scratch capacity {rows}"
        );
        Self::allocate(rows)
    }

    pub(crate) fn alloc_verification(rows: usize) -> Result<Self> {
        ensure!((1..=QWEN38_VERIFICATION_ROWS).contains(&rows), "invalid recurrent verification scratch capacity {rows}");
        Self::allocate(rows)
    }

    fn allocate(rows: usize) -> Result<Self> {
        Ok(Self {
            convolved: Q35Buf::alloc(rows * CONV_WIDTH)?,
            output: Q35Buf::alloc(rows * qwen35::SSM_INNER_SIZE)?,
            rows,
        })
    }

    /// Gated output from the most recent decode step for the active rows.
    #[must_use]
    pub fn output(&self) -> &Q35Buf<u16> {
        &self.output
    }
}
