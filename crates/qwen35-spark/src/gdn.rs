//! Stateful BF16 and FP32 Gated `DeltaNet` decode for NVIDIA Qwen3.8.

use anyhow::{Result, ensure};
use ds_config::{hw, qwen35};

use crate::{
    cuda::{Q35Buf, Q35Stream, check_cuda, ffi::Qwen35Stream},
    nvfp4::Qwen38Checkpoint,
};

/// Number of BF16 elements per row in the merged Q, K, V, Z projection.
pub const QKVZ_WIDTH: usize = CONV_WIDTH + qwen35::SSM_INNER_SIZE;
/// Number of BF16 elements per row in the merged B, A projection.
pub const BA_WIDTH: usize = 2 * qwen35::SSM_TIME_STEP_RANK;

const CONV_WIDTH: usize =
    2 * qwen35::SSM_GROUP_COUNT * qwen35::SSM_STATE_SIZE + qwen35::SSM_INNER_SIZE;
const HISTORY_ELEMENTS: usize = (qwen35::SSM_CONV_KERNEL - 1) * CONV_WIDTH;
const STATE_ELEMENTS: usize = qwen35::SSM_INNER_SIZE * qwen35::SSM_STATE_SIZE;
const MAX_ROWS: usize = 16;

unsafe extern "C" {
    fn qwen38_gdn_decode(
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
        rows: i32,
        stream_state: bool,
        stream: Qwen35Stream,
    ) -> i32;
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
        // SAFETY: The state and scratch allocations hold one independent region per
        // row. Inputs, weight buffers and destinations have the fixed GB10 layouts.
        let code = unsafe {
            qwen38_gdn_decode(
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
                i32::try_from(rows)?,
                state.stream_state,
                stream.raw(),
            )
        };
        check_cuda(code, "advance NVIDIA Qwen Gated DeltaNet state")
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
