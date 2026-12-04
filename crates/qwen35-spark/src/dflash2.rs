//! Native BF16 `DFlash2` proposals for the NVIDIA Sync Qwen3.8 checkpoint.

use std::{ffi::c_void, fs, ops::Range, ptr::null_mut};

use anyhow::{Context, Result, ensure};
use ds_config::{
    hw,
    qwen35::{CONTEXT_LENGTH, HIDDEN_SIZE, VOCAB_SIZE},
    read_proc_meminfo_bytes,
};
use ds_weights::{DType, SafetensorsStore};
use serde_json::{Value, json};

use crate::{
    QWEN38_MAX_SLOTS,
    block::{BlasHandle, DecodeActivations, PREFILL_BLAS_WORKSPACE},
    cuda::{Q35Buf, Q35Event, Q35Stream, check_cuda, ffi::Qwen35Stream},
    decode::Qwen38Decode,
    engine::{RUNTIME_HEADROOM_BYTES, SCRATCH_BUDGET_BYTES},
    nvfp4::Nvfp4DecodeScratch,
};

const LAYERS: usize = 5;
const WIDTH: usize = 17_408;
const HEAD: usize = 128;
const QUERY_HEADS: usize = 32;
const KV_HEADS: usize = 8;
const QUERY_WIDTH: usize = QUERY_HEADS * HEAD;
const KV_WIDTH: usize = KV_HEADS * HEAD;
const QKV_WIDTH: usize = QUERY_WIDTH + 2 * KV_WIDTH;
const CONV_GROUP: usize = 16;
const CONV_COEFFS: usize = 4 * HIDDEN_SIZE / CONV_GROUP;
const RANK: usize = 256;
const CANDIDATES: usize = 16;
const WINDOW: usize = 2_048;
const RING: usize = 4_096;
const ATTENTION_SPLITS: usize = hw::SM_COUNT / KV_HEADS;
const MASK: u32 = 248_070;
/// Decoder layers whose residual outputs condition the NVIDIA Sync draft.
pub const TARGET_LAYERS: [usize; LAYERS] = [5, 19, 33, 47, 61];
/// BF16 features in one concatenated target row.
pub const TARGET_FEATURE_WIDTH: usize = HIDDEN_SIZE * LAYERS;
/// Proposals per draft block. The preceding target token supplies the anchor.
pub const DRAFT_TOKENS: usize = 8;
const QUERIES: usize = DRAFT_TOKENS + 1;

unsafe extern "C" {
    fn qwen38_dflash2_linear(
        handle: *mut c_void,
        weight: *const u16,
        input: *const u16,
        output: *mut u16,
        rows: i32,
        n: i32,
        k: i32,
        workspace: *mut u8,
        workspace_bytes: usize,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_packed_context_in(
        weight: *const u16,
        input: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_tile_context_in(
        weight: *const u16,
        packed: *mut u16,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_tiled_context_in(
        weight: *const u16,
        input: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_norm(
        input: *const u16,
        residual: *mut u16,
        weight: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_convolve(
        input: *const u16,
        coefficients: *const u16,
        kernel: *const u16,
        output: *mut u16,
        side: i32,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_swiglu(
        gate_up: *const u16,
        output: *mut u16,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_collect(
        hidden: *const u16,
        residual: *const u16,
        features: *mut u16,
        tap: i32,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_rope(
        frequencies: *const f32,
        table: *mut u16,
        positions: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_store_context(
        projection: *const u16,
        k_norm: *const u16,
        rope: *const u16,
        cache: *mut u8,
        rows: i32,
        start: i32,
        layer: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_attention(
        qkv: *const u16,
        q_norm: *const u16,
        k_norm: *const u16,
        rope: *const u16,
        position: *const i32,
        cache: *mut u8,
        query: *mut u16,
        output: *mut u16,
        partials: *mut f32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_extract_topk_bf16_batch(
        logits: *const u16,
        stripes: *mut f32,
        stripe_ids: *mut i32,
        values: *mut f32,
        ids: *mut i32,
        vocabulary: i32,
        k: i32,
        rows: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_select(
        projected: *const u16,
        predecessor: *const u16,
        successor: *const u16,
        unary: *const f32,
        ids: *const i32,
        query_ids: *const u32,
        tokens: *mut u32,
        requests: i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_plan_tree(
        projected: *const u16,
        predecessor: *const u16,
        successor: *const u16,
        unary: *const f32,
        ids: *const i32,
        anchor: *const u32,
        position: *const i32,
        edges: *mut f32,
        tokens: *mut u32,
        lengths: *mut i32,
        parents: *mut i32,
        routes: *mut i32,
        stream: Qwen35Stream,
    ) -> i32;
    fn qwen38_dflash2_fork(
        projected: *const u16,
        predecessor: *const u16,
        successor: *const u16,
        unary: *const f32,
        ids: *const i32,
        query_ids: *const u32,
        greedy: *const u32,
        positions: *const i32,
        requests: i32,
        primary_rows: i32,
        edges: *mut f32,
        tokens: *mut u32,
        lengths: *mut i32,
        ancestors: *mut i32,
        stream: Qwen35Stream,
    ) -> i32;
}

pub(crate) struct DFlashForkOutput<'a> {
    pub(crate) tokens: &'a mut Q35Buf<u32>,
    pub(crate) lengths: &'a mut Q35Buf<i32>,
    pub(crate) ancestors: &'a mut Q35Buf<i32>,
}

/// One accepted suffix in a packed, chronological feature batch.
#[derive(Clone, Copy, Default)]
pub(crate) struct DFlash2ContextUpdate {
    pub(crate) slot: usize,
    pub(crate) position: usize,
    pub(crate) rows: usize,
    pub(crate) accepted: usize,
}

/// Concatenated BF16 auxiliary states from one target prefill or verification pass.
#[derive(Debug)]
pub struct DFlash2Features {
    data: Q35Buf<u16>,
}

impl DFlash2Features {
    /// Reserve space for a target chunk on the initialized GB10.
    /// # Errors
    /// Returns an error for invalid capacity or insufficient device memory.
    pub fn alloc(rows: usize) -> Result<Self> {
        ensure!(
            (1..=RING).contains(&rows),
            "invalid target feature capacity"
        );
        require_memory(rows * TARGET_FEATURE_WIDTH * size_of::<u16>())?;
        Ok(Self {
            data: Q35Buf::alloc(rows * TARGET_FEATURE_WIDTH)?,
        })
    }

    /// Device rows laid out in token, target layer, then hidden dimension order.
    #[must_use]
    pub fn data(&self) -> &Q35Buf<u16> {
        &self.data
    }

    pub(crate) fn copy_rows(
        &mut self,
        source: &Self,
        start: usize,
        count: usize,
        output: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.data.copy_range_from_device(
            output * TARGET_FEATURE_WIDTH,
            &source.data,
            start * TARGET_FEATURE_WIDTH,
            count * TARGET_FEATURE_WIDTH,
            stream,
        )
    }

    pub(crate) fn require_rows(&self, rows: usize) -> Result<()> {
        ensure!(
            self.data.len() / TARGET_FEATURE_WIDTH >= rows,
            "DFlash2 target feature buffer is too small"
        );
        Ok(())
    }

    pub(crate) fn capture(
        &mut self,
        layer: usize,
        activations: &DecodeActivations,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let Some(tap) = TARGET_LAYERS.iter().position(|&index| index == layer) else {
            return Ok(());
        };
        // SAFETY: The decoder validated the feature capacity before processing the
        // chunk. Each feature segment receives the BF16 sum of distinct inputs.
        let code = unsafe {
            qwen38_dflash2_collect(
                activations.hidden().as_ptr(),
                activations.residual().as_ptr(),
                self.data.as_mut_ptr(),
                i32::try_from(tap)?,
                i32::try_from(rows)?,
                stream.raw(),
            )
        };
        check_cuda(code, "capture NVIDIA Qwen target features")
    }
}

#[derive(Debug)]
struct Linear {
    weight: Q35Buf<u16>,
    n: usize,
    k: usize,
}

impl Linear {
    fn load(
        store: &SafetensorsStore,
        weights: &[(&str, usize)],
        k: usize,
        stream: &Q35Stream,
    ) -> Result<Self> {
        let slices = weights
            .iter()
            .map(|&(name, n)| tensor(store, name, &[n, k]))
            .collect::<Result<Vec<_>>>()?;
        let n = weights.iter().map(|&(_, n)| n).sum();
        let mut weight = Q35Buf::alloc(n * k)?;
        if let [only] = slices.as_slice() {
            weight.copy_from_bytes_staged(only, stream)?;
        } else {
            weight.copy_from_bytes_staged(&slices.concat(), stream)?;
        }
        Ok(Self { weight, n, k })
    }

    fn run(
        &self,
        blas: &mut Blas,
        input: &Q35Buf<u16>,
        out: &mut Q35Buf<u16>,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.run_rows(blas, input, 0..rows, out, stream)
    }

    fn run_rows(
        &self,
        blas: &mut Blas,
        input: &Q35Buf<u16>,
        source: Range<usize>,
        out: &mut Q35Buf<u16>,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.run_rows_into(blas, input, source, out, 0, stream)
    }

    fn run_rows_into(
        &self,
        blas: &mut Blas,
        input: &Q35Buf<u16>,
        source: Range<usize>,
        out: &mut Q35Buf<u16>,
        first_output_row: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = source.len();
        ensure!(
            rows > 0 && input.len() / self.k >= source.end
                && out.len() / self.n >= first_output_row + rows,
            "invalid DFlash2 BF16 projection geometry"
        );
        // SAFETY: The loaded matrix and checked buffers cover these distinct rows.
        let status = unsafe {
            qwen38_dflash2_linear(
                blas.handle.raw(),
                self.weight.as_ptr(),
                input.as_ptr().wrapping_add(source.start * self.k),
                out.as_mut_ptr().wrapping_add(first_output_row * self.n),
                i32::try_from(rows)?,
                i32::try_from(self.n)?,
                i32::try_from(self.k)?,
                blas.workspace.as_mut_ptr(),
                blas.workspace.len(),
                stream.raw(),
            )
        };
        ensure!(
            status == 0,
            "DFlash2 BF16 projection failed, cuBLAS status {status}"
        );
        Ok(())
    }
}

#[derive(Debug)]
struct Blas {
    handle: BlasHandle,
    workspace: Q35Buf<u8>,
}

#[derive(Debug)]
struct ContextLane {
    stream: Q35Stream,
    done: Q35Event,
    blas: Blas,
}

const CONTEXT_BATCH_REQUESTS: usize = 4;
const PACKED_CONTEXT_ROWS: usize = 32;

#[derive(Debug)]
struct ContextBatch {
    ready: Q35Event,
    lanes: Vec<ContextLane>,
    packed_input: Option<Q35Buf<u16>>,
    tiled_weights: Option<Q35Buf<u16>>,
}

impl ContextBatch {
    fn load(requests: usize, context_in: &Linear, stream: &Q35Stream) -> Result<Option<Self>> {
        if requests == 1 || !BlasHandle::supports_validated_reductions() {
            return Ok(None);
        }
        let extras = requests.min(CONTEXT_BATCH_REQUESTS) - 1;
        let tiled = requests >= CONTEXT_BATCH_REQUESTS
            && std::env::var_os("QWEN38_EXPERIMENT_TILED_CONTEXT_IN").is_some_and(|v| v == "1");
        let packed = tiled
            || (requests >= CONTEXT_BATCH_REQUESTS
                && std::env::var_os("QWEN38_EXPERIMENT_PACKED_CONTEXT_IN").is_some_and(|v| v == "1"));
        let packed_words = if packed {
            PACKED_CONTEXT_ROWS * TARGET_FEATURE_WIDTH
        } else {
            0
        };
        let scratch_bytes = extras * PREFILL_BLAS_WORKSPACE + packed_words * size_of::<u16>();
        if require_memory(scratch_bytes).is_err() {
            return Ok(None);
        }
        let tiled_weights = if tiled {
            require_memory(scratch_bytes + context_in.weight.len() * size_of::<u16>())?;
            Some(tile_context_in(&context_in.weight, stream)?)
        } else {
            None
        };
        let lanes = (0..extras)
            .map(|_| {
                Ok(ContextLane {
                    stream: Q35Stream::new()?,
                    done: Q35Event::new()?,
                    blas: Blas {
                        handle: BlasHandle::new()?,
                        workspace: Q35Buf::alloc(PREFILL_BLAS_WORKSPACE)?,
                    },
                })
            })
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            ready: Q35Event::new()?,
            lanes,
            packed_input: if packed {
                Some(Q35Buf::alloc_zeroed(packed_words, stream)?)
            } else {
                None
            },
            tiled_weights,
        }))
    }
}

fn tile_context_in(weight: &Q35Buf<u16>, stream: &Q35Stream) -> Result<Q35Buf<u16>> {
    ensure!(
        weight.len() == HIDDEN_SIZE * TARGET_FEATURE_WIDTH,
        "invalid DFlash2 context-in weight shape"
    );
    let mut tiled = Q35Buf::alloc(weight.len())?;
    // SAFETY: Both buffers are aligned and contain every BF16 value in the fixed matrix.
    let code = unsafe {
        qwen38_dflash2_tile_context_in(weight.as_ptr(), tiled.as_mut_ptr(), stream.raw())
    };
    check_cuda(code, "tile DFlash2 context-in weights")?;
    Ok(tiled)
}

#[derive(Debug)]
struct Convolution {
    kernel: Q35Buf<u16>,
    coefficients: Linear,
}

impl Convolution {
    fn load(store: &SafetensorsStore, prefix: &str, stream: &Q35Stream) -> Result<Self> {
        let kernel = upload(
            store,
            &format!("{prefix}.base_kernel"),
            &[2, 2, HIDDEN_SIZE],
            stream,
        )?;
        let coefficients = Linear::load(
            store,
            &[(&format!("{prefix}.kernel_projection.weight"), CONV_COEFFS)],
            HIDDEN_SIZE,
            stream,
        )?;
        Ok(Self {
            kernel,
            coefficients,
        })
    }

    fn apply(
        &self,
        input: &Q35Buf<u16>,
        coefficients: &Q35Buf<u16>,
        output: &mut Q35Buf<u16>,
        side: i32,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        // SAFETY: Buffers hold every requested row and each block has its own two-tap convolution.
        let code = unsafe {
            qwen38_dflash2_convolve(
                input.as_ptr(),
                coefficients.as_ptr(),
                self.kernel.as_ptr(),
                output.as_mut_ptr(),
                side,
                i32::try_from(rows)?,
                stream.raw(),
            )
        };
        check_cuda(code, "apply DFlash2 grouped convolution")
    }
}

#[derive(Debug)]
struct Layer {
    input_norm: Q35Buf<u16>,
    attention_conv: Convolution,
    qkv: Linear,
    q_norm: Q35Buf<u16>,
    k_norm: Q35Buf<u16>,
    output: Linear,
    middle_norm: Q35Buf<u16>,
    mlp_conv: Convolution,
    gate_up: Linear,
    down: Linear,
}

impl Layer {
    fn load(store: &SafetensorsStore, i: usize, stream: &Q35Stream) -> Result<Self> {
        let layer = format!("layers.{i}");
        let attn = format!("{layer}.self_attn");
        let mlp = format!("{layer}.mlp");
        Ok(Self {
            input_norm: upload(
                store,
                &format!("{layer}.input_layernorm.weight"),
                &[HIDDEN_SIZE],
                stream,
            )?,
            attention_conv: Convolution::load(store, &format!("{layer}.attention_conv"), stream)?,
            qkv: Linear::load(
                store,
                &[
                    (&format!("{attn}.q_proj.weight"), QUERY_WIDTH),
                    (&format!("{attn}.k_proj.weight"), KV_WIDTH),
                    (&format!("{attn}.v_proj.weight"), KV_WIDTH),
                ],
                HIDDEN_SIZE,
                stream,
            )?,
            q_norm: upload(store, &format!("{attn}.q_norm.weight"), &[HEAD], stream)?,
            k_norm: upload(store, &format!("{attn}.k_norm.weight"), &[HEAD], stream)?,
            output: Linear::load(
                store,
                &[(&format!("{attn}.o_proj.weight"), HIDDEN_SIZE)],
                QUERY_WIDTH,
                stream,
            )?,
            middle_norm: upload(
                store,
                &format!("{layer}.post_attention_layernorm.weight"),
                &[HIDDEN_SIZE],
                stream,
            )?,
            mlp_conv: Convolution::load(store, &format!("{layer}.mlp_conv"), stream)?,
            gate_up: Linear::load(
                store,
                &[
                    (&format!("{mlp}.gate_proj.weight"), WIDTH),
                    (&format!("{mlp}.up_proj.weight"), WIDTH),
                ],
                HIDDEN_SIZE,
                stream,
            )?,
            down: Linear::load(
                store,
                &[(&format!("{mlp}.down_proj.weight"), HIDDEN_SIZE)],
                WIDTH,
                stream,
            )?,
        })
    }

    fn attend(
        &self,
        buffers: &mut Buffers,
        contexts: &mut [&mut DFlash2Context],
        rope: &Q35Buf<u16>,
        blas: &mut Blas,
        layer: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let rows = contexts.len() * QUERIES;
        norm(
            &buffers.hidden,
            (layer != 0).then_some(&mut buffers.residual),
            &self.input_norm,
            &mut buffers.normalized,
            rows,
            stream,
        )?;
        self.attention_conv.coefficients.run(
            blas,
            &buffers.normalized,
            &mut buffers.coefficients,
            rows,
            stream,
        )?;
        self.attention_conv.apply(
            &buffers.normalized,
            &buffers.coefficients,
            &mut buffers.convolved,
            0,
            rows,
            stream,
        )?;
        self.qkv
            .run(blas, &buffers.convolved, &mut buffers.qkv, rows, stream)?;
        for (request, context) in contexts.iter_mut().enumerate() {
            self.attend_block(buffers, &mut context.layers[layer], rope, request, stream)?;
        }
        self.output.run(
            blas,
            &buffers.attention,
            &mut buffers.projected,
            rows,
            stream,
        )?;
        self.attention_conv.apply(
            &buffers.projected,
            &buffers.coefficients,
            &mut buffers.hidden,
            1,
            rows,
            stream,
        )
    }

    fn attend_block(
        &self,
        buffers: &mut Buffers,
        cache: &mut Q35Buf<u8>,
        rope: &Q35Buf<u16>,
        request: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let row = request * QUERIES;
        // SAFETY: Each draft block has its own position, activations, and KV ring.
        // These calls share the attention reduction scratch in stream order.
        let code = unsafe {
            qwen38_dflash2_attention(
                buffers.qkv.as_ptr().wrapping_add(row * QKV_WIDTH),
                self.q_norm.as_ptr(),
                self.k_norm.as_ptr(),
                rope.as_ptr(),
                buffers.position.as_ptr().wrapping_add(request),
                cache.as_mut_ptr(),
                buffers.query.as_mut_ptr().wrapping_add(row * QUERY_WIDTH),
                buffers
                    .attention
                    .as_mut_ptr()
                    .wrapping_add(row * QUERY_WIDTH),
                buffers.partials.as_mut_ptr(),
                stream.raw(),
            )
        };
        check_cuda(code, "run DFlash2 sliding attention")
    }

    fn feed_forward(
        &self,
        buffers: &mut Buffers,
        blas: &mut Blas,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        norm(
            &buffers.hidden,
            Some(&mut buffers.residual),
            &self.middle_norm,
            &mut buffers.normalized,
            rows,
            stream,
        )?;
        self.mlp_conv.coefficients.run(
            blas,
            &buffers.normalized,
            &mut buffers.coefficients,
            rows,
            stream,
        )?;
        self.mlp_conv.apply(
            &buffers.normalized,
            &buffers.coefficients,
            &mut buffers.convolved,
            0,
            rows,
            stream,
        )?;
        self.gate_up
            .run(blas, &buffers.convolved, &mut buffers.gate_up, rows, stream)?;
        // SAFETY: Both buffers contain the fixed merged gate/up and activation geometries.
        let code = unsafe {
            qwen38_dflash2_swiglu(
                buffers.gate_up.as_ptr(),
                buffers.activated.as_mut_ptr(),
                i32::try_from(rows)?,
                stream.raw(),
            )
        };
        check_cuda(code, "apply DFlash2 SwiGLU")?;
        self.down.run(
            blas,
            &buffers.activated,
            &mut buffers.projected,
            rows,
            stream,
        )?;
        self.mlp_conv.apply(
            &buffers.projected,
            &buffers.coefficients,
            &mut buffers.hidden,
            1,
            rows,
            stream,
        )
    }
}

#[derive(Debug)]
struct Buffers {
    query_ids: Q35Buf<u32>,
    position: Q35Buf<i32>,
    hidden: Q35Buf<u16>,
    residual: Q35Buf<u16>,
    normalized: Q35Buf<u16>,
    coefficients: Q35Buf<u16>,
    convolved: Q35Buf<u16>,
    qkv: Q35Buf<u16>,
    query: Q35Buf<u16>,
    attention: Q35Buf<u16>,
    partials: Q35Buf<f32>,
    projected: Q35Buf<u16>,
    gate_up: Q35Buf<u16>,
    activated: Q35Buf<u16>,
    sampled_hidden: Q35Buf<u16>,
    head: Nvfp4DecodeScratch,
    logits: Q35Buf<u16>,
    stripes: Q35Buf<f32>,
    stripe_ids: Q35Buf<i32>,
    unary: Q35Buf<f32>,
    candidate_ids: Q35Buf<i32>,
    selection: Q35Buf<u16>,
    proposals: Q35Buf<u32>,
    fork_edges: Q35Buf<f32>,
}

impl Buffers {
    fn alloc(requests: usize) -> Result<Self> {
        let queries = requests * QUERIES;
        let samples = requests * DRAFT_TOKENS;
        let hidden = queries * HIDDEN_SIZE;
        let candidate_slots = samples * CANDIDATES;
        Ok(Self {
            query_ids: Q35Buf::alloc(queries)?,
            position: Q35Buf::alloc(requests)?,
            hidden: Q35Buf::alloc(hidden)?,
            residual: Q35Buf::alloc(hidden)?,
            normalized: Q35Buf::alloc(hidden)?,
            coefficients: Q35Buf::alloc(queries * CONV_COEFFS)?,
            convolved: Q35Buf::alloc(hidden)?,
            qkv: Q35Buf::alloc(queries * QKV_WIDTH)?,
            query: Q35Buf::alloc(queries * QUERY_WIDTH)?,
            attention: Q35Buf::alloc(queries * QUERY_WIDTH)?,
            partials: Q35Buf::alloc(QUERIES * QUERY_HEADS * ATTENTION_SPLITS * (HEAD + 2))?,
            projected: Q35Buf::alloc(hidden)?,
            gate_up: Q35Buf::alloc(queries * 2 * WIDTH)?,
            activated: Q35Buf::alloc(queries * WIDTH)?,
            sampled_hidden: Q35Buf::alloc(samples * HIDDEN_SIZE)?,
            head: Nvfp4DecodeScratch::alloc(samples, HIDDEN_SIZE)?,
            logits: Q35Buf::alloc(samples * VOCAB_SIZE)?,
            stripes: Q35Buf::alloc(candidate_slots * hw::SM_COUNT)?,
            stripe_ids: Q35Buf::alloc(candidate_slots * hw::SM_COUNT)?,
            unary: Q35Buf::alloc(candidate_slots)?,
            candidate_ids: Q35Buf::alloc(candidate_slots)?,
            selection: Q35Buf::alloc(samples * RANK)?,
            proposals: Q35Buf::alloc(samples)?,
            fork_edges: Q35Buf::alloc(samples * CANDIDATES * CANDIDATES)?,
        })
    }
}

/// Private E4M3 sliding-window cache for one draft sequence.
#[derive(Debug)]
pub struct DFlash2Context {
    layers: Vec<Q35Buf<u8>>,
    start: usize,
    next: usize,
}

impl DFlash2Context {
    pub(crate) const BYTES: usize = LAYERS * RING * 2 * KV_WIDTH;

    pub(crate) const fn position(&self) -> usize {
        self.next
    }

    pub(crate) fn ready(&self, position: usize) -> bool {
        self.next == position
            && position <= CONTEXT_LENGTH - QUERIES
            && self.start <= position.saturating_sub(WINDOW - 1)
    }

    pub(crate) fn copy_from(&mut self, source: &Self, stream: &Q35Stream) -> Result<()> {
        for (target, layer) in self.layers.iter_mut().zip(&source.layers) {
            target.copy_range_from_device(0, layer, 0, layer.len(), stream)?;
        }
        self.start = source.start;
        self.next = source.next;
        Ok(())
    }

    pub(crate) fn copy_prefix_from(
        &mut self,
        source: &Self,
        end: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        ensure!(
            (source.start.max(source.next.saturating_sub(RING - WINDOW))..=source.next)
                .contains(&end),
            "DFlash2 snapshot is outside the retained window"
        );
        self.copy_from(source, stream)?;
        self.next = end;
        Ok(())
    }

    /// Reset the logical context at `position`. Populate the visible window before proposing.
    /// # Errors
    /// Returns an error if the position exceeds the checkpoint context limit.
    pub fn reset(&mut self, position: usize) -> Result<()> {
        ensure!(
            position <= CONTEXT_LENGTH,
            "DFlash2 context position is out of range"
        );
        self.start = position;
        self.next = position;
        Ok(())
    }
}

/// Five BF16 draft layers, their context projection, and the `DFlash2` candidate selector.
#[derive(Debug)]
pub struct DFlash2Draft {
    layers: Vec<Layer>,
    rope: Q35Buf<u16>,
    context_in: Linear,
    context_norm: Q35Buf<u16>,
    context_kv: Linear,
    context_rows: usize,
    context_hidden: Q35Buf<u16>,
    context_projected: Q35Buf<u16>,
    context_packed: Q35Buf<u16>,
    context_batch: Option<ContextBatch>,
    final_norm: Q35Buf<u16>,
    selector: Linear,
    predecessor: Q35Buf<u16>,
    successor: Q35Buf<u16>,
    blas: Blas,
    buffers: Buffers,
}

impl DFlash2Draft {
    /// Load the fixed draft snapshot and allocate reusable workspace on the target stream.
    /// # Errors
    /// Returns an error for incompatible weights or capacity, insufficient memory, or CUDA failure.
    pub fn load(target: &Qwen38Decode, context_rows: usize) -> Result<Self> {
        Self::load_with_requests(target, context_rows, 1)
    }

    pub(crate) fn load_with_requests(
        target: &Qwen38Decode,
        context_rows: usize,
        requests: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=RING).contains(&context_rows) && (1..=QWEN38_MAX_SLOTS).contains(&requests),
            "invalid DFlash2 context batch capacity"
        );
        let dir = ds_config::require_qwen38_dflash2()?;
        validate_config(&serde_json::from_slice(&fs::read(
            dir.join("config.json"),
        )?)?)?;
        let store = SafetensorsStore::open_single_file(&dir)?;
        let bytes = store
            .iter_metas()
            .try_fold(0_usize, |total, meta| total.checked_add(meta.byte_len))
            .context("DFlash2 checkpoint size overflow")?;
        require_memory(bytes + SCRATCH_BUDGET_BYTES)?;
        let stream = target.stream();
        let layers = (0..LAYERS)
            .map(|i| Layer::load(&store, i, stream))
            .collect::<Result<_>>()?;
        let kv_names: Vec<_> = (0..LAYERS)
            .flat_map(|i| {
                ["k", "v"].map(move |kind| format!("layers.{i}.self_attn.{kind}_proj.weight"))
            })
            .collect();
        let kv_parts: Vec<_> = kv_names
            .iter()
            .map(|name| (name.as_str(), KV_WIDTH))
            .collect();
        let mut buffers = Buffers::alloc(requests)?;
        buffers.query_ids.copy_from_host(
            &[MASK; QUERIES * QWEN38_MAX_SLOTS][..requests * QUERIES],
            stream,
        )?;
        let context_in = Linear::load(
            &store,
            &[("fc.weight", HIDDEN_SIZE)],
            TARGET_FEATURE_WIDTH,
            stream,
        )?;
        let result = Self {
            layers,
            rope: rotary_table(stream)?,
            context_norm: upload(&store, "hidden_norm.weight", &[HIDDEN_SIZE], stream)?,
            context_kv: Linear::load(&store, &kv_parts, HIDDEN_SIZE, stream)?,
            context_rows,
            context_hidden: Q35Buf::alloc(context_rows * HIDDEN_SIZE)?,
            context_projected: Q35Buf::alloc(context_rows * HIDDEN_SIZE)?,
            context_packed: Q35Buf::alloc(context_rows * LAYERS * 2 * KV_WIDTH)?,
            context_batch: ContextBatch::load(requests, &context_in, stream)?,
            final_norm: upload(&store, "norm.weight", &[HIDDEN_SIZE], stream)?,
            selector: Linear::load(
                &store,
                &[("candidate_selector.hidden_projection.weight", RANK)],
                HIDDEN_SIZE,
                stream,
            )?,
            predecessor: upload(
                &store,
                "candidate_selector.predecessor_codebook",
                &[VOCAB_SIZE, RANK],
                stream,
            )?,
            successor: upload(
                &store,
                "candidate_selector.successor_codebook",
                &[VOCAB_SIZE, RANK],
                stream,
            )?,
            blas: Blas {
                handle: BlasHandle::new()?,
                workspace: Q35Buf::alloc(PREFILL_BLAS_WORKSPACE)?,
            },
            buffers,
            context_in,
        };
        stream.sync()?;
        Ok(result)
    }

    /// Reserve a window cache for one request, on the same device as this drafter.
    /// # Errors
    /// Returns an error if the cache cannot be allocated within device headroom.
    pub fn context(&self) -> Result<DFlash2Context> {
        require_memory(DFlash2Context::BYTES)?;
        let layers = (0..LAYERS)
            .map(|_| Q35Buf::alloc(RING * 2 * KV_WIDTH))
            .collect::<Result<_>>()?;
        Ok(DFlash2Context {
            layers,
            start: 0,
            next: 0,
        })
    }

    /// Project `rows` target features and append their `accepted` prefix to the draft cache.
    /// Keeping the complete verifier batch for projection preserves its BF16 reduction shape.
    /// # Errors
    /// Returns an error for incompatible geometry, chronology, or failed CUDA operations.
    pub fn append_context(
        &mut self,
        context: &mut DFlash2Context,
        target: &Qwen38Decode,
        start: usize,
        features: &Q35Buf<u16>,
        rows: usize,
        accepted: usize,
    ) -> Result<()> {
        self.append_context_rows(context, target, start, features, 0..rows, accepted)
    }

    pub(crate) fn append_context_rows(
        &mut self,
        context: &mut DFlash2Context,
        target: &Qwen38Decode,
        start: usize,
        features: &Q35Buf<u16>,
        source: Range<usize>,
        accepted: usize,
    ) -> Result<()> {
        let rows = source.len();
        ensure!(
            start == context.next
                && (1..=self.context_rows).contains(&rows)
                && start <= CONTEXT_LENGTH - rows
                && (1..=rows).contains(&accepted)
                && features.len() / TARGET_FEATURE_WIDTH >= source.end,
            "invalid DFlash2 target context append"
        );
        let stream = target.stream();
        self.context_in.run_rows(
            &mut self.blas,
            features,
            source,
            &mut self.context_hidden,
            stream,
        )?;
        self.project_context_kv(rows, stream)?;
        self.store_context(context, start, 0, accepted, stream)
    }

    pub(crate) fn can_batch_contexts(&self) -> bool {
        self.context_batch.is_some()
    }

    pub(crate) fn append_context_batch(
        &mut self,
        contexts: &mut [DFlash2Context],
        features: &Q35Buf<u16>,
        updates: &[DFlash2ContextUpdate],
        target: &Qwen38Decode,
    ) -> Result<()> {
        let group_size = self
            .context_batch
            .as_ref()
            .context("DFlash2 context batching is disabled")?
            .lanes
            .len()
            + 1;
        let rows = updates.iter().map(|update| update.rows).sum::<usize>();
        ensure!(
            (2..=contexts.len().min(QWEN38_MAX_SLOTS)).contains(&updates.len())
                && rows <= self.context_rows
                && rows <= features.len() / TARGET_FEATURE_WIDTH,
            "invalid packed DFlash2 context geometry"
        );
        let mut used_slots = 0_u16;
        for update in updates {
            ensure!(
                update.slot < contexts.len().min(QWEN38_MAX_SLOTS)
                    && used_slots & (1 << update.slot) == 0
                    && (2..=QUERIES).contains(&update.rows)
                    && (1..=update.rows).contains(&update.accepted)
                    && update.position == contexts[update.slot].next
                    && update.position <= CONTEXT_LENGTH - update.rows,
                "invalid packed DFlash2 context append"
            );
            used_slots |= 1 << update.slot;
        }

        let stream = target.stream();
        let mut input_row = 0;
        for group in updates.chunks(group_size) {
            let rows = group.iter().map(|update| update.rows).sum::<usize>();
            if let [update] = group {
                self.append_context_rows(
                    &mut contexts[update.slot],
                    target,
                    update.position,
                    features,
                    input_row..input_row + rows,
                    update.accepted,
                )?;
            } else {
                self.append_context_group(contexts, features, group, input_row, rows, stream)?;
            }
            input_row += rows;
        }
        Ok(())
    }

    fn append_context_group(
        &mut self,
        contexts: &mut [DFlash2Context],
        features: &Q35Buf<u16>,
        updates: &[DFlash2ContextUpdate],
        input_row: usize,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.project_context_in_group(features, updates, input_row, rows, stream)?;

        // All validated 2..=9-row context-KV calls have the same FP32
        // reduction as the combined shape. Single-row updates use the serial path.
        self.project_context_kv(rows, stream)?;
        let mut offset = 0;
        for update in updates {
            self.store_context(
                &mut contexts[update.slot],
                update.position,
                offset,
                update.accepted,
                stream,
            )?;
            offset += update.rows;
        }
        Ok(())
    }

    fn project_context_in_group(
        &mut self,
        features: &Q35Buf<u16>,
        updates: &[DFlash2ContextUpdate],
        input_row: usize,
        rows: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let batch = self
            .context_batch
            .as_mut()
            .context("DFlash2 context batching is disabled")?;
        if let Some(input) = batch
            .packed_input
            .as_mut()
            .filter(|_| updates.len() == CONTEXT_BATCH_REQUESTS && rows <= PACKED_CONTEXT_ROWS)
        {
            input.copy_range_from_device(
                0,
                features,
                input_row * TARGET_FEATURE_WIDTH,
                rows * TARGET_FEATURE_WIDTH,
                stream,
            )?;
            let project = if batch.tiled_weights.is_some() {
                qwen38_dflash2_tiled_context_in
            } else {
                qwen38_dflash2_packed_context_in
            };
            let weight = batch.tiled_weights.as_ref().unwrap_or(&self.context_in.weight);
            // SAFETY: The input always holds two full row tiles. The checked
            // output geometry covers every valid row written by the kernel.
            let code = unsafe {
                project(
                    weight.as_ptr(),
                    input.as_ptr(),
                    self.context_hidden.as_mut_ptr(),
                    i32::try_from(rows)?,
                    stream.raw(),
                )
            };
            return check_cuda(code, "project packed DFlash2 context input");
        }
        // Keep each context-in GEMM's row count and workspace while the CUDA
        // streams run the independent projections concurrently.
        batch.ready.record(stream)?;
        let first = updates[0].rows;
        let mut offset = first;
        for (update, lane) in updates[1..].iter().zip(&mut batch.lanes) {
            batch.ready.wait(&lane.stream)?;
            self.context_in.run_rows_into(
                &mut lane.blas,
                features,
                input_row + offset..input_row + offset + update.rows,
                &mut self.context_hidden,
                offset,
                &lane.stream,
            )?;
            lane.done.record(&lane.stream)?;
            offset += update.rows;
        }
        self.context_in.run_rows(
            &mut self.blas,
            features,
            input_row..input_row + first,
            &mut self.context_hidden,
            stream,
        )?;
        for lane in &batch.lanes[..updates.len() - 1] {
            lane.done.wait(stream)?;
        }

        Ok(())
    }

    fn project_context_kv(&mut self, rows: usize, stream: &Q35Stream) -> Result<()> {
        norm(
            &self.context_hidden,
            None,
            &self.context_norm,
            &mut self.context_projected,
            rows,
            stream,
        )?;
        self.context_kv.run(
            &mut self.blas,
            &self.context_projected,
            &mut self.context_packed,
            rows,
            stream,
        )
    }

    fn store_context(
        &self,
        context: &mut DFlash2Context,
        start: usize,
        first_row: usize,
        accepted: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        let projection = self.context_packed.as_ptr()
            .wrapping_add(first_row * LAYERS * 2 * KV_WIDTH);
        for (i, (layer, cache)) in self.layers.iter().zip(&mut context.layers).enumerate() {
            // SAFETY: Each row has one checked, distinct ring position within this batch.
            let code = unsafe {
                qwen38_dflash2_store_context(
                    projection,
                    layer.k_norm.as_ptr(),
                    self.rope.as_ptr(),
                    cache.as_mut_ptr(),
                    i32::try_from(accepted)?,
                    i32::try_from(start)?,
                    i32::try_from(i)?,
                    stream.raw(),
                )
            };
            check_cuda(code, "append DFlash2 E4M3 context")?;
        }
        context.next += accepted;
        Ok(())
    }

    /// Propose eight greedy tokens using the confirmed target context and preceding anchor.
    /// The caller verifies and accepts tokens before appending their target features.
    /// # Errors
    /// Returns an error for an incomplete window, invalid anchor, or failed inference.
    pub fn propose(
        &mut self,
        context: &mut DFlash2Context,
        target: &Qwen38Decode,
        anchor: u32,
    ) -> Result<[u32; DRAFT_TOKENS]> {
        self.stage(context, target, anchor)?;
        self.forward(context, target)?;
        self.read_proposals(target)
    }

    pub(crate) fn stage(
        &mut self,
        context: &DFlash2Context,
        target: &Qwen38Decode,
        anchor: u32,
    ) -> Result<()> {
        ensure!(
            usize::try_from(anchor)? < VOCAB_SIZE && context.ready(context.next),
            "DFlash2 proposal requires a complete context window and valid anchor"
        );
        let mut ids = [MASK; QUERIES];
        ids[0] = anchor;
        self.buffers
            .query_ids
            .copy_from_host(&ids, target.stream())?;
        self.buffers
            .position
            .copy_from_host(&[i32::try_from(context.next)?], target.stream())
    }

    pub(crate) fn stage_device(
        &mut self,
        anchors: &Q35Buf<u32>,
        positions: &Q35Buf<i32>,
        row: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        self.buffers
            .query_ids
            .copy_range_from_device(row * QUERIES, anchors, row, 1, stream)?;
        self.buffers
            .position
            .copy_range_from_device(row, positions, row, 1, stream)
    }

    pub(crate) fn forward(
        &mut self,
        context: &mut DFlash2Context,
        target: &Qwen38Decode,
    ) -> Result<()> {
        self.forward_requests(&mut [context], target)
    }

    pub(crate) fn forward_requests(
        &mut self,
        contexts: &mut [&mut DFlash2Context],
        target: &Qwen38Decode,
    ) -> Result<()> {
        let stream = target.stream();
        let requests = contexts.len();
        ensure!(
            (1..=self.buffers.position.len()).contains(&requests),
            "invalid DFlash2 request count"
        );
        let rows = requests * QUERIES;
        begin(&mut self.buffers, target, rows)?;
        let b = &mut self.buffers;
        for (i, layer) in self.layers.iter().enumerate() {
            layer.attend(b, contexts, &self.rope, &mut self.blas, i, stream)?;
            layer.feed_forward(b, &mut self.blas, rows, stream)?;
        }
        norm(
            &b.hidden,
            Some(&mut b.residual),
            &self.final_norm,
            &mut b.normalized,
            rows,
            stream,
        )?;
        let sampled_words = DRAFT_TOKENS * HIDDEN_SIZE;
        for request in 0..requests {
            b.sampled_hidden.copy_range_from_device(
                request * sampled_words,
                &b.normalized,
                (request * QUERIES + 1) * HIDDEN_SIZE,
                sampled_words,
                stream,
            )?;
        }
        let samples = requests * DRAFT_TOKENS;
        target.score_draft(&b.sampled_hidden, &mut b.logits, &mut b.head, samples)?;
        // SAFETY: Each position has one disjoint set of top-k scratch and output entries.
        let code = unsafe {
            qwen38_extract_topk_bf16_batch(
                b.logits.as_ptr(),
                b.stripes.as_mut_ptr(),
                b.stripe_ids.as_mut_ptr(),
                b.unary.as_mut_ptr(),
                b.candidate_ids.as_mut_ptr(),
                i32::try_from(VOCAB_SIZE)?,
                i32::try_from(CANDIDATES)?,
                i32::try_from(samples)?,
                stream.raw(),
            )
        };
        check_cuda(code, "extract DFlash2 candidate logits")?;
        self.select(requests, stream)
    }

    fn select(&mut self, requests: usize, stream: &Q35Stream) -> Result<()> {
        let b = &mut self.buffers;
        self.selector.run(
            &mut self.blas,
            &b.sampled_hidden,
            &mut b.selection,
            requests * DRAFT_TOKENS,
            stream,
        )?;
        // SAFETY: The proposal IDs come from the vocabulary-sized head. The codebooks cover that vocabulary.
        let code = unsafe {
            qwen38_dflash2_select(
                b.selection.as_ptr(),
                self.predecessor.as_ptr(),
                self.successor.as_ptr(),
                b.unary.as_ptr(),
                b.candidate_ids.as_ptr(),
                b.query_ids.as_ptr(),
                b.proposals.as_mut_ptr(),
                i32::try_from(requests)?,
                stream.raw(),
            )
        };
        check_cuda(code, "select greedy DFlash2 proposals")
    }

    pub(crate) fn read_proposals(&self, target: &Qwen38Decode) -> Result<[u32; DRAFT_TOKENS]> {
        let mut output = [0; DRAFT_TOKENS];
        self.buffers
            .proposals
            .copy_to_host(&mut output, target.stream())?;
        target.stream().sync()?;
        Ok(output)
    }

    pub(crate) fn plan_tree(
        &mut self,
        positions: &Q35Buf<i32>,
        tokens: &mut Q35Buf<u32>,
        lengths: &mut Q35Buf<i32>,
        parents: &mut Q35Buf<i32>,
        lineage: &mut Q35Buf<i32>,
        stream: &Q35Stream,
    ) -> Result<()> {
        use crate::attention::TREE_NODES;

        ensure!(
            !positions.is_empty()
                && tokens.len() >= TREE_NODES
                && lengths.len() >= TREE_NODES
                && parents.len() >= TREE_NODES
                && lineage.len() >= 16 * TREE_NODES,
            "invalid DFlash2 tree buffers"
        );
        let b = &mut self.buffers;
        // SAFETY: The single draft populated the candidate scores and anchor.
        // Each output buffer covers the fixed tree and lineage.
        let code = unsafe {
            qwen38_dflash2_plan_tree(
                b.selection.as_ptr(),
                self.predecessor.as_ptr(),
                self.successor.as_ptr(),
                b.unary.as_ptr(),
                b.candidate_ids.as_ptr(),
                b.query_ids.as_ptr(),
                positions.as_ptr(),
                b.fork_edges.as_mut_ptr(),
                tokens.as_mut_ptr(),
                lengths.as_mut_ptr(),
                parents.as_mut_ptr(),
                lineage.as_mut_ptr(),
                stream.raw(),
            )
        };
        check_cuda(code, "plan the DFlash2 verification tree")
    }

    pub(crate) fn plan_forks(
        &mut self,
        positions: &Q35Buf<i32>,
        requests: usize,
        primary_rows: usize,
        output: DFlashForkOutput<'_>,
        stream: &Q35Stream,
    ) -> Result<()> {
        let b = &mut self.buffers;
        let DFlashForkOutput {
            tokens,
            lengths,
            ancestors,
        } = output;
        ensure!(
            primary_rows + 2 == QUERIES
                && requests > 0
                && requests <= b.position.len()
                && requests <= positions.len()
                && requests <= ancestors.len()
                && requests * QUERIES <= tokens.len()
                && requests * QUERIES <= lengths.len(),
            "invalid DFlash2 fork buffers"
        );
        // SAFETY: The preceding DFlash launch populated the vocabulary IDs,
        // per-position hidden states, and greedy proposals for every request.
        let code = unsafe {
            qwen38_dflash2_fork(
                b.selection.as_ptr(),
                self.predecessor.as_ptr(),
                self.successor.as_ptr(),
                b.unary.as_ptr(),
                b.candidate_ids.as_ptr(),
                b.query_ids.as_ptr(),
                b.proposals.as_ptr(),
                positions.as_ptr(),
                i32::try_from(requests)?,
                i32::try_from(primary_rows)?,
                b.fork_edges.as_mut_ptr(),
                tokens.as_mut_ptr(),
                lengths.as_mut_ptr(),
                ancestors.as_mut_ptr(),
                stream.raw(),
            )
        };
        check_cuda(code, "plan the DFlash2 verification fork")
    }

    #[cfg(test)]
    pub(crate) fn copy_suffix(
        &self,
        tokens: &mut Q35Buf<u32>,
        offset: usize,
        request: usize,
        stream: &Q35Stream,
    ) -> Result<()> {
        tokens.copy_range_from_device(
            offset,
            &self.buffers.query_ids,
            request * QUERIES,
            1,
            stream,
        )?;
        tokens.copy_range_from_device(
            offset + 1,
            &self.buffers.proposals,
            request * DRAFT_TOKENS,
            DRAFT_TOKENS,
            stream,
        )
    }
}

fn begin(buffers: &mut Buffers, target: &Qwen38Decode, rows: usize) -> Result<()> {
    target.embed_draft(&buffers.query_ids, &mut buffers.hidden, rows)?;
    buffers
        .residual
        .copy_from_device(&buffers.hidden, rows * HIDDEN_SIZE, target.stream())
}

fn require_memory(bytes: usize) -> Result<()> {
    let (available, _) =
        read_proc_meminfo_bytes().context("read GB10 unified memory from /proc/meminfo")?;
    let required = bytes
        .checked_add(RUNTIME_HEADROOM_BYTES)
        .context("DFlash2 memory budget overflow")?;
    ensure!(
        available >= u64::try_from(required)?,
        "DFlash2 needs {required} bytes including headroom"
    );
    Ok(())
}

fn validate_config(config: &Value) -> Result<()> {
    let expected = json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "attention_bias": false,
        "is_causal": false, "dtype": "bfloat16", "hidden_act": "silu", "hidden_size": HIDDEN_SIZE,
        "intermediate_size": WIDTH, "head_dim": HEAD, "num_attention_heads": QUERY_HEADS,
        "num_key_value_heads": KV_HEADS, "num_hidden_layers": LAYERS, "num_target_layers": 64,
        "max_position_embeddings": CONTEXT_LENGTH, "sliding_window": WINDOW, "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB_SIZE, "layer_types": vec!["sliding_attention"; LAYERS],
        "rope_parameters": {"rope_theta": 10_000_000, "rope_type": "default"},
        "dflash_config": {"block_size": DRAFT_TOKENS, "conv_group_size": CONV_GROUP, "conv_kernel_size": 2,
                          "mask_token_id": MASK, "selector_rank": RANK, "selector_top_k": CANDIDATES,
                          "target_layer_ids": TARGET_LAYERS},
    });
    for (field, value) in expected
        .as_object()
        .context("DFlash2 configuration contract")?
    {
        ensure!(
            config.get(field) == Some(value),
            "incompatible DFlash2 configuration field {field}"
        );
    }
    Ok(())
}

fn tensor<'a>(store: &'a SafetensorsStore, name: &str, shape: &[usize]) -> Result<&'a [u8]> {
    let meta = store
        .get_meta(name)
        .with_context(|| format!("missing DFlash2 tensor {name}"))?;
    ensure!(
        meta.dtype == DType::BF16 && meta.shape == shape,
        "invalid DFlash2 BF16 tensor {name}"
    );
    store.tensor_bytes(name)
}

fn upload(
    store: &SafetensorsStore,
    name: &str,
    shape: &[usize],
    stream: &Q35Stream,
) -> Result<Q35Buf<u16>> {
    let bytes = tensor(store, name, shape)?;
    let mut buffer = Q35Buf::alloc(bytes.len() / 2)?;
    buffer.copy_from_bytes_staged(bytes, stream)?;
    Ok(buffer)
}

fn rotary_table(stream: &Q35Stream) -> Result<Q35Buf<u16>> {
    let host: Vec<_> = (0..64_u16)
        .map(|i| 10_000_000_f32.powf(f32::from(i) / 64.0).recip())
        .collect();
    let mut frequencies = Q35Buf::alloc(host.len())?;
    frequencies.copy_from_host(&host, stream)?;
    let mut table = Q35Buf::alloc(CONTEXT_LENGTH * HEAD)?;
    // SAFETY: The table spans every full 128-dimensional rotary row and the input spans 64 frequencies.
    let code = unsafe {
        qwen38_dflash2_rope(
            frequencies.as_ptr(),
            table.as_mut_ptr(),
            i32::try_from(CONTEXT_LENGTH)?,
            stream.raw(),
        )
    };
    check_cuda(code, "build DFlash2 rotary table")?;
    stream.sync()?;
    Ok(table)
}

fn norm(
    input: &Q35Buf<u16>,
    residual: Option<&mut Q35Buf<u16>>,
    weight: &Q35Buf<u16>,
    output: &mut Q35Buf<u16>,
    rows: usize,
    stream: &Q35Stream,
) -> Result<()> {
    let residual = residual.map_or(null_mut(), Q35Buf::as_mut_ptr);
    // SAFETY: The caller uses the drafter's distinct hidden, weight and residual allocations.
    let code = unsafe {
        qwen38_dflash2_norm(
            input.as_ptr(),
            residual,
            weight.as_ptr(),
            output.as_mut_ptr(),
            i32::try_from(rows)?,
            stream.raw(),
        )
    };
    check_cuda(code, "normalize DFlash2 hidden rows")
}

#[cfg(test)]
#[path = "dflash2_test.rs"]
mod tests;
