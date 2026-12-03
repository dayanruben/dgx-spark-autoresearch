//! Exact Qwen3.5 GPT-2 byte-level BPE tokenizer, native Rust `ChatML` prompt
//! formatter, and incremental streaming output parser.
//!
//! Built directly from GGUF metadata (`tokenizer.ggml.tokens`,
//! `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`) without external
//! tokenizer files or Jinja interpreters.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::fmt::{self, Write as _};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow, bail, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::gguf::{GgufFile, GgufValue};

/// Exact Qwen3.5 pre-tokenization pattern (`LLAMA_VOCAB_PRE_TYPE_QWEN35` in
/// `llama.cpp`), with the lookahead `\s+(?!\S)|\s+` branch handled explicitly in
/// [`pretokenize_qwen35`].
const QWEN35_PRETOKENIZE_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

/// System reasoning instruction injected for [`ReasoningEffort::XHigh`].
const REASONING_INSTRUCTION_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

/// System reasoning instruction injected for [`ReasoningEffort::Low`].
const REASONING_INSTRUCTION_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

/// Tool-calling reminder block from the GGUF `tokenizer.chat_template`.
const TOOL_CALL_REMINDER: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Token classification from `tokenizer.ggml.token_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[repr(i32)]
pub enum TokenType {
    /// Normal BPE vocabulary token (`1`).
    Normal = 1,
    /// Unknown token (`2`).
    Unknown = 2,
    /// Control / special protocol token (`3`, e.g. `<|im_start|>`).
    Control = 3,
    /// User-defined special token (`4`, e.g. `<think>`, `<tool_call>`).
    UserDefined = 4,
    /// Unused / padding slot (`5`, e.g. `[PAD248077]`).
    Unused = 5,
    /// Raw byte fallback token (`6`).
    Byte = 6,
}

impl TokenType {
    const fn from_i32(raw: i32) -> Self {
        match raw {
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal,
        }
    }
}

/// Controls how special/control tokens are matched during [`Qwen35Tokenizer::encode_with_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpecialTokenMode {
    /// Match all control, user-defined, and unknown tokens before BPE (matches
    /// `llama_tokenize(..., parse_special=true)`).
    Parse,
    /// Match only user-defined tokens (`<think>`, `<tool_call>`, etc.) while
    /// treating control tokens like `<|im_start|>` as literal text (matches
    /// `llama_tokenize(..., parse_special=false)`).
    Literal,
    /// Disable special-token partitioning and run pure byte-level BPE.
    None,
}

/// Controls whether control/unused tokens are included when decoding token IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeMode {
    /// Omit `Control` and `Unused` tokens while keeping `Normal` and
    /// `UserDefined` tokens (`<think>`, `<tool_call>`, etc.).
    SkipSpecial,
    /// Render all tokens verbatim, including control tokens like `<|im_start|>`.
    KeepSpecial,
}

/// Special token entry sorted by descending byte length for greedy matching.
#[derive(Debug, Clone)]
struct SpecialToken {
    text: String,
    id: u32,
    token_type: TokenType,
}

/// Precomputed GPT-2 byte-level Unicode bijection tables.
struct ByteCodec {
    byte_to_char: [char; 256],
    char_to_byte: [Option<u8>; 324],
}

fn byte_codec() -> &'static ByteCodec {
    static CODEC: OnceLock<ByteCodec> = OnceLock::new();
    CODEC.get_or_init(|| {
        let mut byte_to_char = ['\0'; 256];
        let mut char_to_byte = [None; 324];
        let mut next_cp: u32 = 256;

        for b in 0_u16..=255 {
            let byte = u8::try_from(b).expect("0..=255 fits in u8");
            let is_direct = (33..=126).contains(&byte)
                || (161..=172).contains(&byte)
                || (174..=255).contains(&byte);
            let cp = if is_direct {
                u32::from(byte)
            } else {
                let assigned = next_cp;
                next_cp += 1;
                assigned
            };
            let ch = char::from_u32(cp).expect("GPT-2 byte table codepoints are valid scalars");
            byte_to_char[usize::from(byte)] = ch;
            let idx = usize::try_from(cp).expect("cp < 324 fits usize");
            char_to_byte[idx] = Some(byte);
        }

        ByteCodec {
            byte_to_char,
            char_to_byte,
        }
    })
}

fn pretokenize_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(QWEN35_PRETOKENIZE_PATTERN)
            .expect("Qwen3.5 pre-tokenization regex is statically valid")
    })
}

/// Splits a text segment using the exact `LLAMA_VOCAB_PRE_TYPE_QWEN35`
/// pre-tokenization rules (including the `\s+(?!\S)` lookahead rule).
pub fn pretokenize_qwen35(text: &str) -> Vec<&str> {
    let re = pretokenize_regex();
    let mut pieces = Vec::new();
    let mut pos = 0;

    while pos < text.len() {
        let Some(m) = re.find_at(text, pos) else {
            // Every Unicode scalar matches at least one alternation branch,
            // so reaching here only happens if pos somehow passed text.len().
            break;
        };
        if m.start() > pos {
            pieces.push(&text[pos..m.start()]);
        }
        let mut end = m.end();
        let slice = &text[m.start()..end];

        // Branches 1..=5 never produce pure non-newline whitespace:
        // - Branch 1 starts with '\''
        // - Branch 2 ends with [\p{L}\p{M}]+
        // - Branch 3 is \p{N}
        // - Branch 4 contains [^\s\p{L}\p{M}\p{N}]+
        // - Branch 5 ends with [\r\n]+
        // Thus any pure whitespace match not ending in \r/\n came from \s+,
        // where the original regex is `\s+(?!\S)|\s+`: if followed by \S and
        // longer than 1 char, leave the final whitespace char for the next token.
        let is_plain_ws_run = !slice.ends_with('\n')
            && !slice.ends_with('\r')
            && slice.chars().all(char::is_whitespace);
        if is_plain_ws_run && end < text.len() {
            let mut chars = slice.chars();
            if let Some(last) = chars.next_back()
                && chars.next().is_some()
            {
                end -= last.len_utf8();
            }
        }

        pieces.push(&text[m.start()..end]);
        pos = end;
    }

    pieces
}

/// Internal metadata bundle passed into [`Qwen35Tokenizer::from_parts`].
struct TokenizerMeta {
    bos_token_id: u32,
    eos_token_id: u32,
    pad_token_id: u32,
    add_bos_token: bool,
    chat_template: Option<String>,
    hf_encoder: Option<Box<tokenizers::Tokenizer>>,
}

/// Qwen text tokenization and streaming byte decoding from the checkpoint vocabulary.
pub struct Qwen35Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<TokenType>,
    token_to_id: HashMap<String, u32>,
    /// Maps `(left_token_id, right_token_id)` -> `(merge_rank, merged_token_id)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Single-byte token IDs indexed by raw byte value (`0..=255`).
    byte_token_ids: [u32; 256],
    /// Control / user-defined / unknown tokens sorted by descending length.
    special_tokens: Vec<SpecialToken>,
    bos_token_id: u32,
    eos_token_id: u32,
    pad_token_id: u32,
    add_bos_token: bool,
    chat_template: Option<String>,
    hf_encoder: Option<Box<tokenizers::Tokenizer>>,
}

impl fmt::Debug for Qwen35Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen35Tokenizer")
            .field("vocab_size", &self.tokens.len())
            .field("merge_count", &self.merges.len())
            .field("special_token_count", &self.special_tokens.len())
            .field("bos_token_id", &self.bos_token_id)
            .field("eos_token_id", &self.eos_token_id)
            .field("add_bos_token", &self.add_bos_token)
            .finish_non_exhaustive()
    }
}

impl Qwen35Tokenizer {
    /// Builds a [`Qwen35Tokenizer`] directly from a memory-mapped [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns an error if the GGUF file is missing `tokenizer.ggml.tokens`,
    /// `tokenizer.ggml.merges`, or any required byte token, or if the tokenizer
    /// model is not `"gpt2"`.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model = gguf
            .get_kv("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .context("missing tokenizer.ggml.model")?;
        ensure!(
            model == "gpt2",
            "expected tokenizer.ggml.model == \"gpt2\", got \"{model}\""
        );

        let tokens = gguf
            .get_kv("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_array)
            .context("missing tokenizer.ggml.tokens")?
            .to_vec();
        let merges_raw = gguf
            .get_kv("tokenizer.ggml.merges")
            .and_then(GgufValue::as_str_array)
            .context("missing tokenizer.ggml.merges")?;
        let raw_types = gguf
            .get_kv("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_i32_array);

        let bos_token_id = gguf
            .get_kv("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u32)
            .context("missing tokenizer.ggml.bos_token_id")?;
        let eos_token_id = gguf
            .get_kv("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u32)
            .context("missing tokenizer.ggml.eos_token_id")?;
        let pad_token_id = gguf
            .get_kv("tokenizer.ggml.padding_token_id")
            .and_then(GgufValue::as_u32)
            .unwrap_or(bos_token_id);
        let add_bos_token = gguf
            .get_kv("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let chat_template = gguf
            .get_kv("tokenizer.chat_template")
            .and_then(GgufValue::as_str)
            .map(ToOwned::to_owned);

        let meta = TokenizerMeta {
            bos_token_id,
            eos_token_id,
            pad_token_id,
            add_bos_token,
            chat_template,
            hf_encoder: None,
        };
        Self::from_parts(tokens, merges_raw, raw_types, meta)
    }

    pub(crate) fn from_hf_checkpoint(directory: &Path) -> Result<Self> {
        use ds_config::qwen35::{BOS_TOKEN_ID, EOS_TOKEN_ID, NUM_MERGES, PAD_TOKEN_ID, VOCAB_SIZE};

        #[derive(Deserialize)]
        struct Model {
            merges: Vec<String>,
        }
        #[derive(Deserialize)]
        struct Metadata {
            model: Model,
        }

        let path = directory.join("tokenizer.json");
        let hf = tokenizers::Tokenizer::from_file(&path)
            .map_err(|err| anyhow!("load {}: {err}", path.display()))?;
        let Metadata { model } = serde_json::from_reader(std::fs::File::open(&path)?)
            .context("read NVIDIA Qwen BPE merge metadata")?;
        ensure!(
            model.merges.len() == NUM_MERGES
                && hf.token_to_id("<|endoftext|>") == Some(BOS_TOKEN_ID)
                && hf.token_to_id("<|im_end|>") == Some(EOS_TOKEN_ID),
            "NVIDIA Qwen tokenizer is incompatible with the checkpoint"
        );
        let mut tokens = vec![String::new(); VOCAB_SIZE];
        // Any model output rows past the tokenizer vocabulary are unused.
        let mut types = vec![5; VOCAB_SIZE];
        for (token, id) in hf.get_vocab(false) {
            let index = usize::try_from(id)?;
            ensure!(index < VOCAB_SIZE, "invalid NVIDIA Qwen vocabulary ID {id}");
            tokens[index] = token;
            types[index] = 1;
        }
        for (id, token) in hf.get_added_tokens_decoder() {
            let index = usize::try_from(id)?;
            ensure!(index < VOCAB_SIZE, "invalid NVIDIA Qwen added token ID {id}");
            tokens[index] = token.content;
            types[index] = if token.special { 3 } else { 4 };
        }

        let meta = TokenizerMeta {
            bos_token_id: BOS_TOKEN_ID,
            eos_token_id: EOS_TOKEN_ID,
            pad_token_id: PAD_TOKEN_ID,
            add_bos_token: false,
            chat_template: Some(std::fs::read_to_string(directory.join("chat_template.jinja"))?),
            hf_encoder: Some(Box::new(hf)),
        };
        Self::from_parts(tokens, &model.merges, Some(&types), meta)
    }

    fn from_parts(
        tokens: Vec<String>,
        merges_raw: &[String],
        raw_types: Option<&[i32]>,
        meta: TokenizerMeta,
    ) -> Result<Self> {
        let vocab_size = tokens.len();
        ensure!(vocab_size > 0, "tokenizer vocabulary is empty");

        let token_types: Vec<TokenType> = match raw_types {
            Some(types) => {
                ensure!(
                    types.len() == vocab_size,
                    "tokenizer.ggml.token_type length {} != vocab size {vocab_size}",
                    types.len()
                );
                types.iter().map(|&t| TokenType::from_i32(t)).collect()
            }
            None => vec![TokenType::Normal; vocab_size],
        };

        let mut token_to_id = HashMap::with_capacity(vocab_size);
        let mut special_tokens = Vec::new();
        for (idx, text) in tokens.iter().enumerate() {
            let id = u32::try_from(idx).context("vocab size overflows u32")?;
            token_to_id.entry(text.clone()).or_insert(id);
            let ty = token_types[idx];
            if matches!(
                ty,
                TokenType::Control | TokenType::UserDefined | TokenType::Unknown
            ) && !text.is_empty()
            {
                special_tokens.push(SpecialToken {
                    text: text.clone(),
                    id,
                    token_type: ty,
                });
            }
        }

        // Longest special token first (matches llama.cpp cache_special_tokens).
        special_tokens.sort_by(|a, b| {
            b.text
                .len()
                .cmp(&a.text.len())
                .then_with(|| a.id.cmp(&b.id))
        });

        // Resolve all 256 GPT-2 byte-level base tokens.
        let codec = byte_codec();
        let mut byte_token_ids = [0_u32; 256];
        let mut char_buf = [0_u8; 4];
        for b in 0_usize..256 {
            let ch = codec.byte_to_char[b];
            let key = ch.encode_utf8(&mut char_buf);
            let Some(&id) = token_to_id.get(key) else {
                bail!("missing GPT-2 byte token for byte 0x{b:02x} (char '{key}')");
            };
            byte_token_ids[b] = id;
        }

        // Pre-resolve every BPE merge into `(left_id, right_id) -> (rank, merged_id)`
        // so runtime BPE merges perform zero heap string allocations.
        let mut merges = HashMap::with_capacity(merges_raw.len());
        let mut merged_buf = String::with_capacity(64);
        for (rank_idx, entry) in merges_raw.iter().enumerate() {
            let Some((left, right)) = entry.split_once(' ') else {
                continue;
            };
            let (Some(&left_id), Some(&right_id)) =
                (token_to_id.get(left), token_to_id.get(right))
            else {
                continue;
            };
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            let Some(&merged_id) = token_to_id.get(merged_buf.as_str()) else {
                continue;
            };
            let rank = u32::try_from(rank_idx).context("BPE merge count overflows u32")?;
            merges.entry((left_id, right_id)).or_insert((rank, merged_id));
        }

        Ok(Self {
            tokens,
            token_types,
            token_to_id,
            merges,
            byte_token_ids,
            special_tokens,
            bos_token_id: meta.bos_token_id,
            eos_token_id: meta.eos_token_id,
            pad_token_id: meta.pad_token_id,
            add_bos_token: meta.add_bos_token,
            chat_template: meta.chat_template,
            hf_encoder: meta.hf_encoder,
        })
    }

    /// Returns the total vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Returns the BOS token ID (`tokenizer.ggml.bos_token_id`).
    pub const fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    /// Returns the EOS token ID (`tokenizer.ggml.eos_token_id`).
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Returns the PAD token ID (`tokenizer.ggml.padding_token_id`).
    pub const fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Returns whether the model requests automatic BOS prepending.
    pub const fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    /// Returns the raw GGUF `tokenizer.chat_template`, if present.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// Looks up a token ID by exact vocabulary string (including special tokens
    /// such as `"<|im_start|>"` or `"<think>"`).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Returns the raw vocabulary string for `token_id`, if in range.
    pub fn token_str(&self, token_id: u32) -> Option<&str> {
        let idx = usize::try_from(token_id).ok()?;
        self.tokens.get(idx).map(String::as_str)
    }

    /// Returns the [`TokenType`] for `token_id`, if in range.
    pub fn token_type(&self, token_id: u32) -> Option<TokenType> {
        let idx = usize::try_from(token_id).ok()?;
        self.token_types.get(idx).copied()
    }

    /// Returns `true` if `token_id` is an end-of-generation stop token
    /// (`<|im_end|>` or `<|endoftext|>`).
    pub fn is_eog(&self, token_id: u32) -> bool {
        token_id == self.eos_token_id || token_id == self.bos_token_id
    }

    /// Encodes `text` into token IDs, matching all special and control tokens
    /// (`SpecialTokenMode::Parse`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_mode(text, SpecialTokenMode::Parse)
    }

    /// Encodes `text` into token IDs under the requested [`SpecialTokenMode`].
    pub fn encode_with_mode(&self, text: &str, mode: SpecialTokenMode) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos_token {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            return out;
        }

        let fragments = self.partition_special_tokens(text, mode);
        for frag in fragments {
            match frag {
                TextFragment::Special(id) => out.push(id),
                TextFragment::Raw(slice) => {
                    for piece in pretokenize_qwen35(slice) {
                        self.bpe_encode_piece(piece.as_bytes(), &mut out);
                    }
                }
            }
        }
        out
    }

    /// Decodes a sequence of token IDs into a UTF-8 string, omitting control
    /// and unused tokens (`DecodeMode::SkipSpecial`).
    pub fn decode(&self, tokens: &[u32]) -> String {
        self.decode_with_mode(tokens, DecodeMode::SkipSpecial)
    }

    /// Decodes a sequence of token IDs into a UTF-8 string under `mode`.
    pub fn decode_with_mode(&self, tokens: &[u32], mode: DecodeMode) -> String {
        let mut raw_bytes = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            self.append_token_bytes(id, mode, &mut raw_bytes);
        }
        match String::from_utf8(raw_bytes) {
            Ok(s) => s,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        }
    }

    /// Appends the decoded raw bytes of a single token ID to `dst`.
    pub fn append_token_bytes(&self, token_id: u32, mode: DecodeMode, dst: &mut Vec<u8>) {
        let Ok(idx) = usize::try_from(token_id) else {
            return;
        };
        let (Some(text), Some(&ty)) = (self.tokens.get(idx), self.token_types.get(idx)) else {
            return;
        };
        match ty {
            TokenType::Control | TokenType::Unused | TokenType::Unknown => {
                if mode == DecodeMode::KeepSpecial {
                    dst.extend_from_slice(text.as_bytes());
                }
            }
            TokenType::UserDefined => {
                dst.extend_from_slice(text.as_bytes());
            }
            TokenType::Normal | TokenType::Byte => {
                let codec = byte_codec();
                for ch in text.chars() {
                    let cp = usize::try_from(u32::from(ch)).unwrap_or(usize::MAX);
                    if let Some(Some(byte)) = codec.char_to_byte.get(cp) {
                        dst.push(*byte);
                    } else {
                        let mut buf = [0_u8; 4];
                        dst.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
    }

    /// Creates a streaming UTF-8 token decoder bound to this tokenizer.
    pub const fn stream_decoder(&self, mode: DecodeMode) -> TokenStreamDecoder<'_> {
        TokenStreamDecoder {
            tokenizer: self,
            mode,
            pending_bytes: Vec::new(),
        }
    }

    /// Formats a Qwen3.5 `ChatML` prompt matching the GGUF `tokenizer.chat_template`
    /// and encodes it into token IDs.
    ///
    /// # Errors
    ///
    /// Returns an error if `messages` violates Qwen3.5 `ChatML` template rules
    /// (empty messages, non-leading system message, or missing user query).
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        options: ChatFormatOptions,
    ) -> Result<Vec<u32>> {
        if let Some(encoder) = &self.hf_encoder {
            let prompt = render_chat_prompt(messages, tools, options, spaced_json)?;
            return encoder
                .encode(prompt, false)
                .map(|encoded| encoded.get_ids().to_vec())
                .map_err(|err| anyhow!("encode NVIDIA Qwen prompt: {err}"));
        }
        let prompt = format_chat_prompt(messages, tools, options)?;
        Ok(self.encode_with_mode(&prompt, SpecialTokenMode::Parse))
    }

    /// Splits `text` into alternating raw text slices and matched special token
    /// IDs, mirroring `llama.cpp`'s `tokenizer_st_partition`.
    fn partition_special_tokens<'a>(
        &self,
        text: &'a str,
        mode: SpecialTokenMode,
    ) -> Vec<TextFragment<'a>> {
        if mode == SpecialTokenMode::None || self.special_tokens.is_empty() {
            return vec![TextFragment::Raw(text)];
        }

        let mut fragments = vec![TextFragment::Raw(text)];
        let mut next_fragments = Vec::new();

        for sp in &self.special_tokens {
            if mode == SpecialTokenMode::Literal
                && matches!(sp.token_type, TokenType::Control | TokenType::Unknown)
            {
                continue;
            }
            let needle = sp.text.as_str();
            let mut matched_any = false;
            for frag in &fragments {
                if let TextFragment::Raw(s) = frag
                    && s.contains(needle)
                {
                    matched_any = true;
                    break;
                }
            }
            if !matched_any {
                continue;
            }

            next_fragments.clear();
            for frag in fragments.drain(..) {
                match frag {
                    TextFragment::Special(id) => next_fragments.push(TextFragment::Special(id)),
                    TextFragment::Raw(mut rest) => {
                        while let Some(pos) = rest.find(needle) {
                            if pos > 0 {
                                next_fragments.push(TextFragment::Raw(&rest[..pos]));
                            }
                            next_fragments.push(TextFragment::Special(sp.id));
                            rest = &rest[pos + needle.len()..];
                        }
                        if !rest.is_empty() {
                            next_fragments.push(TextFragment::Raw(rest));
                        }
                    }
                }
            }
            std::mem::swap(&mut fragments, &mut next_fragments);
        }

        fragments
    }

    /// Runs priority-queue GPT-2 byte-level BPE over a single pre-tokenized
    /// UTF-8 slice using pre-resolved `(u32, u32) -> (rank, merged_id)` merges.
    fn bpe_encode_piece(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == 1 {
            out.push(self.byte_token_ids[usize::from(bytes[0])]);
            return;
        }

        let n = bytes.len();
        let mut symbols: Vec<BpeSymbol> = Vec::with_capacity(n);
        for (i, &b) in bytes.iter().enumerate() {
            symbols.push(BpeSymbol {
                token_id: self.byte_token_ids[usize::from(b)],
                prev: if i == 0 { usize::MAX } else { i - 1 },
                next: if i + 1 == n { usize::MAX } else { i + 1 },
                alive: true,
            });
        }

        let mut heap: BinaryHeap<BpeCandidate> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some(&(rank, merged_id)) =
                self.merges.get(&(symbols[i].token_id, symbols[i + 1].token_id))
            {
                heap.push(BpeCandidate {
                    rank,
                    left: i,
                    right: i + 1,
                    left_id: symbols[i].token_id,
                    right_id: symbols[i + 1].token_id,
                    merged_id,
                });
            }
        }

        while let Some(cand) = heap.pop() {
            let left_sym = symbols[cand.left];
            let right_sym = symbols[cand.right];
            if !left_sym.alive
                || !right_sym.alive
                || left_sym.next != cand.right
                || left_sym.token_id != cand.left_id
                || right_sym.token_id != cand.right_id
            {
                continue;
            }

            symbols[cand.left].token_id = cand.merged_id;
            symbols[cand.left].next = right_sym.next;
            symbols[cand.right].alive = false;
            if right_sym.next != usize::MAX {
                symbols[right_sym.next].prev = cand.left;
            }

            let prev_idx = symbols[cand.left].prev;
            if prev_idx != usize::MAX {
                let prev_id = symbols[prev_idx].token_id;
                if let Some(&(rank, merged_id)) = self.merges.get(&(prev_id, cand.merged_id)) {
                    heap.push(BpeCandidate {
                        rank,
                        left: prev_idx,
                        right: cand.left,
                        left_id: prev_id,
                        right_id: cand.merged_id,
                        merged_id,
                    });
                }
            }

            let next_idx = symbols[cand.left].next;
            if next_idx != usize::MAX {
                let next_id = symbols[next_idx].token_id;
                if let Some(&(rank, merged_id)) = self.merges.get(&(cand.merged_id, next_id)) {
                    heap.push(BpeCandidate {
                        rank,
                        left: cand.left,
                        right: next_idx,
                        left_id: cand.merged_id,
                        right_id: next_id,
                        merged_id,
                    });
                }
            }
        }

        let mut idx = 0;
        while idx != usize::MAX {
            if symbols[idx].alive {
                out.push(symbols[idx].token_id);
            }
            idx = symbols[idx].next;
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the retained Spark checkpoint and QWEN38_CHAT_TOKEN_REFERENCE"]
fn nvidia_qwen_chat_tokens_match_transformers() -> Result<()> {
    #[derive(Deserialize)]
    struct Trace {
        name: String,
        messages: Vec<ChatMessage>,
        tools: Vec<serde_json::Value>,
        thinking: bool,
        effort: String,
        preserve: bool,
        ids: Vec<u32>,
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tokenizer = Qwen35Tokenizer::from_hf_checkpoint(&root.join("models/qwen38-nvfp4"))?;
    let fixture = std::env::var_os("QWEN38_CHAT_TOKEN_REFERENCE").context(
        "set the fixture generated by scripts/capture_qwen38_chat_tokens.py",
    )?;
    let scenarios: Vec<Trace> = serde_json::from_reader(std::fs::File::open(fixture)?)?;
    ensure!(!scenarios.is_empty(), "empty reference tokenizer fixture");
    for trace in scenarios {
        let actual = tokenizer.encode_chat(&trace.messages, &trace.tools, ChatFormatOptions {
            thinking: if trace.thinking { ThinkingMode::Enabled } else { ThinkingMode::Disabled },
            reasoning_effort: match trace.effort.as_str() {
                "low" => ReasoningEffort::Low,
                "medium" => ReasoningEffort::Medium,
                _ => ReasoningEffort::XHigh,
            },
            generation_prompt: GenerationPrompt::Include,
            thinking_history: if trace.preserve { ThinkingHistory::Preserve } else { ThinkingHistory::StripPriorTurns },
        })?;
        let shared = actual.iter().zip(&trace.ids).take_while(|(left, right)| left == right).count();
        ensure!(shared == actual.len() && shared == trace.ids.len(),
            "{} token IDs diverge at index {shared}: actual {:?}, expected {:?}, lengths {}/{}",
            trace.name, actual.get(shared), trace.ids.get(shared), actual.len(), trace.ids.len());
    }
    Ok(())
}

enum TextFragment<'a> {
    Raw(&'a str),
    Special(u32),
}

#[derive(Clone, Copy)]
struct BpeSymbol {
    token_id: u32,
    prev: usize,
    next: usize,
    alive: bool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct BpeCandidate {
    rank: u32,
    left: usize,
    right: usize,
    left_id: u32,
    right_id: u32,
    merged_id: u32,
}

impl Ord for BpeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order: lowest merge rank first, then leftmost position.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for BpeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Incremental UTF-8 decoder for streaming BPE tokens that may split multi-byte
/// UTF-8 characters across consecutive token IDs.
#[derive(Debug)]
pub struct TokenStreamDecoder<'a> {
    tokenizer: &'a Qwen35Tokenizer,
    mode: DecodeMode,
    pending_bytes: Vec<u8>,
}

impl TokenStreamDecoder<'_> {
    /// Feeds one generated token ID and returns any newly completed valid UTF-8
    /// text. Incomplete trailing UTF-8 byte sequences are buffered until the
    /// next token completes them.
    pub fn push_token(&mut self, token_id: u32) -> String {
        self.tokenizer
            .append_token_bytes(token_id, self.mode, &mut self.pending_bytes);
        self.drain_valid_utf8()
    }

    /// Flushes any trailing buffered bytes (replacing incomplete UTF-8 sequences
    /// with `U+FFFD`) at end of stream.
    pub fn finish(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        flushed
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending_bytes[..valid_up_to])
                            .expect("prefix up to valid_up_to is guaranteed valid UTF-8");
                        out.push_str(valid);
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    if let Some(error_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending_bytes.drain(..error_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at tail: keep buffered.
                        break;
                    }
                }
            }
        }
        out
    }
}

// ============================================================================
// Native Rust ChatML Prompt Formatter (matches GGUF tokenizer.chat_template)
// ============================================================================

/// Role of a message in a Qwen3.5 `ChatML` conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ChatRole {
    /// Leading system instructions.
    System,
    /// User message.
    User,
    /// Assistant message (may include reasoning and tool calls).
    Assistant,
    /// Tool execution output (grouped into `<|im_start|>user\n<tool_response>...`).
    Tool,
}

/// A function/tool call emitted by or supplied in an assistant turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Function name (`<function=name>`).
    pub name: String,
    /// Named arguments (`<parameter=key>\nvalue\n</parameter>`).
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

/// A single turn in a `ChatML` conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Speaker role.
    pub role: ChatRole,
    /// Primary text content.
    pub content: String,
    /// Optional assistant `<think>...</think>` reasoning content.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Optional assistant tool calls.
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
}

impl ChatMessage {
    /// Creates a `system` message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }
    }

    /// Creates a `user` message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }
    }

    /// Creates an `assistant` message with optional reasoning and tool calls.
    pub fn assistant(
        content: impl Into<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            reasoning_content,
            tool_calls,
        }
    }

    /// Creates a `tool` response message.
    pub fn tool(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }
    }
}

/// Whether thinking (`<think>`) is enabled for generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ThinkingMode {
    /// Enable thinking: emits `<|im_start|>assistant\n<think>\n` generation
    /// prompt and optional reasoning effort instruction.
    #[default]
    Enabled,
    /// Disable thinking: emits `<|im_start|>assistant\n<think>\n\n</think>\n\n`
    /// and suppresses reasoning effort instructions.
    Disabled,
}

/// Reasoning effort level matching the Qwen3.5 GGUF `tokenizer.chat_template`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ReasoningEffort {
    /// Default in the Qwen3.5 template (`"xhigh"`): injects thorough reasoning
    /// instructions into the system prompt.
    #[default]
    XHigh,
    /// `"medium"`: thinking enabled without extra system reasoning text.
    Medium,
    /// `"low"`: injects concise reasoning instructions into the system prompt.
    Low,
}

/// Whether to append the assistant generation prompt prefix at the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum GenerationPrompt {
    /// Append `<|im_start|>assistant\n...` at the end of the formatted prompt.
    #[default]
    Include,
    /// Omit the trailing assistant generation prefix.
    Omit,
}

/// Controls whether historical assistant turns before the final user query
/// retain `<think>...</think>` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ThinkingHistory {
    /// Keep `<think>...</think>` blocks on all assistant turns (default in GGUF template).
    #[default]
    Preserve,
    /// Keep `<think>...</think>` only on assistant turns after the last user query.
    StripPriorTurns,
}

/// Formatting options for [`format_chat_prompt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChatFormatOptions {
    /// Thinking mode (`Enabled` by default).
    pub thinking: ThinkingMode,
    /// Reasoning effort level (`XHigh` by default, matching the GGUF template).
    pub reasoning_effort: ReasoningEffort,
    /// Whether to append the assistant generation prompt (`Include` by default).
    pub generation_prompt: GenerationPrompt,
    /// Whether to preserve historical thinking blocks (`Preserve` by default).
    pub thinking_history: ThinkingHistory,
}

/// Formats a conversation into the exact Qwen3.5 `ChatML` string specified by the
/// checkpoint's GGUF `tokenizer.chat_template`.
///
/// # Errors
///
/// Returns an error if `messages` is empty, contains a `system` message after
/// index 0, has no non-tool-response `user` query, or fails JSON serialization.
pub fn format_chat_prompt(
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    options: ChatFormatOptions,
) -> Result<String> {
    render_chat_prompt(messages, tools, options, serde_json::to_string)
}

type JsonSerializer = fn(&serde_json::Value) -> serde_json::Result<String>;

fn render_chat_prompt(
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    options: ChatFormatOptions,
    serialize: JsonSerializer,
) -> Result<String> {
    ensure!(!messages.is_empty(), "No messages provided.");

    let reasoning_instructions = match options.thinking {
        ThinkingMode::Disabled => "",
        ThinkingMode::Enabled => match options.reasoning_effort {
            ReasoningEffort::XHigh => REASONING_INSTRUCTION_XHIGH,
            ReasoningEffort::Medium => "",
            ReasoningEffort::Low => REASONING_INSTRUCTION_LOW,
        },
    };

    let last_query_index = find_last_user_query_index(messages)?;
    let mut out = String::with_capacity(512);
    write_chat_system_header(&mut out, &messages[0], tools, reasoning_instructions, serialize)?;

    for (idx, msg) in messages.iter().enumerate() {
        let content = msg.content.trim();
        match msg.role {
            ChatRole::System => {
                ensure!(idx == 0, "System message must be at the beginning.");
            }
            ChatRole::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            ChatRole::Assistant => {
                let history_mode = if options.thinking_history == ThinkingHistory::Preserve
                    || idx > last_query_index
                {
                    ThinkingMode::Enabled
                } else {
                    ThinkingMode::Disabled
                };
                write_assistant_message(&mut out, msg, content, history_mode, serialize)?;
            }
            ChatRole::Tool => {
                let prev_is_tool = idx > 0 && messages[idx - 1].role == ChatRole::Tool;
                if !prev_is_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                let next_is_tool =
                    idx + 1 < messages.len() && messages[idx + 1].role == ChatRole::Tool;
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
        }
    }

    if options.generation_prompt == GenerationPrompt::Include {
        out.push_str("<|im_start|>assistant\n");
        match options.thinking {
            ThinkingMode::Disabled => out.push_str("<think>\n\n</think>\n\n"),
            ThinkingMode::Enabled => out.push_str("<think>\n"),
        }
    }

    Ok(out)
}

fn find_last_user_query_index(messages: &[ChatMessage]) -> Result<usize> {
    for (idx, msg) in messages.iter().enumerate().rev() {
        if msg.role == ChatRole::User {
            let trimmed = msg.content.trim();
            if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")) {
                return Ok(idx);
            }
        }
    }
    bail!("No user query found in messages.")
}

fn write_chat_system_header(
    out: &mut String,
    first: &ChatMessage,
    tools: &[serde_json::Value],
    reasoning_instructions: &str,
    serialize: JsonSerializer,
) -> Result<()> {
    if !tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tools {
            out.push('\n');
            let serialized =
                serialize(tool).context("failed to serialize tool definition")?;
            out.push_str(&serialized);
        }
        out.push_str("\n</tools>");
        out.push_str(TOOL_CALL_REMINDER);
        if first.role == ChatRole::System {
            let sys = first.content.trim();
            if !sys.is_empty() {
                out.push_str("\n\n");
                out.push_str(sys);
            }
        }
        out.push_str("<|im_end|>\n");
    } else if first.role == ChatRole::System {
        let sys = first.content.trim();
        if !sys.is_empty() {
            out.push_str("<|im_start|>system\n");
            if !reasoning_instructions.is_empty() {
                out.push_str(reasoning_instructions);
                out.push_str("\n\n");
            }
            out.push_str(sys);
            out.push_str("<|im_end|>\n");
        } else if !reasoning_instructions.is_empty() {
            out.push_str("<|im_start|>system\n");
            out.push_str(reasoning_instructions);
            out.push_str("<|im_end|>\n");
        }
    } else if !reasoning_instructions.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(reasoning_instructions);
        out.push_str("<|im_end|>\n");
    }
    Ok(())
}

fn write_assistant_message(
    out: &mut String,
    msg: &ChatMessage,
    content: &str,
    thinking_mode: ThinkingMode,
    serialize: JsonSerializer,
) -> Result<()> {
    if thinking_mode == ThinkingMode::Enabled {
        let reasoning = msg.reasoning_content.as_deref().unwrap_or("").trim();
        out.push_str("<|im_start|>assistant\n<think>\n");
        out.push_str(reasoning);
        out.push_str("\n</think>\n\n");
        out.push_str(content);
    } else {
        out.push_str("<|im_start|>assistant\n");
        out.push_str(content);
    }

    for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
        if tc_idx == 0 {
            if !content.is_empty() {
                out.push_str("\n\n");
            }
        } else {
            out.push('\n');
        }
        let _ = writeln!(out, "<tool_call>\n<function={}>", tc.name);
        for (arg_name, arg_val) in &tc.arguments {
            let _ = writeln!(out, "<parameter={arg_name}>");
            match arg_val {
                serde_json::Value::String(s) => out.push_str(s),
                other => {
                    let json = serialize(other)
                        .context("failed to serialize tool argument")?;
                    out.push_str(&json);
                }
            }
            out.push_str("\n</parameter>\n");
        }
        out.push_str("</function>\n</tool_call>");
    }
    out.push_str("<|im_end|>\n");
    Ok(())
}

// Transformers supplies Jinja with json.dumps defaults and keeps Unicode text.
fn spaced_json(value: &serde_json::Value) -> serde_json::Result<String> {
    fn write_value(out: &mut String, value: &serde_json::Value) -> serde_json::Result<()> {
        match value {
            serde_json::Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index != 0 {
                        out.push_str(", ");
                    }
                    write_value(out, item)?;
                }
                out.push(']');
            }
            serde_json::Value::Object(fields) => {
                out.push('{');
                for (index, (name, item)) in fields.iter().enumerate() {
                    if index != 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(name)?);
                    out.push_str(": ");
                    write_value(out, item)?;
                }
                out.push('}');
            }
            _ => out.push_str(&serde_json::to_string(value)?),
        }
        Ok(())
    }

    let mut out = String::new();
    write_value(&mut out, value)?;
    Ok(out)
}

// ============================================================================
// Incremental Streaming Output Parser (reasoning_content / content / tool_calls)
// ============================================================================

/// A parsed tool call extracted from `<tool_call>...</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    /// Function name extracted from `<function=NAME>` (or JSON `"name"`).
    pub name: String,
    /// Parsed arguments (valid JSON literals decoded; plain strings kept as JSON strings).
    pub arguments: serde_json::Map<String, serde_json::Value>,
    /// Raw string values for each `<parameter=KEY>` before JSON coercion.
    pub raw_arguments: BTreeMap<String, String>,
}

/// One incremental event emitted by [`StreamOutputParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamEvent {
    /// Incremental delta belonging to `<think>...</think>` reasoning.
    ReasoningDelta(String),
    /// Incremental delta belonging to user-visible assistant `content`.
    ContentDelta(String),
    /// A complete parsed `<tool_call>...</tool_call>` block.
    ToolCall(ParsedToolCall),
}

/// Aggregated result returned by [`parse_assistant_output`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParsedAssistantOutput {
    /// Concatenated reasoning text inside `<think>...</think>`.
    pub reasoning_content: String,
    /// User-visible assistant response text outside `<think>` and `<tool_call>`.
    pub content: String,
    /// All parsed tool calls in emission order.
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Thinking,
    PostThinkWhitespace,
    Content,
    InToolCall,
    Finished,
}

/// Incremental streaming parser that separates Qwen3.5 assistant output into
/// `reasoning_content`, `content`, and structured `tool_calls` across arbitrary
/// chunk boundaries.
#[derive(Debug, Clone)]
pub struct StreamOutputParser {
    state: ParserState,
    buf: String,
}

impl StreamOutputParser {
    /// Creates a parser starting inside `<think>` (use when the generation
    /// prompt ended with `<|im_start|>assistant\n<think>\n`).
    pub const fn new_in_thinking() -> Self {
        Self {
            state: ParserState::Thinking,
            buf: String::new(),
        }
    }

    /// Creates a parser starting in normal content mode (use when thinking is
    /// disabled or when parsing a full response containing `<think>...</think>`).
    pub const fn new_in_content() -> Self {
        Self {
            state: ParserState::Content,
            buf: String::new(),
        }
    }

    /// Feeds the next decoded text chunk and returns all newly completed
    /// [`StreamEvent`] items.
    pub fn push_text(&mut self, chunk: &str) -> Vec<StreamEvent> {
        if self.state == ParserState::Finished || chunk.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        let mut events = Vec::new();
        self.advance(&mut events);
        events
    }

    /// Flushes any buffered partial tags at end-of-generation and returns final
    /// [`StreamEvent`] items.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.advance(&mut events);
        if self.state == ParserState::Finished {
            return events;
        }
        let remaining = std::mem::take(&mut self.buf);
        match self.state {
            ParserState::Thinking => {
                if !remaining.is_empty() {
                    events.push(StreamEvent::ReasoningDelta(remaining));
                }
            }
            ParserState::PostThinkWhitespace => {
                let trimmed = remaining.trim_start_matches(['\n', '\r']);
                if !trimmed.is_empty() {
                    events.push(StreamEvent::ContentDelta(trimmed.to_owned()));
                }
            }
            ParserState::Content => {
                if !remaining.is_empty() {
                    events.push(StreamEvent::ContentDelta(remaining));
                }
            }
            ParserState::InToolCall => {
                if let Some(call) = parse_tool_call_body(&remaining) {
                    events.push(StreamEvent::ToolCall(call));
                } else if !remaining.is_empty() {
                    let mut raw = String::from("<tool_call>");
                    raw.push_str(&remaining);
                    events.push(StreamEvent::ContentDelta(raw));
                }
            }
            ParserState::Finished => {}
        }
        self.state = ParserState::Finished;
        events
    }

    fn advance(&mut self, events: &mut Vec<StreamEvent>) {
        loop {
            let progressed = match self.state {
                ParserState::Finished => false,
                ParserState::Thinking => self.advance_thinking(events),
                ParserState::PostThinkWhitespace => self.advance_post_think_ws(),
                ParserState::Content => self.advance_content(events),
                ParserState::InToolCall => self.advance_tool_call(events),
            };
            if !progressed {
                break;
            }
        }
    }

    fn advance_thinking(&mut self, events: &mut Vec<StreamEvent>) -> bool {
        const THINK_CLOSE: &str = "</think>";
        const IM_END: &str = "<|im_end|>";
        const ENDOFTEXT: &str = "<|endoftext|>";

        if let Some((pos, tag)) = find_earliest(&self.buf, &[THINK_CLOSE, IM_END, ENDOFTEXT]) {
            if pos > 0 {
                events.push(StreamEvent::ReasoningDelta(self.buf[..pos].to_owned()));
            }
            self.buf.drain(..pos + tag.len());
            if tag == THINK_CLOSE {
                self.state = ParserState::PostThinkWhitespace;
            } else {
                self.buf.clear();
                self.state = ParserState::Finished;
            }
            return true;
        }
        let keep = longest_partial_tag_suffix(&self.buf, &[THINK_CLOSE, IM_END, ENDOFTEXT]);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            let piece: String = self.buf.drain(..emit_len).collect();
            events.push(StreamEvent::ReasoningDelta(piece));
        }
        false
    }

    fn advance_post_think_ws(&mut self) -> bool {
        let strip_len = self
            .buf
            .bytes()
            .take_while(|&b| b == b'\n' || b == b'\r')
            .count();
        if strip_len > 0 {
            self.buf.drain(..strip_len);
        }
        if self.buf.is_empty() {
            return false;
        }
        self.state = ParserState::Content;
        true
    }

    fn advance_content(&mut self, events: &mut Vec<StreamEvent>) -> bool {
        const THINK_OPEN: &str = "<think>";
        const TOOL_OPEN: &str = "<tool_call>";
        const IM_END: &str = "<|im_end|>";
        const ENDOFTEXT: &str = "<|endoftext|>";

        if let Some((pos, tag)) =
            find_earliest(&self.buf, &[TOOL_OPEN, THINK_OPEN, IM_END, ENDOFTEXT])
        {
            if pos > 0 {
                events.push(StreamEvent::ContentDelta(self.buf[..pos].to_owned()));
            }
            self.buf.drain(..pos + tag.len());
            if tag == TOOL_OPEN {
                self.state = ParserState::InToolCall;
            } else if tag == THINK_OPEN {
                self.state = ParserState::Thinking;
            } else {
                self.buf.clear();
                self.state = ParserState::Finished;
            }
            return true;
        }
        let keep =
            longest_partial_tag_suffix(&self.buf, &[TOOL_OPEN, THINK_OPEN, IM_END, ENDOFTEXT]);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            let piece: String = self.buf.drain(..emit_len).collect();
            events.push(StreamEvent::ContentDelta(piece));
        }
        false
    }

    fn advance_tool_call(&mut self, events: &mut Vec<StreamEvent>) -> bool {
        const TOOL_OPEN: &str = "<tool_call>";
        const TOOL_CLOSE: &str = "</tool_call>";
        const IM_END: &str = "<|im_end|>";
        const ENDOFTEXT: &str = "<|endoftext|>";

        let Some((pos, tag)) = find_earliest(&self.buf, &[TOOL_CLOSE, IM_END, ENDOFTEXT]) else {
            return false;
        };
        let body = self.buf[..pos].to_owned();
        self.buf.drain(..pos + tag.len());
        if let Some(call) = parse_tool_call_body(&body) {
            events.push(StreamEvent::ToolCall(call));
        } else {
            let mut fallback = String::from(TOOL_OPEN);
            fallback.push_str(&body);
            if tag == TOOL_CLOSE {
                fallback.push_str(TOOL_CLOSE);
            }
            events.push(StreamEvent::ContentDelta(fallback));
        }
        if tag == TOOL_CLOSE {
            self.state = ParserState::PostThinkWhitespace;
        } else {
            self.buf.clear();
            self.state = ParserState::Finished;
        }
        true
    }
}

/// Parses a complete assistant response string into separated reasoning,
/// content, and tool calls.
pub fn parse_assistant_output(text: &str, mode: ThinkingMode) -> ParsedAssistantOutput {
    let mut parser = match mode {
        ThinkingMode::Enabled => StreamOutputParser::new_in_thinking(),
        ThinkingMode::Disabled => StreamOutputParser::new_in_content(),
    };
    let mut out = ParsedAssistantOutput::default();
    for event in parser.push_text(text).into_iter().chain(parser.finish()) {
        match event {
            StreamEvent::ReasoningDelta(s) => out.reasoning_content.push_str(&s),
            StreamEvent::ContentDelta(s) => out.content.push_str(&s),
            StreamEvent::ToolCall(call) => out.tool_calls.push(call),
        }
    }
    out
}

fn find_earliest<'a>(haystack: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &tag in tags {
        if let Some(pos) = haystack.find(tag) {
            match best {
                Some((best_pos, _)) if pos >= best_pos => {}
                _ => best = Some((pos, tag)),
            }
        }
    }
    best
}

/// Returns the byte length of the longest suffix of `buf` that is a proper
/// non-empty prefix of any tag in `tags`.
fn longest_partial_tag_suffix(buf: &str, tags: &[&str]) -> usize {
    let bytes = buf.as_bytes();
    let max_tag_len = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    let max_check = bytes.len().min(max_tag_len.saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = bytes.len() - len;
        if !buf.is_char_boundary(start) {
            continue;
        }
        let suffix = &bytes[start..];
        if tags.iter().any(|tag| tag.as_bytes().starts_with(suffix)) {
            return len;
        }
    }
    0
}

/// Parses the body inside `<tool_call>...</tool_call>`, supporting Qwen3.5 XML
/// (`<function=NAME><parameter=K>V</parameter></function>`) and falling back to
/// JSON (`{"name": ..., "arguments": {...}}`).
fn parse_tool_call_body(body: &str) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    if let Some(func_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[func_start + "<function=".len()..];
        let name_end = after_eq.find('>')?;
        let name = after_eq[..name_end].trim().to_owned();
        if name.is_empty() {
            return None;
        }
        let rest = &after_eq[name_end + 1..];
        let func_body = match rest.find("</function>") {
            Some(end) => &rest[..end],
            None => rest,
        };

        let mut arguments = serde_json::Map::new();
        let mut raw_arguments = BTreeMap::new();
        let mut scan = func_body;

        while let Some(p_start) = scan.find("<parameter=") {
            let after_p = &scan[p_start + "<parameter=".len()..];
            let Some(key_end) = after_p.find('>') else {
                break;
            };
            let key = after_p[..key_end].trim().to_owned();
            let val_rest = &after_p[key_end + 1..];
            let Some(val_end) = val_rest.find("</parameter>") else {
                break;
            };
            let mut val_slice = &val_rest[..val_end];
            // Strip the single leading and trailing newline emitted by the template.
            if let Some(stripped) = val_slice.strip_prefix('\n') {
                val_slice = stripped;
            }
            if let Some(stripped) = val_slice.strip_suffix('\n') {
                val_slice = stripped;
            }
            let raw_val = val_slice.to_owned();
            let parsed_val = parse_parameter_value(&raw_val);
            raw_arguments.insert(key.clone(), raw_val);
            arguments.insert(key, parsed_val);
            scan = &val_rest[val_end + "</parameter>".len()..];
        }

        return Some(ParsedToolCall {
            name,
            arguments,
            raw_arguments,
        });
    }

    // Fallback: JSON object tool call `{"name": "...", "arguments": {...}}`.
    if trimmed.starts_with('{')
        && let Ok(serde_json::Value::Object(obj)) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(serde_json::Value::String(name)) = obj.get("name")
    {
        let arguments = match obj.get("arguments") {
            Some(serde_json::Value::Object(map)) => map.clone(),
            Some(serde_json::Value::String(s)) => {
                serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(s)
                    .unwrap_or_default()
            }
            _ => serde_json::Map::new(),
        };
        let raw_arguments = arguments
            .iter()
            .map(|(k, v)| {
                let raw = match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                (k.clone(), raw)
            })
            .collect();
        return Some(ParsedToolCall {
            name: name.clone(),
            arguments,
            raw_arguments,
        });
    }

    None
}

fn parse_parameter_value(raw: &str) -> serde_json::Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return serde_json::Value::String(raw.to_owned());
    }
    let looks_json = matches!(trimmed, "true" | "false" | "null")
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_digit() || b == b'-');
    if looks_json && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return val;
    }
    serde_json::Value::String(raw.to_owned())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::json;

    use crate::gguf::GgufFile;

    use super::{
        ChatFormatOptions, ChatMessage, DecodeMode, GenerationPrompt, Qwen35Tokenizer,
        ReasoningEffort, SpecialTokenMode, StreamEvent, StreamOutputParser, ThinkingHistory,
        ThinkingMode, ToolCall, format_chat_prompt, parse_assistant_output, pretokenize_qwen35,
    };

    const SPARK_MODEL_PATH: &str =
        "/home/slx-dgx/models/qwen38-blend/Qwen3.8-3.6-27B-blend-Q5_K_M.gguf";

    #[test]
    fn pretokenizer_handles_contractions_digits_whitespace_and_punctuation() {
        assert_eq!(
            pretokenize_qwen35("It's 17*23 = 391!\n"),
            vec!["It", "'s", " ", "1", "7", "*", "2", "3", " =", " ", "3", "9", "1", "!\n"],
            "contraction, single-digit splitting, and trailing newline"
        );
        assert_eq!(
            pretokenize_qwen35("   hello   world"),
            vec!["  ", " hello", "  ", " world"],
            "whitespace lookahead leaves one space for next word"
        );
        assert_eq!(
            pretokenize_qwen35("def is_prime(n):\n    return n > 1"),
            vec![
                "def",
                " is",
                "_prime",
                "(n",
                "):\n",
                "   ",
                " return",
                " n",
                " >",
                " ",
                "1"
            ],
            "python indentation and identifiers"
        );
    }

    #[test]
    fn chatml_formatter_matches_gguf_template() {
        let messages = vec![
            ChatMessage::system("You are a concise coder."),
            ChatMessage::user("What is 17*23?"),
        ];
        let prompt = format_chat_prompt(
            &messages,
            &[],
            ChatFormatOptions {
                thinking: ThinkingMode::Enabled,
                reasoning_effort: ReasoningEffort::Medium,
                generation_prompt: GenerationPrompt::Include,
                thinking_history: ThinkingHistory::Preserve,
            },
        )
        .expect("format chat prompt");

        let expected = "<|im_start|>system\nYou are a concise coder.<|im_end|>\n<|im_start|>user\nWhat is 17*23?<|im_end|>\n<|im_start|>assistant\n<think>\n";
        assert_eq!(prompt, expected, "medium thinking prompt mismatch");

        let no_think = format_chat_prompt(
            &messages,
            &[],
            ChatFormatOptions {
                thinking: ThinkingMode::Disabled,
                reasoning_effort: ReasoningEffort::XHigh,
                generation_prompt: GenerationPrompt::Include,
                thinking_history: ThinkingHistory::Preserve,
            },
        )
        .expect("format disabled thinking prompt");
        let expected_no_think = "<|im_start|>system\nYou are a concise coder.<|im_end|>\n<|im_start|>user\nWhat is 17*23?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        assert_eq!(no_think, expected_no_think, "disabled thinking prompt mismatch");
    }

    #[test]
    fn chatml_formatter_renders_tools_and_tool_roundtrip() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })];
        let mut args = serde_json::Map::new();
        args.insert("city".to_owned(), json!("Zurich"));
        args.insert("days".to_owned(), json!(3));

        let messages = vec![
            ChatMessage::user("Weather in Zurich?"),
            ChatMessage::assistant(
                "",
                Some("Need to call get_weather.".to_owned()),
                vec![ToolCall {
                    name: "get_weather".to_owned(),
                    arguments: args,
                }],
            ),
            ChatMessage::tool("{\"temp_c\": 14}"),
        ];

        let prompt = format_chat_prompt(
            &messages,
            &tools,
            ChatFormatOptions {
                thinking: ThinkingMode::Enabled,
                reasoning_effort: ReasoningEffort::Medium,
                generation_prompt: GenerationPrompt::Include,
                thinking_history: ThinkingHistory::Preserve,
            },
        )
        .expect("format tool conversation");

        assert!(prompt.contains("<tools>\n{"), "tools header present");
        assert!(
            prompt.contains("<tool_call>\n<function=get_weather>\n<parameter=city>\nZurich\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n"),
            "assistant tool call block mismatch: {prompt}"
        );
        assert!(
            prompt.contains("<|im_start|>user\n<tool_response>\n{\"temp_c\": 14}\n</tool_response><|im_end|>\n"),
            "tool response block mismatch: {prompt}"
        );
        assert!(
            prompt.ends_with("<|im_start|>assistant\n<think>\n"),
            "generation prompt suffix mismatch"
        );
    }

    #[test]
    fn stream_output_parser_handles_byte_by_byte_splits_for_thinking_and_tools() {
        let full = "Let me check.\n17 * 23 = 391.</think>\n\nThe answer is 391.\n\n<tool_call>\n<function=save_note>\n<parameter=title>\nMath\n</parameter>\n<parameter=value>\n391\n</parameter>\n</function>\n</tool_call><|im_end|>";

        // Feed one char at a time to stress-test partial tag buffering.
        let mut parser = StreamOutputParser::new_in_thinking();
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();

        for ch in full.chars() {
            let mut tmp = [0_u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            for ev in parser.push_text(s) {
                match ev {
                    StreamEvent::ReasoningDelta(d) => reasoning.push_str(&d),
                    StreamEvent::ContentDelta(d) => content.push_str(&d),
                    StreamEvent::ToolCall(tc) => tool_calls.push(tc),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                StreamEvent::ReasoningDelta(d) => reasoning.push_str(&d),
                StreamEvent::ContentDelta(d) => content.push_str(&d),
                StreamEvent::ToolCall(tc) => tool_calls.push(tc),
            }
        }

        assert_eq!(reasoning, "Let me check.\n17 * 23 = 391.", "reasoning mismatch");
        assert_eq!(content, "The answer is 391.\n\n", "content mismatch");
        assert_eq!(tool_calls.len(), 1, "expected 1 tool call");
        assert_eq!(tool_calls[0].name, "save_note", "tool name mismatch");
        assert_eq!(
            tool_calls[0].arguments.get("title"),
            Some(&json!("Math")),
            "string arg mismatch"
        );
        assert_eq!(
            tool_calls[0].arguments.get("value"),
            Some(&json!(391)),
            "numeric arg mismatch"
        );

        let batch = parse_assistant_output(full, ThinkingMode::Enabled);
        assert_eq!(batch.reasoning_content, reasoning, "batch reasoning parity");
        assert_eq!(batch.content, content, "batch content parity");
        assert_eq!(batch.tool_calls, tool_calls, "batch tool_calls parity");
    }

    #[test]
    fn spark_qwen35_tokenizer_loads_roundtrips_and_matches_special_ids() {
        if !Path::new(SPARK_MODEL_PATH).exists() {
            return;
        }
        let gguf = GgufFile::open(SPARK_MODEL_PATH).expect("open GGUF");
        let tok = Qwen35Tokenizer::from_gguf(&gguf).expect("load tokenizer from GGUF");

        assert_eq!(tok.vocab_size(), 248_320, "vocab_size");
        assert_eq!(tok.bos_token_id(), 248_044, "bos_token_id");
        assert_eq!(tok.eos_token_id(), 248_046, "eos_token_id");
        assert!(!tok.add_bos_token(), "add_bos_token");

        assert_eq!(tok.token_id("<|endoftext|>"), Some(248_044), "<|endoftext|>");
        assert_eq!(tok.token_id("<|im_start|>"), Some(248_045), "<|im_start|>");
        assert_eq!(tok.token_id("<|im_end|>"), Some(248_046), "<|im_end|>");
        assert_eq!(tok.token_id("<tool_call>"), Some(248_058), "<tool_call>");
        assert_eq!(tok.token_id("</tool_call>"), Some(248_059), "</tool_call>");
        assert_eq!(tok.token_id("<tool_response>"), Some(248_066), "<tool_response>");
        assert_eq!(tok.token_id("</tool_response>"), Some(248_067), "</tool_response>");
        assert_eq!(tok.token_id("<think>"), Some(248_068), "<think>");
        assert_eq!(tok.token_id("</think>"), Some(248_069), "</think>");

        let samples = [
            "The quick brown fox jumps over the lazy dog. It's 2026!",
            "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % i != 0 for i in range(2, int(n**0.5) + 1))\n",
            "What is 17*23? Reply with just the number.",
            "日本語と🚀🔥絵文字と café résumé",
            "<|im_start|>user\nWhat is 17*23?<|im_end|>\n<|im_start|>assistant\n<think>\n",
        ];

        for text in samples {
            let ids = tok.encode(text);
            assert!(!ids.is_empty(), "non-empty encoding for {text:?}");
            let decoded = tok.decode_with_mode(&ids, DecodeMode::KeepSpecial);
            assert_eq!(decoded, text, "exact roundtrip mismatch for {text:?}");

            // Also verify streaming UTF-8 decoder produces identical output.
            let mut stream = tok.stream_decoder(DecodeMode::KeepSpecial);
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&stream.push_token(id));
            }
            streamed.push_str(&stream.finish());
            assert_eq!(streamed, text, "streaming decode mismatch for {text:?}");
        }

        // Verify SpecialTokenMode::Literal keeps control tokens as BPE text.
        let lit_ids = tok.encode_with_mode("<|im_start|>", SpecialTokenMode::Literal);
        assert_ne!(
            lit_ids,
            vec![248_045],
            "Literal mode must not emit control token ID directly"
        );
        let parse_ids = tok.encode_with_mode("<|im_start|><think>", SpecialTokenMode::Parse);
        assert_eq!(
            parse_ids,
            vec![248_045, 248_068],
            "Parse mode must emit exact special token IDs"
        );
    }

    /// Ground-truth token IDs produced by `llama_tokenize` (`libllama.so` in
    /// `/home/slx-dgx/src/llama.cpp/build/bin`) on `Qwen3.8-3.6-27B-blend-Q5_K_M.gguf`.
    const LLAMA_CPP_PARITY_CASES: &[(&str, SpecialTokenMode, &str, &[u32])] = &[
        (
            "english",
            SpecialTokenMode::Parse,
            "The quick brown fox jumps over the lazy dog. It's 2026 — don't stop, we're just getting started!",
            &[
                760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 1049, 579, 220, 17, 15,
                17, 21, 1892, 1459, 914, 2842, 11, 567, 2224, 1066, 3583, 3727, 0,
            ],
        ),
        (
            "python",
            SpecialTokenMode::Parse,
            "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % i != 0 for i in range(2, int(n**0.5) + 1))\n",
            &[
                727, 369, 36951, 1393, 25, 514, 8, 1411, 1744, 25, 198, 262, 413, 307, 361, 220,
                17, 25, 198, 285, 460, 3439, 198, 262, 460, 660, 1393, 984, 585, 931, 220, 15, 364,
                585, 303, 2020, 7, 17, 11, 514, 1393, 332, 15, 13, 20, 8, 478, 220, 16, 578, 198,
            ],
        ),
        (
            "math",
            SpecialTokenMode::Parse,
            "What is 17*23? Reply with just the number.",
            &[3710, 369, 220, 16, 22, 9, 17, 18, 30, 17308, 440, 1066, 279, 1324, 13],
        ),
        (
            "special_parse",
            SpecialTokenMode::Parse,
            "<|im_start|>assistant\n<think>\n17*23=391\n</think>\n\n391<|im_end|>\n",
            &[
                248_045, 74455, 198, 248_068, 198, 16, 22, 9, 17, 18, 28, 18, 24, 16, 198, 248_069,
                271, 18, 24, 16, 248_046, 198,
            ],
        ),
        (
            "special_literal",
            SpecialTokenMode::Literal,
            "<|im_start|>assistant\n<think>\n17*23=391\n</think>\n\n391<|im_end|>\n",
            &[
                27, 91, 316, 4747, 91, 29, 74455, 198, 248_068, 198, 16, 22, 9, 17, 18, 28, 18, 24,
                16, 198, 248_069, 271, 18, 24, 16, 27, 91, 316, 6018, 91, 29, 198,
            ],
        ),
        (
            "unicode_emoji_ws",
            SpecialTokenMode::Parse,
            "日本語と🚀🔥絵文字と café résumé   leading\t\tspaces\r\n\r\nend",
            &[
                247_359, 18602, 9008, 248, 222, 9008, 242, 98, 246_919, 99943, 18602, 50203,
                238_976, 256, 6187, 197, 1838, 26453, 845, 400,
            ],
        ),
        (
            "chatml",
            SpecialTokenMode::Parse,
            "<|im_start|>system\nYou are a concise coder.<|im_end|>\n<|im_start|>user\nWhat is 17*23? Reply with just the number.<|im_end|>\n<|im_start|>assistant\n<think>\n",
            &[
                248_045, 8678, 198, 2523, 513, 264, 61446, 80661, 13, 248_046, 198, 248_045, 846,
                198, 3710, 369, 220, 16, 22, 9, 17, 18, 30, 17308, 440, 1066, 279, 1324, 13,
                248_046, 198, 248_045, 74455, 198, 248_068, 198,
            ],
        ),
        (
            "chatml_tools",
            SpecialTokenMode::Parse,
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\":\"function\"}\n</tools><|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nOk\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nprint(1)\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n",
            &[
                248_045, 8678, 198, 2, 13455, 271, 2523, 599, 2528, 310, 279, 2614, 5568, 25, 271,
                27, 15449, 29, 198, 4754, 1267, 3147, 1628, 8934, 198, 510, 15449, 29, 248_046,
                198, 248_045, 846, 198, 12675, 248_046, 198, 248_045, 74455, 198, 248_068, 198,
                11245, 198, 248_069, 271, 248_058, 198, 27, 1628, 86779, 2378, 29, 198, 27, 15704,
                79114, 29, 198, 3431, 14905, 6971, 198, 510, 15704, 29, 198, 510, 1628, 29, 198,
                248_059, 248_046, 198, 248_045, 846, 198, 248_066, 198, 1302, 7, 16, 8, 198,
                248_067, 248_046, 198, 248_045, 74455, 198, 248_068, 198,
            ],
        ),
    ];

    #[test]
    fn spark_qwen35_tokenizer_matches_llama_cpp_token_ids_100_percent() {
        if !Path::new(SPARK_MODEL_PATH).exists() {
            return;
        }
        let gguf = GgufFile::open(SPARK_MODEL_PATH).expect("open GGUF");
        let tok = Qwen35Tokenizer::from_gguf(&gguf).expect("load tokenizer");

        for &(label, mode, text, expected) in LLAMA_CPP_PARITY_CASES {
            let actual = tok.encode_with_mode(text, mode);
            assert_eq!(
                actual.as_slice(),
                expected,
                "token-ID parity mismatch against llama.cpp on case '{label}'"
            );
        }

        // Also verify encode_chat produces exact parity on the ChatML case.
        let chat_ids = tok
            .encode_chat(
                &[
                    ChatMessage::system("You are a concise coder."),
                    ChatMessage::user("What is 17*23? Reply with just the number."),
                ],
                &[],
                ChatFormatOptions {
                    thinking: ThinkingMode::Enabled,
                    reasoning_effort: ReasoningEffort::Medium,
                    generation_prompt: GenerationPrompt::Include,
                    thinking_history: ThinkingHistory::Preserve,
                },
            )
            .expect("encode_chat");
        assert_eq!(
            chat_ids.as_slice(),
            LLAMA_CPP_PARITY_CASES[6].3,
            "encode_chat must match llama.cpp ChatML token IDs"
        );
    }
}
