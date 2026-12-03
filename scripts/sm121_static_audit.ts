#!/usr/bin/env bun
/**
 * CPU-only SM121a (NVIDIA DGX Spark GB10) static compiler resource & SASS audit
 * for crates/ds-cuda/csrc.
 *
 * Performs ZERO GPU allocations, kernel launches, or profiling.
 * Mirrors the exact nvcc flags in crates/ds-cuda/build.rs and compares:
 *   1. baseline (exact build.rs flags for sm_121a + -DDS_TARGET_SM121=1 + -mcpu=native)
 *   2. verbose  (+ -Xptxas=-v)
 *   3. lineinfo (+ -Xptxas=-v -lineinfo, when --no-lineinfo is not set)
 *
 * Also verifies zero SM103-only tcgen05 instructions appear in sm_121a SASS and
 * accurately counts HMMA / mma.sync Tensor Core ops and LDSM (ldmatrix) loads.
 *
 * Usage:
 *   bun scripts/sm121_static_audit.ts [--out-dir <new-dir>] [--work-dir <tmp>] [--no-lineinfo]
 */

import { createHash } from "crypto";
import { spawn, spawnSync } from "child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "fs";
import { join, resolve } from "path";

const CUDA_HOME = process.env.CUDA_HOME || "/usr/local/cuda";
const CUDA_BIN = join(CUDA_HOME, "bin");
const NVCC = join(CUDA_BIN, "nvcc");
const CUOBJDUMP = join(CUDA_BIN, "cuobjdump");
const CUDA_INC = join(CUDA_HOME, "include");

interface CuTarget {
  stem: string;
  src: string;
  incDir: string;
  extraFlags: string[];
}

// Must stay aligned with crates/ds-cuda/build.rs and crates/qwen35-spark/build.rs
const CU_TARGETS: readonly CuTarget[] = [
  { stem: "ds_norm_rope", src: "crates/ds-cuda/csrc/ds_norm_rope.cu", incDir: "crates/ds-cuda/csrc", extraFlags: ["-DDS_TARGET_SM121=1"] },
  { stem: "ds_quant_gemm", src: "crates/ds-cuda/csrc/ds_quant_gemm.cu", incDir: "crates/ds-cuda/csrc", extraFlags: ["-DDS_TARGET_SM121=1"] },
  { stem: "ds_attention", src: "crates/ds-cuda/csrc/ds_attention.cu", incDir: "crates/ds-cuda/csrc", extraFlags: ["-DDS_TARGET_SM121=1"] },
  { stem: "ds_moe", src: "crates/ds-cuda/csrc/ds_moe.cu", incDir: "crates/ds-cuda/csrc", extraFlags: ["-DDS_TARGET_SM121=1"] },
  { stem: "ds_cublaslt", src: "crates/ds-cuda/csrc/ds_cublaslt.cu", incDir: "crates/ds-cuda/csrc", extraFlags: ["-DDS_TARGET_SM121=1"] },
  { stem: "ds_megakernel", src: "crates/ds-cuda/csrc/ds_megakernel.cu", incDir: "crates/ds-cuda/csrc", extraFlags: ["-DDS_TARGET_SM121=1"] },
  { stem: "ds_vision", src: "crates/ds-cuda/csrc/ds_vision.cu", incDir: "crates/ds-cuda/csrc", extraFlags: ["-DDS_TARGET_SM121=1"] },
  { stem: "qwen35_kernels", src: "crates/qwen35-spark/csrc/qwen35_kernels.cu", incDir: "crates/qwen35-spark/csrc", extraFlags: [] },
  { stem: "qwen38_nvfp4", src: "crates/qwen35-spark/csrc/qwen38_nvfp4.cu", incDir: "crates/qwen35-spark/csrc", extraFlags: [] },
  { stem: "qwen38_fp8", src: "crates/qwen35-spark/csrc/qwen38_fp8.cu", incDir: "crates/qwen35-spark/csrc", extraFlags: [] },
  { stem: "qwen38_gdn", src: "crates/qwen35-spark/csrc/qwen38_gdn.cu", incDir: "crates/qwen35-spark/csrc", extraFlags: [] },
  { stem: "qwen38_gdn_prefill", src: "crates/qwen35-spark/csrc/qwen38_gdn_prefill.cu", incDir: "crates/qwen35-spark/csrc", extraFlags: [] },
  { stem: "qwen38_block", src: "crates/qwen35-spark/csrc/qwen38_block.cu", incDir: "crates/qwen35-spark/csrc", extraFlags: [] },
  { stem: "qwen38_attention", src: "crates/qwen35-spark/csrc/qwen38_attention.cu", incDir: "crates/qwen35-spark/csrc", extraFlags: [] },
  { stem: "qwen38_dflash2", src: "crates/qwen35-spark/csrc/qwen38_dflash2.cu", incDir: "crates/qwen35-spark/csrc", extraFlags: [] },
];

const COMMON_HEADERS = [
  "crates/ds-cuda/csrc/ds_kernels.h",
  "crates/ds-cuda/csrc/ds_common.cuh",
  "crates/qwen35-spark/csrc/qwen35_kernels.h",
  "crates/qwen35-spark/csrc/qwen38_prefill_gemm.cuh",
] as const;

const BUILD_RS_NVCC_FLAGS = [
  "-gencode=arch=compute_121a,code=sm_121a",
  "-O3",
  "--use_fast_math",
  "-std=c++20",
  "-Xcompiler",
  "-fPIC,-O3,-mcpu=native",
  "-I",
  CUDA_INC,
];

function flagsForTarget(t: CuTarget): string[] {
  return [...BUILD_RS_NVCC_FLAGS, ...t.extraFlags, "-I", t.incDir];
}

interface PtxasKernel {
  name: string;
  arch: string;
  regs: number;
  barriers: number;
  smemBytes: number;
  cumulativeStackBytes: number;
  stackFrameBytes: number;
  spillStoreBytes: number;
  spillLoadBytes: number;
  cmem: string;
}

interface SassStats {
  name: string;
  insts: number;
  encodedWords: number;
  ldl: number;
  stl: number;
  ldg: number;
  stg: number;
  lds: number;
  lds128: number;
  ldsm: number;
  sts: number;
  bar: number;
  shfl: number;
  mufu: number;
  hmma: number;
  mma: number;
  tcgen05: number;
  ldgsts: number;
  tma: number;
  f2fpE2m1: number;
  hfma2: number;
  shf: number;
  lop3: number;
  prmt: number;
  bra: number;
  sassSha256: string;
}

function sha256File(p: string): string {
  return createHash("sha256").update(readFileSync(p)).digest("hex");
}

function sha256Text(s: string): string {
  return createHash("sha256").update(s).digest("hex");
}

function runCmdSync(bin: string, args: string[]): string {
  const res = spawnSync(bin, args, { encoding: "utf8" });
  if (res.status !== 0) {
    throw new Error(`${bin} ${args.join(" ")} failed (exit ${res.status}): ${res.stderr}`);
  }
  return (res.stdout || "").trim();
}

function tryCmdSync(bin: string, args: string[]): string | null {
  const res = spawnSync(bin, args, { encoding: "utf8" });
  if (res.status !== 0) return null;
  return (res.stdout || "").trim();
}

function runAsync(bin: string, args: string[]): Promise<{ stdout: string; stderr: string; code: number }> {
  return new Promise((resolvePromise, reject) => {
    const child = spawn(bin, args, { stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => resolvePromise({ stdout, stderr, code: code ?? 1 }));
  });
}

function parsePtxasLog(txt: string): PtxasKernel[] {
  const kernels: PtxasKernel[] = [];
  let cur: PtxasKernel | null = null;
  for (const line of txt.split("\n")) {
    let m = line.match(/Compiling entry function '([^']+)' for '([^']+)'/);
    if (m) {
      cur = {
        name: m[1],
        arch: m[2],
        regs: 0,
        barriers: 0,
        smemBytes: 0,
        cumulativeStackBytes: 0,
        stackFrameBytes: 0,
        spillStoreBytes: 0,
        spillLoadBytes: 0,
        cmem: "",
      };
      kernels.push(cur);
      continue;
    }
    if (!cur) continue;
    m = line.match(/(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads/);
    if (m) {
      cur.stackFrameBytes = Number(m[1]);
      cur.spillStoreBytes = Number(m[2]);
      cur.spillLoadBytes = Number(m[3]);
    }
    if (line.includes("Used ") && line.includes("registers")) {
      const regM = line.match(/Used (\d+) registers/);
      if (regM) cur.regs = Number(regM[1]);
      const barM = line.match(/used (\d+) barriers/);
      if (barM) cur.barriers = Number(barM[1]);
      const cumM = line.match(/(\d+) bytes cumulative stack size/);
      if (cumM) cur.cumulativeStackBytes = Number(cumM[1]);
      const smemM = line.match(/(\d+) bytes smem/);
      if (smemM) cur.smemBytes = Number(smemM[1]);
      const cmemParts = [...line.matchAll(/(\d+ bytes cmem\[\d+\])/g)].map((x) => x[1]);
      if (cmemParts.length > 0) cur.cmem = cmemParts.join(", ");
    }
  }
  return kernels;
}

function parseSass(txt: string): Record<string, SassStats> {
  const funcs: Record<string, SassStats> = {};
  let cur: SassStats | null = null;
  let curEncodedWords: string[] = [];
  let expectHighWord = false;

  const finalize = () => {
    if (cur) {
      if (expectHighWord || cur.insts === 0 || curEncodedWords.length !== cur.insts * 2) {
        throw new Error(
          `Incomplete SASS parse for ${cur.name}: insts=${cur.insts}, encodedWords=${curEncodedWords.length}, expectHighWord=${expectHighWord}`,
        );
      }
      cur.encodedWords = curEncodedWords.length;
      cur.sassSha256 = sha256Text(curEncodedWords.join("\n"));
    }
  };

  for (const line of txt.split("\n")) {
    const fm = line.match(/Function\s*:\s*(\S+)/);
    if (fm) {
      finalize();
      cur = {
        name: fm[1],
        insts: 0,
        encodedWords: 0,
        ldl: 0,
        stl: 0,
        ldg: 0,
        stg: 0,
        lds: 0,
        lds128: 0,
        ldsm: 0,
        sts: 0,
        bar: 0,
        shfl: 0,
        mufu: 0,
        hmma: 0,
        mma: 0,
        tcgen05: 0,
        ldgsts: 0,
        tma: 0,
        f2fpE2m1: 0,
        hfma2: 0,
        shf: 0,
        lop3: 0,
        prmt: 0,
        bra: 0,
        sassSha256: "",
      };
      curEncodedWords = [];
      expectHighWord = false;
      funcs[fm[1]] = cur;
      continue;
    }
    if (!cur) continue;
    // Instruction line: /*addr*/ OP ... ; /* 0x... */
    if (/^\s*\/\*[0-9a-f]+\*\//.test(line)) {
      const im = line.match(/^\s*\/\*[0-9a-f]+\*\/\s+(.*?)\s*;\s*\/\*\s*(0x[0-9a-fA-F]{16})\s*\*\/\s*$/);
      if (!im) {
        throw new Error(`Malformed SASS instruction line in ${cur.name}: ${line.trim()}`);
      }
      if (expectHighWord) {
        throw new Error(`Malformed SASS in ${cur.name}: encountered instruction before high control word`);
      }
      const raw = im[1].trim();
      curEncodedWords.push(im[2].toLowerCase());
      expectHighWord = true;
      const op = raw.replace(/^@!?U?P\d+\s+/, "").trim();
      cur.insts++;
      if (/^LDL(\b|\.)/.test(op)) cur.ldl++;
      else if (/^STL(\b|\.)/.test(op)) cur.stl++;
      else if (/^LDGSTS(\b|\.)/.test(op)) cur.ldgsts++;
      else if (/^LDG(\b|\.)/.test(op)) cur.ldg++;
      else if (/^STG(\b|\.)/.test(op)) cur.stg++;
      else if (/^LDSM(\b|\.)/.test(op)) cur.ldsm++;
      else if (/^LDS\.128\b/.test(op)) cur.lds128++;
      else if (/^LDS(\b|\.)/.test(op)) cur.lds++;
      else if (/^STS(\b|\.)/.test(op)) cur.sts++;
      else if (/^(BAR|BSYNC|MEMBAR|FENCE|SYNCS)\b/.test(op)) cur.bar++;
      else if (/^SHFL\b/.test(op)) cur.shfl++;
      else if (/^MUFU\b/.test(op)) cur.mufu++;
      else if (/^(UTCMMA|UTCQMMA|UTCHMMA|UTCOMMA|TCGEN)/.test(op)) {
        cur.tcgen05++;
        cur.mma++;
      } else if (/^HMMA(\b|\.)/.test(op)) {
        cur.hmma++;
        cur.mma++;
      } else if (/^(IMMA|QMMA|OMMA|DMMA|BMMA|HGMMA|QGMMA|IGMMA)(\b|\.)/.test(op)) {
        cur.mma++;
      } else if (/^(UTMA[A-Z0-9]*|TMA[A-Z0-9]*)(\b|\.)/.test(op)) cur.tma++;
      else if (/^F2FP\.F16\.E2M1/.test(op)) cur.f2fpE2m1++;
      else if (/^HFMA2\b/.test(op)) cur.hfma2++;
      else if (/^SHF\./.test(op)) cur.shf++;
      else if (/^LOP3\b/.test(op)) cur.lop3++;
      else if (/^PRMT\b/.test(op)) cur.prmt++;
      else if (/^BRA\b/.test(op)) cur.bra++;
      continue;
    }
    // Continuation line with high 64-bit scheduling/control word: /* 0x... */
    if (/^\s*\/\*\s*0x/.test(line)) {
      const cm = line.match(/^\s*\/\*\s*(0x[0-9a-fA-F]{16})\s*\*\/\s*$/);
      if (!cm) {
        throw new Error(`Malformed SASS control word in ${cur.name}: ${line.trim()}`);
      }
      if (!expectHighWord) {
        throw new Error(`Malformed SASS in ${cur.name}: unexpected high control word without preceding instruction`);
      }
      curEncodedWords.push(cm[1].toLowerCase());
      expectHighWord = false;
    }
  }
  finalize();
  return funcs;
}

function defaultOutDir(): string {
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  return `target/sm121-audit-${stamp}`;
}

function parseArgs(argv: string[]) {
  let outDir = "";
  let workDir = "target/sm121-audit-work";
  let compareLineinfo = true;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--out-dir") outDir = argv[++i] ?? "";
    else if (a === "--work-dir") workDir = argv[++i] ?? workDir;
    else if (a === "--no-lineinfo") compareLineinfo = false;
    else throw new Error(`Unknown argument: ${a}`);
  }
  if (!outDir) {
    outDir = defaultOutDir();
  }
  return { outDir: resolve(outDir), workDir: resolve(workDir), compareLineinfo };
}

async function main() {
  const { outDir, workDir, compareLineinfo } = parseArgs(process.argv.slice(2));

  // Capture git provenance when inside a git checkout (gracefully optional for rsynced trees)
  const gitSha = tryCmdSync("git", ["rev-parse", "HEAD"]) ?? "unknown";
  const gitStatus = tryCmdSync("git", ["status", "--porcelain"]);
  const gitDirty = gitStatus !== null && gitStatus.length > 0;
  const gitDiffDsCuda =
    gitDirty ? (tryCmdSync("git", ["diff", "HEAD", "--", "crates/ds-cuda/"]) ?? "") : "";

  const compilerVersions = {
    nvcc: runCmdSync(NVCC, ["--version"]),
    ptxas: runCmdSync(join(CUDA_BIN, "ptxas"), ["--version"]),
    cuobjdump: runCmdSync(CUOBJDUMP, ["--version"]),
    nvdisasm: runCmdSync(join(CUDA_BIN, "nvdisasm"), ["--version"]),
  };

  const sourceHashes: Record<string, string> = {};
  for (const h of COMMON_HEADERS) sourceHashes[h] = sha256File(h);
  for (const target of CU_TARGETS) {
    sourceHashes[target.src] = sha256File(target.src);
  }
  sourceHashes["crates/ds-cuda/build.rs"] = sha256File("crates/ds-cuda/build.rs");
  sourceHashes["crates/qwen35-spark/build.rs"] = sha256File("crates/qwen35-spark/build.rs");

  // Strict atomic no-clobber: refuse existing non-empty outDir and claim raw/ non-recursively
  if (existsSync(outDir) && readdirSync(outDir).length > 0) {
    throw new Error(`Refusing to clobber existing non-empty --out-dir: ${outDir}`);
  }
  mkdirSync(outDir, { recursive: true });
  try {
    mkdirSync(join(outDir, "raw"));
  } catch (err) {
    throw new Error(`Refusing to clobber --out-dir (failed to exclusively create raw/): ${String(err)}`);
  }

  writeFileSync(
    join(outDir, "raw", "compiler_versions.txt"),
    Object.entries(compilerVersions)
      .map(([k, v]) => `=== ${k} ===\n${v}\n`)
      .join("\n"),
  );
  if (gitDirty) {
    writeFileSync(join(outDir, "raw", "git_diff_ds_cuda.patch"), gitDiffDsCuda + (gitDiffDsCuda ? "\n" : ""));
  }

  mkdirSync(workDir, { recursive: true });
  const runWorkDir = mkdtempSync(join(workDir, "run-"));
  const baseDir = join(runWorkDir, "baseline");
  const verbDir = join(runWorkDir, "verbose");
  const liDir = join(runWorkDir, "lineinfo");

  const objectHashes: Record<string, { baselineObj: string; verboseObj: string; lineinfoObj?: string }> = {};
  const kernels: Array<
    PtxasKernel &
      SassStats & {
        tu: string;
        verboseSassSha256: string;
        verboseSassMatch: boolean;
        lineinfoSassSha256?: string;
        lineinfoSassMatch?: boolean;
      }
  > = [];
  const verboseDiffs: string[] = [];
  const lineinfoDiffs: string[] = [];
  const warnings: Record<string, string> = {};

  try {
    mkdirSync(baseDir, { recursive: true });
    mkdirSync(verbDir, { recursive: true });
    if (compareLineinfo) mkdirSync(liDir, { recursive: true });

    // Compile all TUs in parallel (CPU-only); always settle all child processes before throwing
    const compileTasks: Promise<void>[] = [];
    for (const target of CU_TARGETS) {
      const { stem, src } = target;
      const flags = flagsForTarget(target);
      compileTasks.push(
        runAsync(NVCC, ["-c", src, "-o", join(baseDir, `${stem}.o`), ...flags]).then((r) => {
          if (r.code !== 0) throw new Error(`nvcc baseline failed for ${stem}:\n${r.stderr}`);
          if (r.stderr.trim()) warnings[stem] = r.stderr.trim();
        }),
      );
      compileTasks.push(
        runAsync(NVCC, ["-c", src, "-o", join(verbDir, `${stem}.o`), ...flags, "-Xptxas=-v"]).then(
          (r) => {
            if (r.code !== 0) throw new Error(`nvcc -Xptxas=-v failed for ${stem}:\n${r.stderr}`);
            writeFileSync(join(outDir, "raw", `${stem}.ptxas.log`), r.stderr);
          },
        ),
      );
      if (compareLineinfo) {
        compileTasks.push(
          runAsync(NVCC, [
            "-c",
            src,
            "-o",
            join(liDir, `${stem}.o`),
            ...flags,
            "-Xptxas=-v",
            "-lineinfo",
          ]).then((r) => {
            if (r.code !== 0) throw new Error(`nvcc -lineinfo failed for ${stem}:\n${r.stderr}`);
            writeFileSync(join(outDir, "raw", `${stem}.lineinfo.ptxas.log`), r.stderr);
          }),
        );
      }
    }
    const settled = await Promise.allSettled(compileTasks);
    const rejected = settled.filter((s): s is PromiseRejectedResult => s.status === "rejected");
    if (rejected.length > 0) {
      throw rejected[0].reason;
    }

    // Extract cuobjdump resource usage and full encoded SASS in parallel per TU
    for (const target of CU_TARGETS) {
      const { stem } = target;
      const bObj = join(baseDir, `${stem}.o`);
      const vObj = join(verbDir, `${stem}.o`);
      const liObj = join(liDir, `${stem}.o`);

      objectHashes[stem] = {
        baselineObj: sha256File(bObj),
        verboseObj: sha256File(vObj),
        ...(compareLineinfo ? { lineinfoObj: sha256File(liObj) } : {}),
      };

      const [resOut, bSassOut, vSassOut, liSassOut] = await Promise.all([
        runAsync(CUOBJDUMP, ["--dump-resource-usage", bObj]),
        runAsync(CUOBJDUMP, ["-sass", bObj]),
        runAsync(CUOBJDUMP, ["-sass", vObj]),
        compareLineinfo ? runAsync(CUOBJDUMP, ["-sass", liObj]) : Promise.resolve({ stdout: "", stderr: "", code: 0 }),
      ]);
      if (resOut.code !== 0 || bSassOut.code !== 0 || vSassOut.code !== 0 || liSassOut.code !== 0) {
        throw new Error(`cuobjdump failed for ${stem}`);
      }
      writeFileSync(join(outDir, "raw", `${stem}.res.txt`), resOut.stdout);

      const ptxKernels = parsePtxasLog(readFileSync(join(outDir, "raw", `${stem}.ptxas.log`), "utf8"));
      const bSass = parseSass(bSassOut.stdout);
      const vSass = parseSass(vSassOut.stdout);
      const liSass = compareLineinfo ? parseSass(liSassOut.stdout) : {};

      for (const pk of ptxKernels) {
        const bs = bSass[pk.name];
        const vs = vSass[pk.name];
        const ls = compareLineinfo ? liSass[pk.name] : undefined;
        if (!bs || !vs) {
          throw new Error(`Missing SASS for ${pk.name} in ${stem}`);
        }
        if (bs.tcgen05 > 0) {
          throw new Error(`Forbidden tcgen05 instruction found in sm_121a SASS for ${stem}:${pk.name}`);
        }
        const verboseSassMatch = bs.sassSha256 === vs.sassSha256;
        if (!verboseSassMatch) verboseDiffs.push(`${stem}:${pk.name}`);

        let lineinfoSassMatch: boolean | undefined;
        if (compareLineinfo) {
          lineinfoSassMatch = Boolean(ls && bs.sassSha256 === ls.sassSha256);
          if (!lineinfoSassMatch) lineinfoDiffs.push(`${stem}:${pk.name}`);
        }

        kernels.push({
          tu: stem,
          ...pk,
          ...bs,
          verboseSassSha256: vs.sassSha256,
          verboseSassMatch,
          ...(compareLineinfo ? { lineinfoSassSha256: ls?.sassSha256, lineinfoSassMatch } : {}),
        });
      }
    }
  } finally {
    rmSync(runWorkDir, { recursive: true, force: true });
  }

  kernels.sort(
    (a, b) =>
      b.spillStoreBytes + b.spillLoadBytes - (a.spillStoreBytes + a.spillLoadBytes) ||
      b.stackFrameBytes - a.stackFrameBytes ||
      b.regs - a.regs ||
      b.insts - a.insts,
  );

  const totalHmma = kernels.reduce((acc, k) => acc + k.hmma, 0);
  const totalMma = kernels.reduce((acc, k) => acc + k.mma, 0);
  const totalLdsm = kernels.reduce((acc, k) => acc + k.ldsm, 0);
  const totalTcgen05 = kernels.reduce((acc, k) => acc + k.tcgen05, 0);
  const totalF2fpE2m1 = kernels.reduce((acc, k) => acc + k.f2fpE2m1, 0);

  const qwen35Kernels = kernels.filter((k) => k.tu === "qwen35_kernels");
  const qwen35Spills = qwen35Kernels.filter((k) => k.spillStoreBytes > 0 || k.spillLoadBytes > 0).length;

  const report = {
    schema_version: 2,
    target_arch: "sm_121a",
    generated_at_iso: new Date().toISOString(),
    gpu_execution: "NONE (CPU-only nvcc + cuobjdump static audit)",
    caveats: [
      "Static local-memory stack frame allocation is not dynamic local-memory traffic.",
      "Register counts and zero static spills do not prove stall-free execution on hardware.",
      "SM121 (GB10) uses mma.sync (HMMA/IMMA/QMMA) + LDSM (ldmatrix) Tensor Core paths; SM103-only tcgen05 instructions must remain 0.",
      "Object (.o) SHA-256 hashes include host ELF metadata/timestamps; GPU codegen identity is verified via full 128-bit encoded per-kernel SASS SHA-256 (opcode + scheduling/control words).",
    ],
    revision: { git_sha: gitSha, git_dirty: gitDirty },
    nvcc_flags: BUILD_RS_NVCC_FLAGS,
    source_sha256: sourceHashes,
    object_sha256: objectHashes,
    compiler_warnings: warnings,
    summary: {
      total_tus: CU_TARGETS.length,
      total_kernels: kernels.length,
      kernels_with_spills: kernels.filter((k) => k.spillStoreBytes > 0 || k.spillLoadBytes > 0).length,
      qwen35_kernels: qwen35Kernels.length,
      qwen35_kernels_with_spills: qwen35Spills,
      kernels_with_stack_frame: kernels.filter((k) => k.stackFrameBytes > 0).length,
      total_hmma_insts: totalHmma,
      total_mma_insts: totalMma,
      total_ldsm_insts: totalLdsm,
      total_tcgen05_insts: totalTcgen05,
      total_f2fp_e2m1_insts: totalF2fpE2m1,
      verbose_sass_diffs: verboseDiffs.length,
      lineinfo_sass_diffs: compareLineinfo ? lineinfoDiffs.length : null,
    },
    kernels,
  };

  writeFileSync(join(outDir, "report.json"), JSON.stringify(report, null, 2) + "\n");

  const mdLines: string[] = [
    "# SM121a (DGX Spark GB10) Static Kernel Resource & SASS Audit",
    "",
    `- **Generated**: \`${report.generated_at_iso}\``,
    `- **Git SHA**: \`${gitSha}\` (dirty=\`${gitDirty}\`)`,
    `- **GPU Execution**: \`NONE\` (CPU-only \`nvcc\` + \`cuobjdump\` static audit)`,
    `- **Kernels Audited**: \`${kernels.length}\` across \`${CU_TARGETS.length}\` TUs (\`sm_121a\`, \`-DDS_TARGET_SM121=1\`, \`-mcpu=native\`)`,
    `- **Qwen3.5 Spark Kernels**: \`${qwen35Kernels.length}\` entry kernels, \`${qwen35Spills}\` with register spills`,
    `- **Tensor Core Instructions**: \`HMMA=${totalHmma}\`, \`MMA(all)=${totalMma}\`, \`LDSM(ldmatrix)=${totalLdsm}\`, \`F2FP.E2M1=${totalF2fpE2m1}\`, \`tcgen05=${totalTcgen05}\``,
    `- **Baseline vs \`-Xptxas=-v\` SASS diffs**: \`${verboseDiffs.length} / ${kernels.length}\``,
    `- **Baseline vs \`-lineinfo\` SASS diffs**: \`${compareLineinfo ? `${lineinfoDiffs.length} / ${kernels.length}` : "not run"}\``,
    `- **Kernels with static register spills**: \`${report.summary.kernels_with_spills}\``,
    `- **Kernels with static local stack frame**: \`${report.summary.kernels_with_stack_frame}\``,
    "",
    "## Caveats",
    ...report.caveats.map((c) => `- ${c}`),
    "",
    "## Top Kernels (by spill, stack, registers, SASS insts)",
    "",
    "| TU | Regs | Stack B | Spill S/L B | Smem B | Insts | LDL/STL | LDS/LDS128/LDSM | BAR | HMMA/MMA | LDGSTS/TMA | F2FP.E2M1 | SHF/LOP3/PRMT | Kernel |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
  ];

  for (const k of kernels.slice(0, 35)) {
    mdLines.push(
      `| \`${k.tu}\` | ${k.regs} | ${k.stackFrameBytes} | ${k.spillStoreBytes}/${k.spillLoadBytes} | ${k.smemBytes} | ${k.insts} | ${k.ldl}/${k.stl} | ${k.lds}/${k.lds128}/${k.ldsm} | ${k.bar} | ${k.hmma}/${k.mma} | ${k.ldgsts}/${k.tma} | ${k.f2fpE2m1} | ${k.shf}/${k.lop3}/${k.prmt} | \`${k.name}\` |`,
    );
  }
  mdLines.push("");
  writeFileSync(join(outDir, "report.md"), mdLines.join("\n"));

  console.log(
    `SM121a static audit complete: ${kernels.length} kernels across ${CU_TARGETS.length} TUs ` +
      `(qwen35_kernels: ${qwen35Kernels.length} kernels, ${qwen35Spills} spills), ` +
      `${report.summary.kernels_with_spills} total with spills, ` +
      `${report.summary.kernels_with_stack_frame} with stack frame, ` +
      `HMMA=${totalHmma}, MMA=${totalMma}, LDSM=${totalLdsm}, tcgen05=${totalTcgen05}, ` +
      `lineinfo SASS diffs=${compareLineinfo ? lineinfoDiffs.length : "skipped"}. Output: ${outDir}`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
