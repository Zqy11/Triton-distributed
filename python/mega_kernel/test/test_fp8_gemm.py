#!/usr/bin/env python3
################################################################################
#
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
################################################################################
"""Test mega_kernel fp8 grouped GEMM — correctness vs DeepGEMM & performance

Routing replicates test_mega_moe.py's round-robin per-rank (simulated recv
splits, no real dispatch); each GPU checks its own expert slice.

Usage:
    python python/mega_kernel/test/test_fp8_gemm.py
    python python/mega_kernel/test/test_fp8_gemm.py --bench
    python python/mega_kernel/test/test_fp8_gemm.py -M 32 -N 6144 --bench
"""

import argparse
import sys
import time
from pathlib import Path

# make `import mega_kernel` work from any cwd (append-only so the
# installed triton in site-packages keeps priority over this repo's copy)
_REPO_PY_DIR = Path(__file__).resolve().parents[2]
if str(_REPO_PY_DIR) not in sys.path:
    sys.path.append(str(_REPO_PY_DIR))

import torch

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8

from mega_kernel import MegaKernelBuilder

FP8_DTYPE = torch.float8_e4m3fn

# ──────────────────────────── helpers ────────────────────────────

# DeepGEMM's masked grouped GEMM only accepts a bf16 output
OUTPUT_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
}


def cdiv(a, b):
    return (a + b - 1) // b


def block_quantize_weight_fp8(w, group_n=128, group_k=128):
    """Block-wise FP8 quantization for weights (as in mega_moe.py)."""
    assert w.dim() == 3, f"Expected 3D weight [E, N, K], got {w.dim()}D"
    E, N, K = w.shape
    assert N % group_n == 0, f"N({N}) must be divisible by group_n({group_n})"
    assert K % group_k == 0, f"K({K}) must be divisible by group_k({group_k})"

    fp8_max = float(torch.finfo(FP8_DTYPE).max)

    w_reshaped = w.view(E, N // group_n, group_n, K // group_k, group_k)
    absmax = w_reshaped.abs().float().amax(dim=(2, 4))  # [E, N // group_n, K // group_k]
    scales = torch.clamp(absmax / fp8_max, min=1e-10)

    scales_expanded = scales.view(E, N // group_n, 1, K // group_k, 1)
    w_fp8 = (w_reshaped / scales_expanded).clamp(-fp8_max, fp8_max).to(FP8_DTYPE)
    w_fp8 = w_fp8.view(E, N, K)

    return w_fp8, scales


def random_counts(budget: int, parts: int):
    """Randomly split `budget` rows into `parts` non-negative counts."""
    counts = []
    for _ in range(parts):
        if budget <= 0:
            counts.append(0)
            continue
        cap = min(48, budget)
        cnt = int(torch.randint(0, cap + 1, (1,)).item())
        counts.append(cnt)
        budget -= cnt
    return counts


def generate_round_robin_exp_indices(token_num, total_num_experts, topk,
                                     seed=42, world_size=8, rank=0):
    """Uniform expert indices: every WS consecutive entries span all ranks,
    so per-peer send counts are even and every expert gets equal load."""
    experts_per_rank = total_num_experts // world_size
    total_assignments = token_num * topk

    # Interleave: [r0_e0, r1_e0, ..., rW_e0, r0_e1, ...]
    local_experts = torch.arange(experts_per_rank)
    rank_offsets = torch.arange(world_size) * experts_per_rank
    interleaved = (local_experts[:, None] + rank_offsets[None, :]).flatten()

    # Rotate per rank so different ranks cover different experts
    interleaved = interleaved.roll(rank * experts_per_rank)

    num_tiles = (total_assignments + total_num_experts - 1) // total_num_experts
    flat = interleaved.repeat(num_tiles)[:total_assignments]

    return flat.view(token_num, topk).to(torch.int32)


def reference_recv_splits(num_tokens, topk, GLOBAL_E, E, WS, rank, dev):
    """Recv-side view of the reference routing (no dispatch): counts each
    source rank's round-robin assignment sends to this rank's experts."""
    splits = torch.zeros(WS * E, dtype=torch.int32, device=dev)
    start = min(rank * E, GLOBAL_E - E)
    for s in range(WS):
        exp = generate_round_robin_exp_indices(num_tokens, GLOBAL_E, topk,
                                               world_size=WS, rank=s).to(dev)
        cnt = torch.bincount(exp.view(-1), minlength=GLOBAL_E)
        splits[s * E:(s + 1) * E] = cnt[start:start + E]
    return splits


def make_case(spec):
    torch.manual_seed(spec["seed"])
    dev = torch.cuda.current_device()
    WS, E = spec["WS"], spec["E"]
    M_tokens, topk = spec["M"], spec["topk"]
    assert topk >= 1, "--topk must be >= 1"
    MAX_M = M_tokens * topk  # rows per source slab
    N, K = spec["N"], spec["K"]
    group_n, group_k = spec["group_n"], spec["group_k"]
    WS_MAX_M = WS * MAX_M

    recv_splits = reference_recv_splits(
        M_tokens, topk, spec.get("GLOBAL_E", WS * E), E, WS,
        spec.get("rank", 0), dev)

    # random recv buffer — the gather table decides which rows are read
    x_bf16 = torch.randn(WS_MAX_M, K, dtype=torch.bfloat16, device=dev)
    input_fp8, a_scales = per_token_cast_to_fp8(x_bf16, use_ue8m0=False, gran_k=group_k)
    a_scales = a_scales.reshape(WS_MAX_M, K // group_k).contiguous()

    weight_bf16 = torch.randn(E, N, K, dtype=torch.bfloat16, device=dev)
    weight_fp8, b_scales = block_quantize_weight_fp8(weight_bf16, group_n, group_k)
    b_scales = b_scales.contiguous()

    return dict(
        name=spec["name"], WS=WS, E=E, MAX_M=MAX_M, N=N, K=K,
        M=M_tokens, topk=topk,
        GLOBAL_E=spec.get("GLOBAL_E", WS * E),
        group_n=group_n, group_k=group_k,
        BLOCK_M=spec.get("BLOCK_M"), output_dtype=spec.get("output_dtype", torch.bfloat16),
        input=input_fp8, weight=weight_fp8, a_scales=a_scales, b_scales=b_scales,
        recv_splits=recv_splits,
    )


def splits_cpu(prep, case):
    return prep["recv_splits"].to("cpu", torch.int64).tolist()


def rearrange_for_deepgemm(case, prep):
    """Per-expert 3D dense layout: each expert's rows concatenated in
    rank order at the exact 2D gather positions."""
    recv = splits_cpu(prep, case)
    WS, E, MAX_M = case["WS"], case["E"], case["MAX_M"]
    K, group_k = case["K"], case["group_k"]
    dev = case["input"].device

    counts = [sum(recv[r * E + e] for r in range(WS)) for e in range(E)]
    max_cnt = max(counts)
    if max_cnt == 0:
        return None
    m_max = ((max_cnt + 255) // 256) * 256  # 256-aligned for TMA

    ref_input = torch.zeros(E, m_max, K, dtype=FP8_DTYPE, device=dev)
    ref_scales = torch.zeros(E, m_max, K // group_k, dtype=torch.float32, device=dev)
    for e in range(E):
        dst = 0
        for r in range(WS):
            cnt = recv[r * E + e]
            if cnt == 0:
                continue
            prefix = sum(recv[r * E + p] for p in range(e))
            src_start = r * MAX_M + prefix
            ref_input[e, dst:dst + cnt] = case["input"][src_start:src_start + cnt]
            ref_scales[e, dst:dst + cnt] = case["a_scales"][src_start:src_start + cnt]
            dst += cnt
    expert_recv_count = torch.tensor(counts, dtype=torch.int32, device=dev)
    return ref_input, ref_scales, expert_recv_count


def deepgemm_reference(case, prep):
    """DeepGEMM reference over the rearranged 3D layout."""
    layout = rearrange_for_deepgemm(case, prep)
    if layout is None:
        return None
    ref_input, ref_scales, expert_recv_count = layout
    E, N = case["E"], case["N"]
    BM = case["BLOCK_M"] if case["BLOCK_M"] is not None else 64
    m_max = ref_input.shape[1]

    # SGLang pattern: expected_m from the average per-expert count, aligned to BM
    total = int(expert_recv_count.sum().item())
    expected_m = (total - 1) // E + 1
    expected_m = ((expected_m + BM - 1) // BM) * BM

    d = torch.empty(E, m_max, N, dtype=case["output_dtype"], device=case["input"].device)
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked(
        (ref_input, ref_scales),
        (case["weight"], case["b_scales"]),
        d,
        expert_recv_count,
        expected_m,
        disable_ue8m0_cast=True,
    )
    return d, expert_recv_count


def check_output(case, prep, name: str = "", verbose: bool = True):
    """Max-abs diff at matching row positions; tol = 0.5 + 0.1 * max|out|."""
    ref = deepgemm_reference(case, prep)
    if ref is None:
        if verbose:
            print(f"    {name}: no rows routed — skip comparison")
        return True
    ref_out, recv_epr = ref
    recv = splits_cpu(prep, case)
    WS, E, MAX_M = case["WS"], case["E"], case["MAX_M"]

    gemm_diff, gemm_max, total_checked = 0.0, 0.0, 0
    for e in range(E):
        n = int(recv_epr[e].item())
        if n == 0:
            continue
        ref_offset = 0
        for r in range(WS):
            cnt = recv[r * E + e]
            if cnt == 0:
                continue
            prefix = sum(recv[r * E + p] for p in range(e))
            src_start = r * MAX_M + prefix
            out_seg = case["out"][src_start:src_start + cnt].to(torch.float32)
            ref_seg = ref_out[e, ref_offset:ref_offset + cnt].to(torch.float32)
            gemm_diff = max(gemm_diff, (out_seg - ref_seg).abs().max().item())
            gemm_max = max(gemm_max, out_seg.abs().max().item())
            total_checked += cnt
            ref_offset += cnt

    atol, rtol = 0.5, 0.1
    threshold = atol + rtol * gemm_max
    if verbose:
        print(f"    {name}: rows={total_checked}  max_diff={gemm_diff:.4f}  "
              f"(|out|max={gemm_max:.3f}, threshold={threshold:.3f})")
    assert gemm_diff < threshold, \
        f"{name}: max_diff={gemm_diff:.4f} >= threshold={threshold:.4f}"
    return True


def perf_func(func, warmup_iters=10, iters=100, *args, **kwargs):
    """Performance measurement (no barrier — no process group)"""
    # Warmup
    for _ in range(warmup_iters):
        output = func(*args, **kwargs)

    torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(iters):
        output = func(*args, **kwargs)

    torch.cuda.synchronize()
    end = time.perf_counter()

    duration_ms = (end - start) / iters * 1000
    return output, duration_ms


# ─────────────────────── fp8 grouped gemm tests ────────────────────────

def test_fp8_group_gemm(spec, rank: int = 0):
    """Correctness: megakernel vs DeepGEMM, then a rerun with new
    in-place routing (same compiled kernel, no recompile)."""
    case = make_case(spec)
    dev = case["input"].device

    builder = MegaKernelBuilder(ctas_per_sm=spec.get("ctas_per_sm", 2))
    output = builder.build_fp8_group_gemm(
        case["input"], case["weight"], case["a_scales"], case["b_scales"], case["recv_splits"],
        WS=case["WS"], group_n=case["group_n"], group_k=case["group_k"],
        BLOCK_M=case["BLOCK_M"], num_tokens_per_rank=case["M"], TOPK=case["topk"],
        output_dtype=case["output_dtype"],
    )
    builder.compile()
    case["out"] = output
    prep = builder._prep_states[0]

    verbose = rank == 0
    if verbose:
        first = builder.tasks[0]
        print("=" * 60)
        print(f"[{case['name']}] fp8 grouped GEMM vs DeepGEMM (rank {rank})")
        print("=" * 60)
        print(f"M={case['M']} tokens x topk{case['topk']} -> {case['MAX_M']} rows/slab, "
              f"WS={case['WS']}, "
              f"E={case.get('GLOBAL_E', case['E'])} global -> {case['E']} per rank, "
              f"K={case['K']}, N={case['N']}, group_n={case['group_n']}, "
              f"group_k={case['group_k']}, seed={spec['seed']}")
        print(f"num_sms={builder.num_sms}  workers={builder.num_workers} ({builder.ctas_per_sm} CTA/SM)  "
              f"warps={builder.num_warps}  total_tasks={len(builder.tasks)}  "
              f"(x{first.config.TILES_PER_TASK} row-blocks/task, "
              f"BLOCK_M={first.config.BLOCK_M}, SWAP_AB={first.config.SWAP_AB})")

    # run1: megakernel vs DeepGEMM reference
    builder.run(rebuild_indices=True)
    torch.cuda.synchronize()
    if verbose:
        print(f"    packed blocks: {prep['block_counter'].item()}")
    check_output(case, prep, "run1", verbose=verbose)

    # run2: fresh uneven routing written in place, no recompile
    case["ref_splits"] = prep["recv_splits"].clone()  # kept for perf
    new_splits = []
    for _ in range(case["WS"]):
        new_splits += random_counts(case["MAX_M"], case["E"])
    prep["recv_splits"].copy_(torch.tensor(new_splits, dtype=torch.int32, device=dev))
    builder.run(rebuild_indices=True)
    torch.cuda.synchronize()
    check_output(case, prep, "run2 (new routing, no recompile)", verbose=verbose)

    return builder, case, prep


def test_fp8_group_gemm_performance(builder, case, prep,
                                     warmup: int = 10,
                                     iters: int = 100,
                                     rank: int = 0):
    """Benchmark megakernel (prep + full) vs DeepGEMM reference."""
    name = case["name"]
    BLOCK_M = case["BLOCK_M"] if case["BLOCK_M"] is not None else 64

    # benchmark on the reference routing, as test_mega_moe.py does
    if "ref_splits" in case:
        prep["recv_splits"].copy_(case["ref_splits"])

    # Stage: prep (m-indices rebuild) + megakernel
    def stage_full():
        return builder.run(rebuild_indices=True)

    # Stage: megakernel only (indices already built)
    def stage_mk():
        return builder.run(rebuild_indices=False)

    _, dur_full = perf_func(stage_full, warmup, iters)
    _, dur_mk = perf_func(stage_mk, warmup, iters)

    # Stage: DeepGEMM reference (layout rearrange outside timed region)
    dur_ref = None
    layout = rearrange_for_deepgemm(case, prep)
    if layout is not None:
        ref_input, ref_scales, expert_recv_count = layout
        if rank == 0:
            print(f"    ref_input shape: {tuple(ref_input.shape)}")
        E, N = case["E"], case["N"]
        m_max = ref_input.shape[1]
        total = int(expert_recv_count.sum().item())
        expected_m = (total - 1) // E + 1
        expected_m = ((expected_m + BLOCK_M - 1) // BLOCK_M) * BLOCK_M

        def stage_ref():
            d = torch.empty(E, m_max, N, dtype=case["output_dtype"],
                            device=case["input"].device)
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked(
                (ref_input, ref_scales),
                (case["weight"], case["b_scales"]),
                d, expert_recv_count, expected_m,
                disable_ue8m0_cast=True,
            )
            return d

        _, dur_ref = perf_func(stage_ref, warmup, iters)

    total_rows = sum(splits_cpu(prep, case))
    flops = total_rows * 2 * case["K"] * case["N"]

    if rank == 0:
        print(f"[{name}] performance: M={case['M']}x{case['topk']}={case['MAX_M']} "
              f"rows/slab, WS={case['WS']}, "
              f"K={case['K']}, N={case['N']}, E={case['E']}/rank "
              f"(global {case.get('GLOBAL_E', case['WS'] * case['E'])}), "
              f"BM={builder.tasks[0].config.BLOCK_M}, "
              f"group_n={case['group_n']}, group_k={case['group_k']}")
        print(f"  Stage timings (avg over {iters} iters):")
        print(f"    prep + megakernel:   {dur_full:.3f} ms")
        print(f"    megakernel only:     {dur_mk:.3f} ms")
        if dur_ref is not None:
            print(f"    DeepGEMM reference:  {dur_ref:.3f} ms")
            print(f"    ───────────────────────────────────────")
            print(f"    Megakernel throughput:      {flops / dur_mk / 1e9:.2f} GFLOPS")
            print(f"    DeepGEMM throughput:        {flops / dur_ref / 1e9:.2f} GFLOPS")
            print(f"    Megakernel speedup vs DeepGEMM: {dur_ref / dur_mk:.2f}x")


# ──────────────────────────── main ────────────────────────────

def spec_from_args(args: argparse.Namespace, num_gpus: int):
    """--experts is the global total (experts // num_gpus per rank);
    --WS defaults to num_gpus."""
    assert args.experts % num_gpus == 0, \
        f"--experts({args.experts}) must be divisible by num_gpus({num_gpus})"
    experts_per_rank = args.experts // num_gpus
    return dict(
        name="custom",
        WS=args.WS if args.WS is not None else num_gpus,
        E=experts_per_rank, GLOBAL_E=args.experts, M=args.max_m,
        topk=args.topk,
        N=args.N, K=args.K,
        ctas_per_sm=getattr(args, "ctas", 2),
        group_n=args.group_n, group_k=args.group_k,
        seed=args.seed, BLOCK_M=args.BM,
        output_dtype=OUTPUT_DTYPE_MAP[args.dtype],
    )


def worker(local_rank: int, num_gpus: int, args: argparse.Namespace):
    """Per-GPU worker — its own slice of the global experts, no process
    group; only rank 0 prints."""
    torch.cuda.set_device(local_rank)
    spec = dict(spec_from_args(args, num_gpus),
                seed=args.seed + local_rank, rank=local_rank)

    builder, case, prep = test_fp8_group_gemm(spec, rank=local_rank)

    if args.bench:
        if local_rank == 0:
            print()
        test_fp8_group_gemm_performance(
            builder, case, prep, warmup=args.warmup, iters=args.iters,
            rank=local_rank)

    if local_rank == 0:
        print(f"[{case['name']}] PASS\n")
        print("All tests passed!")


def main():
    parser = argparse.ArgumentParser(description="Test mega_kernel fp8 grouped GEMM vs DeepGEMM")
    parser.add_argument("-M", "--max-m", type=int, default=128, help="Number of tokens")
    parser.add_argument("--topk", type=int, default=6, help="Top-K expert selection")
    parser.add_argument("-K", type=int, default=7168, help="Hidden dimension (K)")
    parser.add_argument("-N", type=int, default=2048, help="Output dimension (N)")
    parser.add_argument("--WS", type=int, default=None,
                        help="Number of recv slabs (default: num_gpus)")
    parser.add_argument("--experts", type=int, default=384,
                        help="Total number of experts (divided across GPUs)")
    parser.add_argument("--BM", type=int, default=None,
                        help="Block size M for group GEMM (default: auto)")
    parser.add_argument("--group-n", type=int, default=128, help="FP8 quantization block size for N")
    parser.add_argument("--group-k", type=int, default=128, help="FP8 quantization block size for K")
    parser.add_argument("--dtype", default="bfloat16", help="Output data type",
                        choices=list(OUTPUT_DTYPE_MAP.keys()))
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=100, help="Bench iterations")
    parser.add_argument("--bench", "--perf", action="store_true",
                        help="Run performance benchmark")
    parser.add_argument("--ctas", type=int, default=2,
                        help="persistent CTAs per SM (plan-B: 2 = two 4-warp CTA pipelines/SM; 1 = grid=78 baseline)")
    parser.add_argument("--seed", type=int, default=3,
                        help="Base RNG seed (rank r uses seed + r)")
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs available")

    print(f"Launching {num_gpus} GPU worker(s)...")
    torch.multiprocessing.spawn(worker, args=(num_gpus, args), nprocs=num_gpus)


if __name__ == "__main__":
    main()
