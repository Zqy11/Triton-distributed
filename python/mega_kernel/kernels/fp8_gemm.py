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
"""FP8 grouped GEMM (gather-based, block-dispatch 2D layout) as megakernel tasks.

Sources (qy_dispatch_push branch, python/triton_dist/kernels/nvidia/mega_moe.py):
  * `_build_m_indices_2d_kernel` — copied verbatim; builds the gather tables.
  * `fp8_groupgemm_kernel_2d`    — ported to `fp8_groupgemm_task_compute` with
    megakernel adaptations:
      - tensors are decoded at runtime from the work-queue word encoding
        (tensor_ptr()); dims/strides/tiles are constexpr;
      - the 1-D program id is replaced by the task's tile_id;
        tile -> (pid_m, pid_n) is a plain div/mod decomposition (the GROUP_M
        L2 swizzle is left to the SM scheduler of the megakernel);
      - over-allocated padding tiles (host upper bound > device-side actual
        block count) early-exit after releasing their scoreboard slot;
      - scoreboard.release_tile is called on every exit path (framework
        convention: any consumer waiting on this tile is released).

phase-1 keeps the prep kernel OUTSIDE the megakernel (a host-side launch in
build/run); it is the phase-2 candidate for exercising the scoreboard path.
"""

from typing import Any, Dict

import torch
import triton
import triton.language as tl

from ..core.task_context import release_tile, tensor_ptr


def cdiv(a, b):
    return (a + b - 1) // b


# io_tensors index layout contract (must match tasks/fp8_gemm.py):
# io_tensors[0] (inputs):
#   0: input  (A)     fp8e4m3 [WS * MAX_M, K]
#   1: weight (B)     fp8e4m3 [E, N, K]  (local experts)
#   2: a_scales       fp32   [WS * MAX_M, K // GROUP_K]
#   3: b_scales       fp32   [E, N // GROUP_N, K // GROUP_K]
#   4: row_offsets    int32  [WS * MAX_M]
#   5: m_indices      int32  [max_total_blocks]
#   6: expert_ids     int32  [max_total_blocks]
#   7: counts_per_row int32  [max_total_blocks]
#   8: block_counter  int32  [1]  (actual block count on device)
# io_tensors[1] (outputs):
#   0: output (C)
# NOTE: must be tl.constexpr(...) instances — vanilla triton rejects plain-int
# globals referenced from inside @triton.jit functions.
IO_INPUT_START = tl.constexpr(0)
IO_WEIGHT = tl.constexpr(1)
IO_A_SCALES = tl.constexpr(2)
IO_B_SCALES = tl.constexpr(3)
IO_ROW_OFFSETS = tl.constexpr(4)
IO_M_INDICES = tl.constexpr(5)
IO_EXPERT_IDS = tl.constexpr(6)
IO_COUNTS_PER_ROW = tl.constexpr(7)
IO_BLOCK_COUNTER = tl.constexpr(8)
IO_OUTPUT = tl.constexpr(9)
NUM_IO_TENSORS = tl.constexpr(10)


@triton.jit
def _build_m_indices_2d_kernel(
    recv_splits,          # int32 [WS * EXPERTS_PER_RANK] — per-(rank, expert) counts
    row_offsets,          # int32 [WS*MAX_M] — output: actual row in 2D buffer per gathered token
    m_indices,            # int32 [max_blocks] — output: offset into row_offsets per GEMM block
    expert_ids,           # int32 [max_blocks] — output: expert id per block
    counts_per_row,       # int32 [max_blocks] — output: valid token count per block
    expert_recv_count,    # int32 [EXPERTS_PER_RANK] — output: total tokens per expert
    block_counter,        # int32 [1] — zero-init
    row_counter,          # int32 [1] — zero-init
    BLOCK_M: tl.constexpr,
    MAX_M: tl.constexpr,
    EXPERTS_PER_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    """Build gather-based index tables for 2D per-rank layout (copied verbatim).

    Merges all ranks' tokens for each expert into a single contiguous segment
    in row_offsets, so the GEMM kernel sees ~EXPERTS_PER_RANK blocks.

    Grid: (EXPERTS_PER_RANK,) — one CTA per local expert.
    """
    expert_id = tl.program_id(0)

    # Count total rows for this expert across all ranks
    total_rows = 0
    for r in range(WORLD_SIZE):
        count_r = tl.load(recv_splits + r * EXPERTS_PER_RANK + expert_id)
        total_rows += count_r
    num_blocks = tl.cdiv(total_rows, BLOCK_M)

    # Atomic allocate block range and row range
    block_off = tl.atomic_add(block_counter, num_blocks)
    row_off = tl.atomic_add(row_counter, total_rows)

    # Write row_offsets: gather all ranks' token rows into contiguous segment
    idx = row_off
    for r in range(WORLD_SIZE):
        count_r = tl.load(recv_splits + r * EXPERTS_PER_RANK + expert_id)
        if count_r > 0:
            prefix = 0
            for e_prev in range(expert_id):
                prefix += tl.load(recv_splits + r * EXPERTS_PER_RANK + e_prev)
            flat_start = r * MAX_M + prefix
            for j in range(count_r):
                tl.store(row_offsets + idx, flat_start + j)
                idx += 1

    # Write index tables
    tl.store(expert_recv_count + expert_id, total_rows)
    for b in range(num_blocks):
        tl.store(m_indices + block_off + b, row_off + b * BLOCK_M)
        tl.store(expert_ids + block_off + b, expert_id)
        remaining = total_rows - b * BLOCK_M
        tl.store(counts_per_row + block_off + b, tl.minimum(remaining, BLOCK_M))


def build_m_indices_tables(
    recv_splits: torch.Tensor,
    MAX_M: int,
    EXPERTS_PER_RANK: int,
    WS: int,
    BLOCK_M: int,
    device,
) -> Dict[str, Any]:
    """Allocate gather tables and run the prep kernel once.

    The returned state dict can be re-run via run_build_m_indices_kernel
    after recv_splits changed (call it from builder.run(rebuild_indices=True)).
    Note: recv_splits is moved to `device`/int32 here; if a copy is made the
    state keeps the copy — update routing through the tensor in the state.
    """
    WS_MAX_M = WS * MAX_M
    max_total_rows = WS_MAX_M
    max_total_blocks = cdiv(WS_MAX_M, BLOCK_M) + EXPERTS_PER_RANK

    recv_splits_dev = recv_splits.contiguous().to(device=device, dtype=torch.int32)

    state: Dict[str, Any] = dict(
        recv_splits=recv_splits_dev,
        row_offsets=torch.empty(max_total_rows, dtype=torch.int32, device=device),
        m_indices=torch.empty(max_total_blocks, dtype=torch.int32, device=device),
        expert_ids=torch.empty(max_total_blocks, dtype=torch.int32, device=device),
        counts_per_row=torch.empty(max_total_blocks, dtype=torch.int32, device=device),
        expert_recv_count=torch.empty(EXPERTS_PER_RANK, dtype=torch.int32, device=device),
        block_counter=torch.zeros(1, dtype=torch.int32, device=device),
        row_counter=torch.zeros(1, dtype=torch.int32, device=device),
        MAX_M=MAX_M,
        EXPERTS_PER_RANK=EXPERTS_PER_RANK,
        WS=WS,
        BLOCK_M=BLOCK_M,
        max_total_blocks=max_total_blocks,
        max_total_rows=max_total_rows,
    )
    run_build_m_indices_kernel(state)
    return state


def run_build_m_indices_kernel(state: Dict[str, Any]):
    """(Re)build the gather tables; zero the atomic counters first."""
    state["block_counter"].zero_()
    state["row_counter"].zero_()
    grid = (state["EXPERTS_PER_RANK"], )
    _build_m_indices_2d_kernel[grid](
        state["recv_splits"],
        state["row_offsets"],
        state["m_indices"],
        state["expert_ids"],
        state["counts_per_row"],
        state["expert_recv_count"],
        state["block_counter"],
        state["row_counter"],
        BLOCK_M=state["BLOCK_M"],
        MAX_M=state["MAX_M"],
        EXPERTS_PER_RANK=state["EXPERTS_PER_RANK"],
        WORLD_SIZE=state["WS"],
    )


@triton.jit
def fp8_groupgemm_task_compute(
    io_tensors_ptr,
    tile_id,
    layer_id,
    task_id,
    scoreboard_table,
    # wq / scoreboard layout (constexpr, provided by the generated MEGA_KERNEL)
    INT_PER_TENSOR: tl.constexpr,
    MAX_TASK_ID: tl.constexpr,
    MAX_NUM_TILES_PER_OP: tl.constexpr,
    TILE_READY_SIGNAL: tl.constexpr,
    # problem geometry (constexpr, baked at codegen time)
    N: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    GROUP_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    WEIGHT_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    A_STRIDE_M: tl.constexpr,
    A_STRIDE_K: tl.constexpr,
    A_S_STRIDE_M: tl.constexpr,
    A_S_STRIDE_K: tl.constexpr,
    B_STRIDE_E: tl.constexpr,
    B_STRIDE_N: tl.constexpr,
    B_STRIDE_K: tl.constexpr,
    B_S_STRIDE_E: tl.constexpr,
    B_S_STRIDE_N: tl.constexpr,
    B_S_STRIDE_K: tl.constexpr,
    C_STRIDE_M: tl.constexpr,
    C_STRIDE_N: tl.constexpr,
    SWAP_AB: tl.constexpr = False,
    TILES_PER_TASK: tl.constexpr = 1,
):
    """2D FP8 group GEMM with gather — merges all ranks' tokens per expert.

    Each task owns TILES_PER_TASK consecutive row-blocks of the padded task
    bound (tile_id is chunk-space). Every tile loads
    row_offsets[m_indices[pid_m] : +BLOCK_M] to get the actual row indices
    in A (non-contiguous across ranks), then computes
    A[gathered rows] @ B[expert_id]^T -> C.

    swap_ab (as in sglang's fused_moe_kernel): swaps the dot operands so
    BLOCK_N rides the MMA M-dim, which helps small BLOCK_M tiles on SM90.
    """
    A = tensor_ptr(io_tensors_ptr, IO_INPUT_START, INT_PER_TENSOR, INPUT_DTYPE)
    B = tensor_ptr(io_tensors_ptr, IO_WEIGHT, INT_PER_TENSOR, WEIGHT_DTYPE)
    C = tensor_ptr(io_tensors_ptr, IO_OUTPUT, INT_PER_TENSOR, OUT_DTYPE)
    A_scales = tensor_ptr(io_tensors_ptr, IO_A_SCALES, INT_PER_TENSOR, tl.float32)
    B_scales = tensor_ptr(io_tensors_ptr, IO_B_SCALES, INT_PER_TENSOR, tl.float32)
    row_offsets = tensor_ptr(io_tensors_ptr, IO_ROW_OFFSETS, INT_PER_TENSOR, tl.int32)
    m_indices = tensor_ptr(io_tensors_ptr, IO_M_INDICES, INT_PER_TENSOR, tl.int32)
    expert_ids = tensor_ptr(io_tensors_ptr, IO_EXPERT_IDS, INT_PER_TENSOR, tl.int32)
    counts_per_row = tensor_ptr(io_tensors_ptr, IO_COUNTS_PER_ROW, INT_PER_TENSOR, tl.int32)
    total_blocks_ptr = tensor_ptr(io_tensors_ptr, IO_BLOCK_COUNTER, INT_PER_TENSOR, tl.int32)

    num_block_n = tl.cdiv(N, BLOCK_N)
    chunk_id = tile_id // num_block_n
    pid_n = tile_id % num_block_n
    pid_m_base = chunk_id * TILES_PER_TASK

    # Load actual block count from device memory — avoids DtoH sync.
    # Real blocks are packed at the table prefix [0, total_blocks), so this
    # chunk's active range is exactly its prefix overlap; fully-dark chunks
    # (the over-provisioned tail) run zero iterations and still signal done.
    total_blocks = tl.load(total_blocks_ptr)
    n_active = tl.maximum(0, tl.minimum(TILES_PER_TASK, total_blocks - pid_m_base))

    for i in range(n_active):
        pid_m = pid_m_base + i

        row_ptr_base = tl.load(m_indices + pid_m)
        expert_id = tl.load(expert_ids + pid_m)
        remaining = tl.load(counts_per_row + pid_m)

        offs_m = tl.arange(0, BLOCK_M)
        token_mask = offs_m < remaining

        # Gather: load actual row indices from row_offsets table
        offs_token = tl.load(row_offsets + row_ptr_base + offs_m, mask=token_mask, other=0)

        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = A + offs_token[:, None] * A_STRIDE_M + offs_k[None, :] * A_STRIDE_K

        offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
        b_ptrs = B + expert_id.to(tl.int64) * B_STRIDE_E + offs_k[:, None] * B_STRIDE_K + offs_bn[None, :] * B_STRIDE_N

        As_ptrs = A_scales + offs_token * A_S_STRIDE_M

        offs_bsn = pid_n * BLOCK_N // GROUP_N
        Bs_ptrs = B_scales + expert_id.to(tl.int64) * B_S_STRIDE_E + offs_bsn * B_S_STRIDE_N

        n_tiles_k_per_group_k = GROUP_K // BLOCK_K

        if SWAP_AB:
            accumulator = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        else:
            accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b = tl.load(b_ptrs)

            a_s = tl.load(As_ptrs, mask=token_mask, other=0.0)
            b_s = tl.load(Bs_ptrs)

            scale_step_k = tl.where((k + 1) % n_tiles_k_per_group_k == 0, 1, 0)
            if SWAP_AB:
                # Operands swapped; scales follow: b_s (scalar) broadcast over rows, a_s over cols
                accumulator += tl.dot(tl.trans(b, (1, 0)), tl.trans(a, (1, 0))) * (b_s * a_s[None, :])
            else:
                accumulator += tl.dot(a, b) * (a_s[:, None] * b_s)

            a_ptrs += BLOCK_K * A_STRIDE_K
            b_ptrs += BLOCK_K * B_STRIDE_K
            As_ptrs += scale_step_k * A_S_STRIDE_K
            Bs_ptrs += scale_step_k * B_S_STRIDE_K

        if SWAP_AB:
            accumulator = tl.trans(accumulator, (1, 0))

        accumulator = accumulator.to(OUT_DTYPE)

        offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        c_ptrs = C + offs_token[:, None] * C_STRIDE_M + offs_cn[None, :] * C_STRIDE_N
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.store(c_ptrs, accumulator, mask=c_mask)

    # notify consumers that this chunk's output tiles are ready (chunk-grained)
    release_tile(scoreboard_table, layer_id, task_id, tile_id,
                 MAX_TASK_ID, MAX_NUM_TILES_PER_OP, TILE_READY_SIGNAL)
