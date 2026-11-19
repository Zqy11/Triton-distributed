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
"""GPU-side (triton) runtime of the megakernel: task decoding + scoreboard.

Semantics follow triton_dist/mega_triton_kernel/kernels/task_context.py, but
re-implemented on vanilla triton only:
    * NO triton_dist dependency — the missing GPU primitives (thread id,
      block barrier, acquire/release memory-ordering ld/st) are inlined as
      PTX via tl.inline_asm_elementwise (validated end-to-end by
      test/test_fp8_gemm.py).
    * NO _aggregate classes — vanilla triton's JIT dependency finder rejects
      class references inside jit code (RuntimeError: "Unsupported function
      referenced" on the class __init__). Everything is a plain @triton.jit
      function with explicit arguments:

    * FETCH_TASK    — decode one work-queue entry into a 7-tuple
    * tensor_ptr    — decode a (ptr_low, ptr_high) word pair into a typed pointer
    * wait_deps     — multi-warp acquire-load spin over the tile-ready scoreboard
    * release_tile  — release-store of a tile-ready signal
"""

import triton
import triton.language as tl

# ---------------- inline-PTX primitives (vanilla triton only) ----------------
# asm strings mirror triton_dist/language/extra/cuda/language_extra.py:
#   ld -> "ld.global{semantic}{scope}.b{bw}"    st -> "st.global{semantic}{scope}.b{bw}"


@triton.jit
def _ptx_tid():
    """Thread index within the CTA (threadIdx.x)."""
    return tl.inline_asm_elementwise(
        asm="mov.u32 $0, %tid.x;",
        constraints="=r",
        args=[],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _ptx_syncthreads():
    """Block-level barrier, equivalent to CUDA __syncthreads()."""
    tl.inline_asm_elementwise(
        asm="bar.sync 0;",
        constraints="=r",
        args=[],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ptx_ld(ptr):
    """Relaxed GPU-scope 32-bit load (ld.global.relaxed.gpu.b32)."""
    return tl.inline_asm_elementwise(
        asm="ld.global.relaxed.gpu.b32 $0, [$1];",
        constraints="=r,l",
        args=[ptr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ptx_ld_acquire(ptr):
    """Acquire 32-bit load with GPU scope (ld.global.acquire.gpu.b32)."""
    return tl.inline_asm_elementwise(
        asm="ld.global.acquire.gpu.b32 $0, [$1];",
        constraints="=r,l",
        args=[ptr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ptx_st_release(ptr, val):
    """Release 32-bit store with GPU scope (st.global.release.gpu.b32).

    The dummy `mov.u32 $0, 0` provides the required output operand for
    inline_asm_elementwise on a side-effect-only instruction.
    """
    tl.inline_asm_elementwise(
        asm="""
        st.global.release.gpu.b32 [$1], $2;
        mov.u32 $0, 0;
        """,
        constraints="=r,l,r",
        args=[ptr, val],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


# ---------------- work-queue decoding ----------------


@triton.jit
def FETCH_TASK(work_queues, idx, INT_PER_TASK: tl.constexpr, NUM_WORKERS: tl.constexpr):
    """Decode the wq entry of task `idx` bound to this worker into scalar fields.

    Layout (uint32 words, INT_PER_TASK words per (task, worker) entry):
        0: task_type   1: layer_id   2: task_id   3: tile_id_or_start
        4: depend_entry_start   5: depend_entry_end
        6: io tensor descriptors, INT_PER_TENSOR words per tensor:
           (ptr_low, ptr_high, shape[0], ..., shape[MAX_NUM_TENSOR_DIMS-1])

    Returns (task_type, layer_id, task_id, tile_id_or_start,
             depend_entry_start, depend_entry_end, io_tensors_ptr).
    """
    # wq column index: equals the physical SM id only when ctas_per_sm == 1
    worker_id = tl.program_id(axis=0)
    TASK_TYPE_OFFSET = 0
    LAYER_ID_OFFSET = 1
    TASK_ID_OFFSET = 2
    TILE_ID_OR_START_OFFSET = 3
    DEPEND_ENTRY_START_OFFSET = 4
    DEPEND_ENTRY_END_OFFSET = 5
    IO_TENSORS_OFFSET = 6
    offset = INT_PER_TASK * NUM_WORKERS
    task_type = tl.load(work_queues + idx * offset + worker_id * INT_PER_TASK + TASK_TYPE_OFFSET).to(tl.int32)
    layer_id = tl.load(work_queues + idx * offset + worker_id * INT_PER_TASK + LAYER_ID_OFFSET).to(tl.int32)
    task_id = tl.load(work_queues + idx * offset + worker_id * INT_PER_TASK + TASK_ID_OFFSET).to(tl.int32)
    tile_id_or_start = tl.load(work_queues + idx * offset + worker_id * INT_PER_TASK + TILE_ID_OR_START_OFFSET).to(tl.int32)
    depend_entry_start = tl.load(work_queues + idx * offset + worker_id * INT_PER_TASK + DEPEND_ENTRY_START_OFFSET).to(tl.int32)
    depend_entry_end = tl.load(work_queues + idx * offset + worker_id * INT_PER_TASK + DEPEND_ENTRY_END_OFFSET).to(tl.int32)
    io_tensors_ptr = work_queues + idx * offset + worker_id * INT_PER_TASK + IO_TENSORS_OFFSET

    return task_type, layer_id, task_id, tile_id_or_start, depend_entry_start, depend_entry_end, io_tensors_ptr


@triton.jit
def tensor_ptr(io_tensors_ptr, idx, INT_PER_TENSOR: tl.constexpr, dtype: tl.constexpr):
    """Decode the (ptr_low, ptr_high) word pair of io tensor `idx` into a typed pointer.

    The 8-byte uint64 load requires the word pair to be 8-byte aligned; the wq
    encoding guarantees it (even INT_PER_TENSOR / even INT_PER_TASK invariants,
    IO_TENSORS_OFFSET=6 words = 24 bytes).
    """
    base = io_tensors_ptr + idx * INT_PER_TENSOR
    buf_ptr = base.to(tl.pointer_type(tl.uint64))
    p = tl.load(buf_ptr)
    data_ptr = p.to(tl.pointer_type(dtype))
    data_ptr = tl.multiple_of(data_ptr, 16)
    return data_ptr


@triton.jit
def tensor_dim(io_tensors_ptr, idx, dim, INT_PER_TENSOR: tl.constexpr):
    """Read shape[dim] of io tensor `idx` from its wq descriptor (runtime value)."""
    base = io_tensors_ptr + idx * INT_PER_TENSOR
    return tl.load(base + 2 + dim).to(tl.int32)  # 2 ptr words precede the shape words


# ---------------- scoreboard (tile-ready signal table) ----------------


@triton.jit
def wait_deps(scoreboard_table, task_deps_ptr, depend_entry_start, depend_entry_end,
              INT_PER_DEPS: tl.constexpr, TILE_READY_SIGNAL: tl.constexpr,
              NUM_THREADS: tl.constexpr):
    """Block until every tile this task depends on is marked ready.

    Entry [t] of task_deps is a half-open interval [l, r) of scoreboard
    signals: warps cooperatively cover the entries (warp w takes entries
    w, w+NW, ...; NW = NUM_THREADS // 32) and the lanes of each warp
    acquire-load every WARP_SIZE-th signal of the interval, spinning until
    a value equals TILE_READY_SIGNAL. One trailing block-wide barrier makes
    the acquired visibility visible to all threads.
    """
    WARP_SIZE: tl.constexpr = 32
    thread_idx = _ptx_tid()
    entry_start = depend_entry_start
    entry_end = depend_entry_end

    lane_id = thread_idx % WARP_SIZE
    warp_id = thread_idx // WARP_SIZE
    num_warp_groups = NUM_THREADS // WARP_SIZE
    for t in range(entry_start + warp_id, entry_end, num_warp_groups):
        l = _ptx_ld(task_deps_ptr + t * INT_PER_DEPS + 0)
        r = _ptx_ld(task_deps_ptr + t * INT_PER_DEPS + 1)
        num_signals = r - l
        sb_wait_base_ptr = scoreboard_table + l
        for i in range(lane_id, num_signals, WARP_SIZE):
            while _ptx_ld_acquire(sb_wait_base_ptr + i) != TILE_READY_SIGNAL:
                pass

    _ptx_syncthreads()


@triton.jit
def release_tile(scoreboard_table, layer_id, task_id, tile_id,
                 MAX_TASK_ID: tl.constexpr, MAX_NUM_TILES_PER_OP: tl.constexpr,
                 TILE_READY_SIGNAL: tl.constexpr):
    """Mark `tile_id` of (layer_id, task_id) as ready (release-store, GPU scope).

    All threads first barrier-join (their ordinary stores must be visible),
    then exactly thread 0 does the release-store, then a last barrier avoids
    divergence for the rest of the kernel.
    """
    sb_layer_offset = layer_id * MAX_TASK_ID * MAX_NUM_TILES_PER_OP
    sb_set_base_ptr = scoreboard_table + sb_layer_offset + task_id * MAX_NUM_TILES_PER_OP
    _ptx_syncthreads()  # ensure that `store` on all threads is finished
    if _ptx_tid() == 0:
        _ptx_st_release(sb_set_base_ptr + tile_id, TILE_READY_SIGNAL)
    _ptx_syncthreads()  # avoid divergence
