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
"""fp8 grouped GEMM task layer: config, task dataclass, tile split, codegen.

Follows the mega_triton_kernel "tasks" pattern (compare tasks/norm.py):
    * Fp8GroupGemm2dConfig — kernel config, baked as constexpr at codegen time
    * Fp8GroupGemmTask     — one chunk (TILES_PER_TASK row-blocks) of the op
    * build_fp8_gemm_tasks — task split (host-known bound, chunked)
    * codegen_fp8_group_gemm — emit the call string for the megakernel branch

No registry: builder.py binds codegen funcs explicitly.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch

from ..core.task_base import ConfigBase, TaskBase, TaskDependency

TORCH_TO_TRITON_DTYPE_STR = {
    torch.float8_e4m3fn: "tl.float8e4nv",
    torch.bfloat16: "tl.bfloat16",
    torch.float16: "tl.float16",
    torch.float32: "tl.float32",
    torch.int32: "tl.int32",
}


def cdiv(a, b):
    return (a + b - 1) // b


@dataclass
class Fp8GroupGemm2dConfig(ConfigBase):
    BLOCK_M: int = 64
    BLOCK_N: int = 128
    BLOCK_K: int = 128
    GROUP_N: int = 128
    GROUP_K: int = 128
    INPUT_DTYPE: str = "tl.float8e4nv"
    WEIGHT_DTYPE: str = "tl.float8e4nv"
    OUT_DTYPE: str = "tl.bfloat16"
    SWAP_AB: bool = False
    TILES_PER_TASK: int = 8


@dataclass
class Fp8GroupGemmTask(TaskBase):
    config: Fp8GroupGemm2dConfig

    def extra_params_to_tuple(self):
        # N/K/E/strides/tile sizes are consumed at codegen time as constexpr.
        return ()


def codegen_fp8_group_gemm(task: Fp8GroupGemmTask) -> str:
    """Emit the megakernel dispatch call with all compile-time scalars baked.

    Strides/dims come from the io tensors bound at build time (they are
    required to be contiguous then). The io tensor index order must match
    kernels/fp8_gemm.py.
    """
    input, weight, a_scales, b_scales = task.io_tensors[0][0:4]
    output = task.io_tensors[1][0]
    E, N, K = weight.shape
    cfg = task.config
    code = f"""fp8_groupgemm_task_compute(
    io_tensors_ptr, tile_id_or_start, layer_id, task_id, scoreboard_ptr,
    INT_PER_TENSOR=INT_PER_TENSOR,
    MAX_TASK_ID=MAX_TASK_ID, MAX_NUM_TILES_PER_OP=MAX_NUM_TILES_PER_OP,
    TILE_READY_SIGNAL=TILE_READY_SIGNAL,
    N={N}, K={K}, E={E},
    GROUP_N={cfg.GROUP_N}, GROUP_K={cfg.GROUP_K},
    BLOCK_M={cfg.BLOCK_M}, BLOCK_N={cfg.BLOCK_N}, BLOCK_K={cfg.BLOCK_K},
    INPUT_DTYPE={cfg.INPUT_DTYPE}, WEIGHT_DTYPE={cfg.WEIGHT_DTYPE}, OUT_DTYPE={cfg.OUT_DTYPE},
    A_STRIDE_M={input.stride(0)}, A_STRIDE_K={input.stride(1)},
    A_S_STRIDE_M={a_scales.stride(0)}, A_S_STRIDE_K={a_scales.stride(1)},
    B_STRIDE_E={weight.stride(0)}, B_STRIDE_N={weight.stride(1)}, B_STRIDE_K={weight.stride(2)},
    B_S_STRIDE_E={b_scales.stride(0)}, B_S_STRIDE_N={b_scales.stride(1)}, B_S_STRIDE_K={b_scales.stride(2)},
    C_STRIDE_M={output.stride(0)}, C_STRIDE_N={output.stride(1)},
    SWAP_AB={cfg.SWAP_AB},
    TILES_PER_TASK={cfg.TILES_PER_TASK},
)"""
    return code


def build_fp8_gemm_tasks(layer_id: int, task_id: int, io_tensors: List[List[torch.Tensor]],
                         config: Fp8GroupGemm2dConfig,
                         dependency: Optional[List[TaskDependency]] = None) -> List[Fp8GroupGemmTask]:
    """Tile split of the fp8_group_gemm_2d host bound, chunked.

    max_total_blocks = cdiv(WS*MAX_M, BLOCK_M) + E is a host-known upper
    bound; each task owns TILES_PER_TASK consecutive row-blocks of it, so
    the task count drops by the chunk factor. The device-side actual count
    lands in `block_counter` (packed prefix); rows beyond it are skipped
    inside the task (same no-DtoH-sync trick as the original).
    """
    input = io_tensors[0][0]
    weight = io_tensors[0][1]
    WS_MAX_M, K = input.shape
    E, N, _ = weight.shape
    assert config.GROUP_K % config.BLOCK_K == 0, "GROUP_K must be a multiple of BLOCK_K"

    max_total_blocks = cdiv(WS_MAX_M, config.BLOCK_M) + E
    num_block_n = cdiv(N, config.BLOCK_N)
    # chunk row-blocks per task: task count shrinks by the chunk factor while
    # the dark tail is skipped inside the task (monotone prefix packing)
    num_row_chunks = cdiv(max_total_blocks, config.TILES_PER_TASK)
    num_tiles = num_row_chunks * num_block_n

    tasks = []
    dep = [] if dependency is None else dependency
    for i in range(num_tiles):
        tasks.append(
            Fp8GroupGemmTask(
                layer_id=layer_id,
                task_id=task_id,
                tile_id_or_start=i,
                num_tiles=num_tiles,
                config=config,
                dependency=dep,
                io_tensors=io_tensors,
                extra_params={},
            ))
    return tasks
