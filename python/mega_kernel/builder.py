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
"""User-facing builder: build -> compile -> run.

Phase-1 scope: one fp8 grouped gemm (block-dispatch 2d layout). Multiple
build calls would also work — each becomes its own dispatch branch with a
unique (layer_id, task_id).

Usage:
    builder = MegaKernelBuilder(num_warps=4)
    output = builder.build_fp8_group_gemm(input, weight, a_scales, b_scales,
                                          recv_splits, WS=1, ...)
    builder.compile()
    builder.run()                       # rebuilds gather tables + one persistent launch
    builder.run(rebuild_indices=False)  # reuse tables, pure megakernel launch

The work queue holds raw io tensor pointers, so data tensors may be updated
in place between runs without recompiling (shapes must not change).
"""

import importlib.util
import os
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional

import torch

from .core.code_generator import CodeGenerator
from .core.scheduler import enque_tasks
from .core.task_base import TaskIDManager


def _pick_block_m(avg_tokens_per_expert: float) -> int:
    """Pick the GEMM tile M from the expected token count per expert.

    Small per-expert workloads want small tiles (less padding waste);
    small tiles then get swap_ab to restore MMA granularity on SM90.
    """
    if avg_tokens_per_expert < 16:
        return 16
    if avg_tokens_per_expert < 64:
        return 32
    return 64


def _should_enable_swap_ab(BLOCK_M: int, BLOCK_N: int) -> bool:
    # swap_ab benefits SM90 GPUs (H100/H20/... for BLOCK_M < 64)
    if BLOCK_M >= 64 or BLOCK_N < 64:
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
    except Exception:  # no CUDA device visible
        return False
    return (major, minor) == (9, 0)


class MegaKernelBuilder:

    def __init__(self, num_warps: int = 4, ctas_per_sm: int = 2):
        TaskIDManager.reset_all_ids()
        self.num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
        self.num_warps = num_warps
        # Plan B: num_workers persistent CTAs (wq columns) = num_sms * ctas_per_sm.
        # ctas_per_sm=2 launches 2 CTA pipelines per SM (the 2d-kernel shape);
        # requires regs/smem headroom and, for kernels with inter-task deps,
        # all workers co-resident (a producer must never sit in a pending CTA
        # while a resident consumer spins on it).
        self.ctas_per_sm = ctas_per_sm
        self.num_workers = self.num_sms * ctas_per_sm
        self.max_tensor_dim = 4

        self.tasks: List[Any] = []
        # no registry: codegen funcs are bound lazily by each build_*() method,
        # so the framework stays importable without any concrete task impl.
        self._codegen_funcs: Dict[type, Callable] = {}
        self._code_generator = CodeGenerator()

        self.max_num_tiles_per_op = 1
        self.max_layer_id = 0
        self.max_task_id = 0

        self.wq_tensor: Optional[torch.Tensor] = None  # [num_tasks, num_workers, INT_PER_TASK]
        self.num_tasks_tensor: Optional[torch.Tensor] = None  # [num_workers]
        self.scoreboard: Optional[torch.Tensor] = None
        self.task_deps_tensor: Optional[torch.Tensor] = None
        self._gen_kernel = None
        self._gen_module_path: Optional[str] = None
        self.task_types_to_str: Optional[Dict[int, str]] = None
        # gather-table state for run(rebuild_indices=True)
        self._prep_states: List[Dict[str, Any]] = []

    # ---------------- static validation helpers ----------------

    @staticmethod
    def _check_contiguous(tensors):
        if not isinstance(tensors, (tuple, list)):
            tensors = [tensors]
        for t in tensors:
            assert t.is_contiguous(), f"tensor with shape {tuple(t.shape)} is not contiguous"

    @staticmethod
    def _check_alignment(tensors):
        if not isinstance(tensors, (tuple, list)):
            tensors = [tensors]
        for t in tensors:
            assert t.data_ptr() % 16 == 0, f"data_ptr = {t.data_ptr()} not 16B aligned"

    def _update_tasks(self, tasks: List[Any]):
        self.tasks += tasks
        for task in tasks:
            self.max_num_tiles_per_op = max(self.max_num_tiles_per_op, task.num_tiles)
            self.max_layer_id = max(task.layer_id, self.max_layer_id)
            self.max_task_id = max(task.task_id, self.max_task_id)

    # ---------------- build ----------------

    def build_fp8_group_gemm(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        a_scales: torch.Tensor,
        b_scales: torch.Tensor,
        recv_splits: torch.Tensor,
        output: Optional[torch.Tensor] = None,
        WS: int = 1,
        group_n: int = 128,
        group_k: int = 128,
        BLOCK_M: Optional[int] = None,
        num_tokens_per_rank: Optional[int] = None,
        TOPK: Optional[int] = None,
        output_dtype: torch.dtype = torch.bfloat16,
        swap_ab: Optional[bool] = None,
        tiles_per_task: int = 8,
        layer_id: int = 0,
    ) -> torch.Tensor:
        """Add one fp8 grouped GEMM (block-dispatch 2d layout) to the megakernel.

        Mirrors fp8_group_gemm_2d (qy_dispatch_push mega_moe.py) preconditions:
            input:      fp8e4m3 [WS*MAX_M, K]     per-rank dispatch layout
            weight:     fp8e4m3 [E, N, K]         local experts
            a_scales:   fp32     [WS*MAX_M, K//group_k]
            b_scales:   fp32     [E, N//group_n, K//group_k]
            recv_splits:int32/64 [WS*E]           per-(rank, expert) row counts
        """
        # lazy imports: keep the framework importable without task impls
        from .kernels.fp8_gemm import build_m_indices_tables
        from .tasks.fp8_gemm import (
            TORCH_TO_TRITON_DTYPE_STR,
            Fp8GroupGemm2dConfig,
            Fp8GroupGemmTask,
            build_fp8_gemm_tasks,
            codegen_fp8_group_gemm,
        )

        assert self._gen_kernel is None, "already compiled; call reset() to rebuild"
        assert torch.cuda.is_available(), "mega_kernel requires CUDA"
        assert output_dtype in TORCH_TO_TRITON_DTYPE_STR, f"unsupported output dtype {output_dtype}"

        # ---- shape / dtype validation ----
        assert input.dim() == 2, f"input must be 2D [WS*MAX_M, K], got {tuple(input.shape)}"
        assert input.dtype == torch.float8_e4m3fn, f"input dtype {input.dtype} != float8_e4m3fn"
        WS_MAX_M, K = input.shape
        assert WS_MAX_M % WS == 0, f"input rows {WS_MAX_M} not divisible by WS={WS}"
        MAX_M = WS_MAX_M // WS

        assert weight.dim() == 3, f"weight must be 3D [E, N, K], got {tuple(weight.shape)}"
        assert weight.dtype == torch.float8_e4m3fn, f"weight dtype {weight.dtype} != float8_e4m3fn"
        E, N, K_w = weight.shape
        assert K_w == K, f"weight K={K_w} != input K={K}"

        assert K % group_k == 0, f"K={K} not divisible by group_k={group_k}"
        assert N % group_n == 0, f"N={N} not divisible by group_n={group_n}"

        assert a_scales.dim() == 2 and a_scales.dtype == torch.float32, \
            f"a_scales must be fp32 2D, got {a_scales.dtype} {tuple(a_scales.shape)}"
        assert tuple(a_scales.shape) == (WS_MAX_M, K // group_k), \
            f"a_scales shape {tuple(a_scales.shape)} != {(WS_MAX_M, K // group_k)}"
        assert b_scales.dim() == 3 and b_scales.dtype == torch.float32, \
            f"b_scales must be fp32 3D, got {b_scales.dtype} {tuple(b_scales.shape)}"
        expected_bs = (E, N // group_n, K // group_k)
        assert tuple(b_scales.shape) == expected_bs, \
            f"b_scales shape {tuple(b_scales.shape)} != {expected_bs}"

        assert recv_splits.dim() == 1, "recv_splits must be 1D"
        assert recv_splits.numel() == WS * E, \
            f"recv_splits numel {recv_splits.numel()} != WS*E = {WS * E}"
        assert recv_splits.dtype in (torch.int32, torch.int64), \
            f"recv_splits dtype {recv_splits.dtype} must be int32/int64"

        check_tensors = [output] if output is not None else []
        self._check_contiguous([input, weight, a_scales, b_scales, recv_splits] + check_tensors)
        self._check_alignment([input, weight, a_scales, b_scales] + check_tensors)
        if output is not None:
            assert tuple(output.shape) == (WS_MAX_M, N) and output.dtype == output_dtype, \
                f"output mismatch: {tuple(output.shape)} {output.dtype} != {(WS_MAX_M, N)} {output_dtype}"

        # per-rank row budget: the gather maps (rank, expert) counts inside
        # rank r's MAX_M-row slab, so the per-rank sum must fit in MAX_M
        splits_cpu = recv_splits.detach().to("cpu", torch.int64).tolist()
        for r in range(WS):
            rank_rows = sum(splits_cpu[r * E:(r + 1) * E])
            assert rank_rows <= MAX_M, \
                f"rank {r}: recv rows {rank_rows} exceed per-rank capacity MAX_M={MAX_M}"

        # ---- tile config ----
        if BLOCK_M is None:
            if num_tokens_per_rank is not None and TOPK is not None:
                BLOCK_M = _pick_block_m(num_tokens_per_rank * TOPK / E)
            else:
                BLOCK_M = 64
        BLOCK_N = 128
        BLOCK_K = group_k
        if swap_ab is None:
            swap_ab = _should_enable_swap_ab(BLOCK_M, BLOCK_N)

        # ---- gather tables (prep kernel outside the megakernel, phase-1) ----
        prep = build_m_indices_tables(recv_splits, MAX_M, E, WS, BLOCK_M, input.device)

        if output is None:
            output = torch.empty((WS_MAX_M, N), dtype=output_dtype, device=input.device)

        config = Fp8GroupGemm2dConfig(
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            GROUP_N=group_n,
            GROUP_K=group_k,
            INPUT_DTYPE=TORCH_TO_TRITON_DTYPE_STR[torch.float8_e4m3fn],
            WEIGHT_DTYPE=TORCH_TO_TRITON_DTYPE_STR[torch.float8_e4m3fn],
            OUT_DTYPE=TORCH_TO_TRITON_DTYPE_STR[output_dtype],
            SWAP_AB=swap_ab,
            TILES_PER_TASK=tiles_per_task,
        )

        # io tensor order must match kernels/fp8_gemm.py IO_* constants
        task_id = TaskIDManager.get_task_id(layer_id)
        io_tensors = [
            [input, weight, a_scales, b_scales,
             prep["row_offsets"], prep["m_indices"], prep["expert_ids"],
             prep["counts_per_row"], prep["block_counter"]],
            [output],
        ]
        tasks = build_fp8_gemm_tasks(layer_id, task_id, io_tensors, config)
        self._update_tasks(tasks)
        self._codegen_funcs.setdefault(Fp8GroupGemmTask, codegen_fp8_group_gemm)
        self._prep_states.append(prep)
        return output

    # ---------------- compile ----------------

    def _ensure_import_path(self):
        # the generated module imports mega_kernel (and triton).
        # Append-only: inserting at the front would let this repo's vendored
        # `python/triton` shadow the installed site-packages triton, whose
        # backend entry-point discovery then breaks (triton.backends.amd
        # missing). mega_kernel depends on vanilla triton only.
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if pkg_root not in sys.path:
            sys.path.append(pkg_root)

    def compile(self) -> str:
        """Schedule tasks, generate the megakernel source, import & JIT it.

        Returns the generated source file path (useful for debugging).
        """
        assert len(self.tasks) > 0, "call build_fp8_group_gemm() before compile()"
        self.wq_tensor, self.num_tasks_tensor, self.scoreboard, self.task_deps_tensor = enque_tasks(
            self.num_workers, self.tasks)

        src, self.task_types_to_str = self._code_generator.generate_code(self.tasks, self._codegen_funcs)
        self._ensure_import_path()
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w") as tmp:
            tmp.write(src)
            self._gen_module_path = tmp.name
        module_name = os.path.basename(self._gen_module_path)[:-3]
        spec = importlib.util.spec_from_file_location(module_name, self._gen_module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._gen_kernel = module.MEGA_KERNEL
        return self._gen_module_path

    # ---------------- run ----------------

    def run(self, rebuild_indices: bool = True):
        """Launch the (already compiled) persistent megakernel on all worker CTAs
        (num_sms * ctas_per_sm persistent CTAs; 2 per SM when ctas_per_sm=2).

        rebuild_indices=True re-runs the gather-table prep kernel first —
        use it after updating routing (state["recv_splits"]) in place.
        """
        assert self._gen_kernel is not None, "call compile() before run()"
        if rebuild_indices:
            from .kernels.fp8_gemm import run_build_m_indices_kernel
            for prep in self._prep_states:
                run_build_m_indices_kernel(prep)
        grid = (self.num_workers, )
        self._gen_kernel[grid](
            self.wq_tensor,
            self.num_tasks_tensor,
            self.scoreboard,
            self.task_deps_tensor,
            INT_PER_DEPS=self.task_deps_tensor.shape[1],
            INT_PER_TASK=self.wq_tensor.shape[2],
            MAX_TASK_ID=self.scoreboard.shape[1],
            MAX_NUM_TILES_PER_OP=self.scoreboard.shape[2],
            MAX_NUM_TENSOR_DIMS=self.max_tensor_dim,
            NUM_WORKERS=self.num_workers,
            NUM_WARPS=self.num_warps,
            num_warps=self.num_warps,
        )
        # reset tile-ready signals so the kernel is re-launchable
        self.scoreboard.zero_()

    def reset(self):
        TaskIDManager.reset_all_ids()
        self.tasks = []
        self._prep_states = []
        self.wq_tensor = None
        self.num_tasks_tensor = None
        self.scoreboard = None
        self.task_deps_tensor = None
        self._gen_kernel = None
        self._gen_module_path = None
        self.task_types_to_str = None
        self.max_num_tiles_per_op = 1
        self.max_layer_id = 0
        self.max_task_id = 0
