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
"""Megakernel source generation.

Simplified from triton_dist/mega_triton_kernel/core/code_generator.py:
no registry (codegen functions are passed in a dict), no profiler injection,
no runtime scheduler / task prefetch variants.

The generated single-file source contains:
    * FETCH_TASK      — decode one work-queue entry into scalar fields + io ptr
    * MEGA_KERNEL     — persistent kernel: fetch -> wait_deps -> dispatch -> next
Both are compiled via vanilla @triton.jit (no triton_dist dependency; missing primitives are inline PTX in mega_kernel.core.task_context); dispatch branches are generated from the
task list with a two-level switch (task_type -> (layer_id, task_id)). Tasks
split from one build_* call share the same branch (tile difference is just
tile_id_or_start).
"""

from typing import Callable, Dict, List, Tuple, Type
import textwrap


def make_mega_kernel_src(tasks_dispatch_code: str, task_types_and_str: Dict[int, str]) -> str:
    src = f"""
import triton
import triton.language as tl

from mega_kernel.kernels import *  # noqa: F401,F403
from mega_kernel.core.task_context import FETCH_TASK, wait_deps


@triton.jit
def MEGA_KERNEL(
    work_queues,  # [num_tasks, NUM_WORKERS, INT_PER_TASK] uint32
    num_tasks_per_wq,  # [NUM_WORKERS] int32, tasks statically bound to this worker (wq column)
    scoreboard_ptr,  # [max_layer+1, MAX_TASK_ID+1, MAX_NUM_TILES_PER_OP] int32
    task_deps_ptr,  # [num_entries, INT_PER_DEPS] int32
    INT_PER_DEPS: tl.constexpr,
    INT_PER_TASK: tl.constexpr,
    MAX_TASK_ID: tl.constexpr,
    MAX_NUM_TILES_PER_OP: tl.constexpr,
    MAX_NUM_TENSOR_DIMS: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    NUM_WARPS: tl.constexpr,
):
    WARP_SIZE: tl.constexpr = 32
    NUM_THREADS: tl.constexpr = NUM_WARPS * WARP_SIZE
    INT_PER_TENSOR: tl.constexpr = MAX_NUM_TENSOR_DIMS + 2
    TILE_READY_SIGNAL: tl.constexpr = 1

    # worker_id indexes the wq columns (NUM_WORKERS = num_sms * ctas_per_sm);
    # it equals the physical SM id only when ctas_per_sm == 1.
    worker_id = tl.program_id(axis=0)

    num_tasks = tl.load(num_tasks_per_wq + worker_id)
    cur_task_idx = 0

    # early exit: no task bound to this worker
    if cur_task_idx >= num_tasks:
        return

    (cur_task_type, cur_layer_id, cur_task_id, cur_tile_id,
     cur_dep_start, cur_dep_end, cur_io_ptrs) = FETCH_TASK(work_queues, cur_task_idx,
                                                           INT_PER_TASK, NUM_WORKERS)

    while cur_task_idx < num_tasks:

        wait_deps(scoreboard_ptr, task_deps_ptr, cur_dep_start, cur_dep_end,
                  INT_PER_DEPS, TILE_READY_SIGNAL, NUM_THREADS)

        #### run task ####
        # expose the decoded fields as plain locals for the generated dispatch code
        task_type = cur_task_type
        layer_id = cur_layer_id
        task_id = cur_task_id
        tile_id_or_start = cur_tile_id
        io_tensors_ptr = cur_io_ptrs
{textwrap.indent(tasks_dispatch_code.strip(), '        ')}

        # next task
        cur_task_idx = cur_task_idx + 1
        if cur_task_idx < num_tasks:
            (cur_task_type, cur_layer_id, cur_task_id, cur_tile_id,
             cur_dep_start, cur_dep_end, cur_io_ptrs) = FETCH_TASK(work_queues, cur_task_idx,
                                                                   INT_PER_TASK, NUM_WORKERS)
"""
    return src


class CodeGenerator:

    def __init__(self):
        self._task_types_and_str: Dict[int, str] = {}

    def generate_dispatch_code(self, tasks: List, codegen_funcs: Dict[Type, Callable]) -> str:
        """Two-level dispatch: `if task_type == k:` / `if layer_id==l and task_id==t:`.

        Tasks from the same build_* call share (task_type, layer_id, task_id) and
        only differ in tile_id_or_start, so they collapse into a single branch.
        """
        # task_type -> {(layer_id, task_id): code}
        type_to_key_code: Dict[int, Dict[Tuple[int, int], str]] = {}
        for task in tasks:
            task_cls = type(task)
            task_type = task_cls.get_task_type_id()
            codegen = codegen_funcs.get(task_cls)
            if codegen is None:
                raise ValueError(f"no codegen function bound for task class {task_cls.__name__}")
            code = codegen(task).strip()
            self._task_types_and_str[task_type] = task_cls.__name__
            type_to_key_code.setdefault(task_type, {})
            # dedup: same (layer, task id) means the same build call -> identical code
            type_to_key_code[task_type].setdefault((task.layer_id, task.task_id), code)

        dispatch_code = ""
        is_first_type = True
        for task_type in sorted(type_to_key_code.keys()):
            key_to_code = type_to_key_code[task_type]
            type_name = self._task_types_and_str[task_type]

            inner = ""
            is_first_task = True
            for (layer_id, task_id), code in key_to_code.items():
                cond = (f"{('if' if is_first_task else 'elif')} layer_id == {layer_id} "
                        f"and task_id == {task_id}:")
                inner += cond + "\n" + textwrap.indent(code, "    ") + "\n"
                is_first_task = False

            dispatch_code += (f"{('if' if is_first_type else 'elif')} task_type == {task_type}: # {type_name}\n"
                              + textwrap.indent(inner.strip(), "    ") + "\n")
            is_first_type = False
        return dispatch_code

    def generate_code(self, tasks: List, codegen_funcs: Dict[Type, Callable]):
        """Returns (megakernel source, {task_type: class name})."""
        self._task_types_and_str.clear()
        tasks_dispatch_code = self.generate_dispatch_code(tasks, codegen_funcs)
        return (make_mega_kernel_src(tasks_dispatch_code, dict(self._task_types_and_str)),
                dict(self._task_types_and_str))
