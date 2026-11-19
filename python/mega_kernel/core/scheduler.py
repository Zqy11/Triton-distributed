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
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH
# THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
################################################################################
"""SM-level work-queue scheduling and device tensor encoding.

Trimmed from triton_dist/mega_triton_kernel/core/scheduler.py:
round-robin static binding + task serialization only. Dropped: zig_zag,
task_dependency_opt (intra-sm redundant dep elimination) and the runtime
(dynamically fetched) scheduling mode.

The produced tensors are the full runtime state of the megakernel:
    * wq_tensor        [num_tasks, NUM_WORKERS, INT_PER_TASK] uint32 (task entries)
    * num_tasks_tensor [NUM_WORKERS] int32 (tasks bound per worker)
    * scoreboard       [max_layer+1, MAX_TASK_ID+1, MAX_NUM_TILES_PER_OP] int32
    * task_deps_tensor [num_entries, 2] int32 (scoreboard offset intervals)
"""

from typing import List

import torch


def work_queue_list_to_device_tensor(sm_wq_list):
    num_tasks_per_sm = [len(q) for q in sm_wq_list]
    max_num_tasks = max(num_tasks_per_sm)
    padding = -1
    max_tuple_len = 0
    all_task_deps = []

    max_num_tiles_per_op = 1
    max_layer_id = 1
    max_task_id = 1

    # task encoding: replace each task object with its int-tuple entry and
    # register its dependency intervals into the flat task_deps table.
    for i in range(len(sm_wq_list)):
        for j in range(len(sm_wq_list[i])):
            task = sm_wq_list[i][j]
            deps_l = len(all_task_deps)
            if isinstance(task.dependency, (tuple, list)):
                valid_deps = [d for d in task.dependency
                              if d is not None and d.layer_id >= 0 and d.end_tiles > d.start_tiles]
                deps_r = deps_l + len(valid_deps)
                all_task_deps += valid_deps
            else:
                valid_deps = [] if task.dependency is None else [task.dependency]
                deps_r = deps_l + len(valid_deps)
                all_task_deps += valid_deps

            max_num_tiles_per_op = max(max_num_tiles_per_op, task.num_tiles)
            max_layer_id = max(task.layer_id, max_layer_id)
            max_task_id = max(task.task_id, max_task_id)

            sm_wq_list[i][j] = task.encoding_with_deps(deps_l, deps_r)

    scoreboard = torch.zeros((max_layer_id + 1, max_task_id + 1, max_num_tiles_per_op), dtype=torch.int32,
                             device=torch.cuda.current_device())
    task_deps_entrys = []
    for dep in all_task_deps:
        sb_offset_base = dep.layer_id * scoreboard.stride(0) + dep.task_id * scoreboard.stride(1)
        sb_start = sb_offset_base + dep.start_tiles
        sb_end = sb_offset_base + dep.end_tiles
        task_deps_entrys.append((sb_start, sb_end))

    # pad entries of one sm-queue to a rectangle, then pad queues to the max length.
    for que in sm_wq_list:
        for task in que:
            max_tuple_len = max(max_tuple_len, len(task))

    for i in range(len(sm_wq_list)):
        queue = sm_wq_list[i]
        for j in range(len(queue)):
            if len(queue[j]) < max_tuple_len:
                queue[j] = queue[j] + (padding, ) * (max_tuple_len - len(queue[j]))
        if len(queue) < max_num_tasks:
            sm_wq_list[i] = queue + (max_num_tasks - len(queue)) * [(padding, ) * max_tuple_len]

    # uint32 to avoid data_ptr truncation; layout [num_tasks, NUM_WORKERS, INT_PER_TASK]
    wq_tensor = torch.tensor(sm_wq_list, dtype=torch.uint32, device=torch.cuda.current_device())
    num_tasks_tensor = torch.tensor(num_tasks_per_sm, dtype=torch.int32, device=torch.cuda.current_device())
    wq_tensor = wq_tensor.permute(1, 0, 2).contiguous()
    task_deps_tensor = torch.tensor(task_deps_entrys, dtype=torch.int32, device=torch.cuda.current_device())
    if len(task_deps_entrys) == 0:
        task_deps_tensor = task_deps_tensor.reshape(0, 2)
    return wq_tensor, num_tasks_tensor, scoreboard, task_deps_tensor


def round_robin_scheduler(num_workers: int, megakernel_tasks: List):
    """Bind tasks to workers (wq columns) by global order. The task list
    itself is in topological order (producers before consumers), so every
    worker-queue is an order-preserving subsequence — waiting chains stay
    acyclic (no deadlock). A worker is a persistent CTA; with ctas_per_sm>1
    consecutive tasks interleave onto the co-resident CTAs of the same SM."""
    wq_list = [[] for _ in range(num_workers)]
    for idx, task in enumerate(megakernel_tasks):
        wq_list[idx % num_workers].append(task)
    return wq_list


def enque_tasks(num_workers: int, megakernel_tasks: List):
    wq_list = round_robin_scheduler(num_workers, megakernel_tasks)
    return work_queue_list_to_device_tensor(wq_list)
