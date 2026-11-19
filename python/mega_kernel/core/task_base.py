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
"""Task abstraction and work-queue entry encoding (host side).

Trimmed from triton_dist/mega_triton_kernel/core/task_base.py:
keeps the task dataclass, global id manager, dependency descriptor and the
int-tuple encoding consumed by the GPU-side FETCH_TASK / TaskBaseInfo.
Dropped: task-level dependency analysis (inputs_dep / outs_tile_mapping /
has_data_dependency) — phase-1 runs a single compute op with empty deps.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Type

import torch

# Tensor descriptor encoding inside a work-queue entry:
#   (ptr_low, ptr_high, shape[0], ..., shape[MAX_NUM_TENSOR_DIMS - 1])
# MAX_NUM_TENSOR_DIMS must stay even so that every entry length is even and
# each tensor descriptor (uint64 ptr load) is 8-byte aligned (see
# core/task_context.py TensorDesc).
MAX_NUM_TENSOR_DIMS = 4


class TaskIDManager:
    """Global id allocator.

    * task_type id: one per TaskBase subclass (order of first use).
    * task_id: per-layer counter, incremented on every build_* call.
    """

    _type_id_counter: int = 0
    _type_id_map: Dict[Type, int] = {}
    _task_id_map: Dict[int, int] = {}

    @classmethod
    def get_task_type_id(cls, task_cls: Type) -> int:
        if task_cls not in cls._type_id_map:
            if cls._type_id_counter >= 2**31 - 1:
                raise OverflowError("task_type_id exceeded int32 range")
            cls._type_id_map[task_cls] = cls._type_id_counter
            cls._type_id_counter += 1
        return cls._type_id_map[task_cls]

    @classmethod
    def get_task_id(cls, layer_id: int) -> int:
        current = cls._task_id_map.get(layer_id, 0)
        if current >= 2**31 - 1:
            raise OverflowError(f"task_id exceeded int32 range for layer {layer_id}")
        cls._task_id_map[layer_id] = current + 1
        return current

    @classmethod
    def reset_all_ids(cls) -> None:
        cls._type_id_counter = 0
        cls._type_id_map.clear()
        cls._task_id_map.clear()


@dataclass
class TaskDependency:
    """Depends on tiles [start_tiles, end_tiles) of task (layer_id, task_id).

    Phase-1 keeps it unused (empty dependency lists); the scoreboard machinery
    stays in place so phase-2 can make e.g. task-level prep kernels.
    """

    layer_id: int
    task_id: int
    start_tiles: int  # include
    end_tiles: int  # exclude

    def __init__(self, layer_id=-1, task_id=-1, start_tiles=0, end_tiles=0):
        self.layer_id = layer_id
        self.task_id = task_id
        self.start_tiles = start_tiles
        self.end_tiles = end_tiles

    def key(self):
        return (self.layer_id, self.task_id)

    def cover(self, other):
        return (other.layer_id == self.layer_id and other.task_id == self.task_id
                and other.start_tiles >= self.start_tiles and other.end_tiles <= self.end_tiles)

    def to_empty(self):
        self.start_tiles = 0
        self.end_tiles = 0


@dataclass
class ConfigBase:
    """Kernel launch config (BLOCK sizes etc.). Baked as constexpr at codegen."""
    pass


@dataclass
class TaskBase:
    layer_id: int
    task_id: int
    tile_id_or_start: int
    num_tiles: int
    config: ConfigBase
    dependency: List[TaskDependency]
    io_tensors: List[List['torch.Tensor']]  # [inputs, outputs]
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def __str__(self):
        return (f"{self.__class__.__name__}(layer_id={self.layer_id}, task_id={self.task_id}, "
                f"tile_id_or_start={self.tile_id_or_start}, num_tiles={self.num_tiles}, "
                f"config={self.config}, dependency={self.dependency})")

    def __repr__(self):
        return self.__str__()

    @classmethod
    def get_task_type_id(cls) -> int:
        return TaskIDManager.get_task_type_id(cls)

    def io_to_tuple(self) -> Tuple[int]:
        """Encode [inputs..., outputs...] tensors as (ptr_low, ptr_high, padded shape)."""
        io_tuple = tuple()
        assert len(self.io_tensors) == 2
        for tensor in self.io_tensors[0] + self.io_tensors[1]:
            data_ptr = tensor.data_ptr()
            ptr_high = (data_ptr >> 32) & 0xFFFFFFFF
            ptr_low = data_ptr & 0xFFFFFFFF
            shape = list(tensor.shape)
            assert MAX_NUM_TENSOR_DIMS >= len(shape), f"tensor shape {shape} exceeds {MAX_NUM_TENSOR_DIMS} dims"
            padded_shape = shape + [1] * (MAX_NUM_TENSOR_DIMS - len(shape))
            tensor_tuple = (ptr_low, ptr_high) + tuple(padded_shape)
            assert len(tensor_tuple) % 2 == 0, "tensor tuple even length (pointer alignment)"
            io_tuple += tensor_tuple
        return io_tuple

    def extra_params_to_tuple(self) -> Tuple[int]:
        # scalars (shapes/strides/hyper params) are baked as constexpr at codegen
        assert len(self.extra_params) == 0
        return ()

    def encoding_with_deps(self, l: int, r: int) -> Tuple[int]:
        """Serialize to a work-queue entry (all ints).

        Layout:
            task_type | layer_id | task_id | tile_id_or_start | depend(l, r) | io_tensors | extra
        """
        entries = [
            self.get_task_type_id(),
            self.layer_id,
            self.task_id,
            self.tile_id_or_start,
            l,
            r,
        ]
        entries += list(self.io_to_tuple())
        entries += list(self.extra_params_to_tuple())
        for x in entries:
            if not isinstance(x, int):
                raise ValueError(f"got unexpected value {x!r} in task encoding")
        return tuple(entries)
