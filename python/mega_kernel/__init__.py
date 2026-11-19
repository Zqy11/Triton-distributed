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
"""mega_kernel: a minimal persistent-megakernel framework (phase-1: fp8 grouped gemm).

Design references triton_dist/mega_triton_kernel but is heavily trimmed:
no nvshmem / cross-rank sync, no dependency graph analysis, no registry.

Layout:
    core/   task abstraction, work-queue encoding, SM scheduling, codegen
    tasks/  operator task layer (Task dataclass + Config + codegen func + tile split)
    kernels/operator compute layer (@triton.jit *_task_compute functions)
    builder.py  user-facing build -> compile -> run API
"""

from .builder import MegaKernelBuilder

__all__ = ["MegaKernelBuilder"]
