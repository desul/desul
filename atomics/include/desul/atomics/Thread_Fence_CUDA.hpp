/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_THREAD_FENCE_CUDA_HPP_
#define DESUL_ATOMICS_THREAD_FENCE_CUDA_HPP_

#include <cuda/atomic>
#include <desul/atomics/Common.hpp>

namespace desul {
namespace Impl {

// clang-format off
template <class MemoryOrder> struct CUDAMemoryOrder;
template <> struct CUDAMemoryOrder<MemoryOrderRelaxed> { static constexpr cuda::memory_order value = cuda::memory_order_relaxed; };
template <> struct CUDAMemoryOrder<MemoryOrderAcquire> { static constexpr cuda::memory_order value = cuda::memory_order_acquire; };
template <> struct CUDAMemoryOrder<MemoryOrderRelease> { static constexpr cuda::memory_order value = cuda::memory_order_release; };
template <> struct CUDAMemoryOrder<MemoryOrderAcqRel> { static constexpr cuda::memory_order value = cuda::memory_order_acq_rel; };
template <> struct CUDAMemoryOrder<MemoryOrderSeqCst> { static constexpr cuda::memory_order value = cuda::memory_order_seq_cst; };

template <class MemoryScope> struct CUDAMemoryScope;
template <> struct CUDAMemoryScope<MemoryScopeCore> { static constexpr cuda::thread_scope value = cuda::thread_scope_block; };
template <> struct CUDAMemoryScope<MemoryScopeDevice> { static constexpr cuda::thread_scope value = cuda::thread_scope_device; };
#ifndef DESUL_CUDA_ARCH_IS_PRE_PASCAL
template <> struct CUDAMemoryScope<MemoryScopeNode> { static constexpr cuda::thread_scope value = cuda::thread_scope_system; };
#endif
// clang-format on

template <class MemoryOrder, class MemoryScope>
inline __device__ void device_atomic_thread_fence(MemoryOrder, MemoryScope) {
  cuda::atomic_thread_fence(CUDAMemoryOrder<MemoryOrder>::value,
                            CUDAMemoryScope<MemoryScope>::value);
}

}  // namespace Impl
}  // namespace desul

#endif
