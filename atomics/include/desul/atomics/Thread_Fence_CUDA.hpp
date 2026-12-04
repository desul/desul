/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_THREAD_FENCE_CUDA_HPP_
#define DESUL_ATOMICS_THREAD_FENCE_CUDA_HPP_

#include <desul/atomics/Common.hpp>

namespace desul {
namespace Impl {

#if defined(__CUDACC_DEVICE_ATOMIC_BUILTINS__)

#define DESUL_CUDA_FENCE(OrderType, OrderValue, ScopeType, ScopeValue) \
  inline __device__ void device_atomic_thread_fence(OrderType, ScopeType) { \
    __nv_atomic_thread_fence(OrderValue, ScopeValue); \
  }

#define DESUL_CUDA_FENCE_ORDERS(ScopeType, ScopeValue) \
  DESUL_CUDA_FENCE(MemoryOrderAcquire, __NV_ATOMIC_ACQUIRE, ScopeType, ScopeValue) \
  DESUL_CUDA_FENCE(MemoryOrderRelease, __NV_ATOMIC_RELEASE, ScopeType, ScopeValue) \
  DESUL_CUDA_FENCE(MemoryOrderAcqRel, __NV_ATOMIC_ACQ_REL, ScopeType, ScopeValue) \
  DESUL_CUDA_FENCE(MemoryOrderSeqCst, __NV_ATOMIC_SEQ_CST, ScopeType, ScopeValue)

DESUL_CUDA_FENCE_ORDERS(MemoryScopeCore, __NV_THREAD_SCOPE_BLOCK)
DESUL_CUDA_FENCE_ORDERS(MemoryScopeDevice, __NV_THREAD_SCOPE_DEVICE)
#ifndef DESUL_CUDA_ARCH_IS_PRE_PASCAL
DESUL_CUDA_FENCE_ORDERS(MemoryScopeNode, __NV_THREAD_SCOPE_SYSTEM)
#endif

#undef DESUL_CUDA_FENCE_ORDERS
#undef DESUL_CUDA_FENCE

#else

// clang-format off
inline __device__ void device_atomic_thread_fence(MemoryOrderRelease, MemoryScopeDevice) { __threadfence();        }
inline __device__ void device_atomic_thread_fence(MemoryOrderAcquire, MemoryScopeDevice) { __threadfence();        }
inline __device__ void device_atomic_thread_fence(MemoryOrderAcqRel , MemoryScopeDevice) { __threadfence();        }
inline __device__ void device_atomic_thread_fence(MemoryOrderSeqCst , MemoryScopeDevice) { __threadfence();        }
inline __device__ void device_atomic_thread_fence(MemoryOrderRelease, MemoryScopeCore  ) { __threadfence_block();  }
inline __device__ void device_atomic_thread_fence(MemoryOrderAcquire, MemoryScopeCore  ) { __threadfence_block();  }
inline __device__ void device_atomic_thread_fence(MemoryOrderAcqRel , MemoryScopeCore  ) { __threadfence_block();  }
inline __device__ void device_atomic_thread_fence(MemoryOrderSeqCst , MemoryScopeCore  ) { __threadfence_block();  }
#ifndef DESUL_CUDA_ARCH_IS_PRE_PASCAL
inline __device__ void device_atomic_thread_fence(MemoryOrderRelease, MemoryScopeNode  ) { __threadfence_system(); }
inline __device__ void device_atomic_thread_fence(MemoryOrderAcquire, MemoryScopeNode  ) { __threadfence_system(); }
inline __device__ void device_atomic_thread_fence(MemoryOrderAcqRel , MemoryScopeNode  ) { __threadfence_system(); }
inline __device__ void device_atomic_thread_fence(MemoryOrderSeqCst , MemoryScopeNode  ) { __threadfence_system(); }
#endif
// clang-format on

#endif

inline __device__ void device_atomic_thread_fence(MemoryOrderRelaxed, MemoryScopeCore) {}
inline __device__ void device_atomic_thread_fence(MemoryOrderRelaxed, MemoryScopeDevice) {}
#ifndef DESUL_CUDA_ARCH_IS_PRE_PASCAL
inline __device__ void device_atomic_thread_fence(MemoryOrderRelaxed, MemoryScopeNode) {}
#endif

}  // namespace Impl
}  // namespace desul

#endif
