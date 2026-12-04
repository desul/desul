/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_THREAD_FENCE_HIP_HPP_
#define DESUL_ATOMICS_THREAD_FENCE_HIP_HPP_

#include <desul/atomics/Common.hpp>

namespace desul {
namespace Impl {

#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_fence)
#define DESUL_HAVE_BUILTIN_AMDGCN_FENCE
#endif
#endif

#if defined(DESUL_HAVE_BUILTIN_AMDGCN_FENCE)
#define DESUL_HIP_FENCE(OrderType, OrderValue, ScopeType, ScopeValue) \
  inline __device__ void device_atomic_thread_fence(OrderType, ScopeType) { \
    __builtin_amdgcn_fence(OrderValue, ScopeValue); \
  }

#define DESUL_HIP_FENCE_ORDERS(ScopeType, ScopeValue) \
  DESUL_HIP_FENCE(MemoryOrderAcquire, __ATOMIC_ACQUIRE, ScopeType, ScopeValue) \
  DESUL_HIP_FENCE(MemoryOrderRelease, __ATOMIC_RELEASE, ScopeType, ScopeValue) \
  DESUL_HIP_FENCE(MemoryOrderAcqRel, __ATOMIC_ACQ_REL, ScopeType, ScopeValue) \
  DESUL_HIP_FENCE(MemoryOrderSeqCst, __ATOMIC_SEQ_CST, ScopeType, ScopeValue)

DESUL_HIP_FENCE_ORDERS(MemoryScopeCore, "workgroup")
DESUL_HIP_FENCE_ORDERS(MemoryScopeDevice, "agent")
DESUL_HIP_FENCE_ORDERS(MemoryScopeNode, "system")

#undef DESUL_HIP_FENCE_ORDERS
#undef DESUL_HIP_FENCE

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
inline __device__ void device_atomic_thread_fence(MemoryOrderRelease, MemoryScopeNode  ) { __threadfence_system(); }
inline __device__ void device_atomic_thread_fence(MemoryOrderAcquire, MemoryScopeNode  ) { __threadfence_system(); }
inline __device__ void device_atomic_thread_fence(MemoryOrderAcqRel , MemoryScopeNode  ) { __threadfence_system(); }
inline __device__ void device_atomic_thread_fence(MemoryOrderSeqCst , MemoryScopeNode  ) { __threadfence_system(); }
// clang-format on

#endif

inline __device__ void device_atomic_thread_fence(MemoryOrderRelaxed, MemoryScopeCore) {}
inline __device__ void device_atomic_thread_fence(MemoryOrderRelaxed, MemoryScopeDevice) {}
inline __device__ void device_atomic_thread_fence(MemoryOrderRelaxed, MemoryScopeNode) {}

#undef DESUL_HAVE_BUILTIN_AMDGCN_FENCE

}  // namespace Impl
}  // namespace desul

#endif
