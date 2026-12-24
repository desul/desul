/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_THREAD_FENCE_OPENACC_HPP_
#define DESUL_ATOMICS_THREAD_FENCE_OPENACC_HPP_

#include <desul/atomics/Adapt_GCC.hpp>
#include <desul/atomics/Macros.hpp>

namespace desul {
namespace Impl {

#pragma acc routine seq
template <class MemoryOrder, class MemoryScope>
void device_atomic_thread_fence(MemoryOrder, MemoryScope) {
#ifdef __NVCOMPILER
  // NVHPC cannot tell host from device at compile time, so this function also runs on
  // host, where the fence of GCC works.
  if (acc_on_device(acc_device_host)) {
    __atomic_thread_fence(GCCMemoryOrder<MemoryOrder>::value);
  }
#endif
  // FIXME_OPENACC: The current OpenACC standard does not support explicit thread fence
  // operations.
}

}  // namespace Impl
}  // namespace desul

#endif
