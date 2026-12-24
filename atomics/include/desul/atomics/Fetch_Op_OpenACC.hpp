/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/
#ifndef DESUL_ATOMICS_FETCH_OP_OPENACC_HPP_
#define DESUL_ATOMICS_FETCH_OP_OPENACC_HPP_

#include <desul/atomics/Common.hpp>
#include <desul/atomics/Load_And_Store.hpp>
#include <type_traits>

namespace desul {
namespace Impl {

// `if(acc_on_device(...))` doesn't work like `if constexpr`; you
// can't put `static_assert(false)` inside it.  One way to trigger a
// build-time error inside `if(acc_on_device(...))` is to call a
// declared but undefined function, such as one of the functions
// below.  Build errors will show up at link time (not at compile
// time) with the name of the function.

#pragma acc routine seq
void device_atomic_load_with_MemoryOrderAcquire_is_unsupported_in_OpenACC_backend();

#pragma acc routine seq
void device_atomic_store_with_MemoryOrderRelease_is_unsupported_in_OpenACC_backend();

#ifdef __NVCOMPILER

template <class T>
inline constexpr bool is_openacc_integral_type_v =
    std::is_same_v<T, int> || std::is_same_v<T, unsigned int> ||
    std::is_same_v<T, long> || std::is_same_v<T, unsigned long> ||
    std::is_same_v<T, long long> || std::is_same_v<T, unsigned long long>;

template <class T>
inline constexpr bool is_openacc_arithmetic_type_v = std::is_same_v<T, float> ||
#ifndef DESUL_CUDA_ARCH_IS_PRE_PASCAL
                                                     std::is_same_v<T, double> ||
#endif
                                                     is_openacc_integral_type_v<T>;

// atomicMin and atomicMax have no overload for long and long long. unsigned long uses
// the overload for unsigned long long.
template <class T>
inline constexpr bool is_openacc_min_max_type_v =
    is_openacc_arithmetic_type_v<T> && !std::is_same_v<T, long> &&
    !std::is_same_v<T, long long>;

static_assert(sizeof(unsigned long) == sizeof(unsigned long long));
template <class T>
using openacc_min_max_t =
    std::conditional_t<std::is_same_v<T, unsigned long>, unsigned long long, T>;

// The native Acquire load and Release store do not link on the device (see above).
// long, unsigned long and long long keep the generic implementation, which does.
template <class T>
inline constexpr bool is_openacc_ordered_load_store_type_v =
    is_openacc_arithmetic_type_v<T> && !std::is_same_v<T, long> &&
    !std::is_same_v<T, unsigned long> && !std::is_same_v<T, long long>;

#else

template <class T>
inline constexpr bool is_openacc_integral_type_v = std::is_integral_v<T>;

template <class T>
inline constexpr bool is_openacc_arithmetic_type_v = std::is_arithmetic_v<T>;

template <class T>
inline constexpr bool is_openacc_ordered_load_store_type_v =
    is_openacc_arithmetic_type_v<T>;

#endif

// NVHPC cannot tell host from device at compile time, so the functions below also run
// on host, where `acc atomic` is NOT atomic.  Each of them dispatches the integer types
// to the real host atomic at run time.  See device_atomic_exchange for the reason why
// the floating-point types are left out.
//
// Of the fetch operations, only device_atomic_fetch_<op> is defined here.
// Fetch_Op_Generic.hpp, included later, builds the others on it.  It also defines the
// host functions declared here.
#define DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_OP)       \
  template <class T, class MemoryOrder, class MemoryScope> \
  DESUL_IMPL_HOST_FUNCTION T host_atomic_fetch##_OP(       \
      T* const dest, const T val, MemoryOrder order, MemoryScope scope);

DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_add)
DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_sub)
DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_mul)
DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_div)
DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_max)
DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_min)
DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_and)
DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_or)
DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP(_xor)

#undef DESUL_IMPL_DECLARE_HOST_ATOMIC_FETCH_OP

//<editor-fold
// desc="device_atomic_fetch_{add,sub,mul,div,lshift,rshift,max,min,and,or,xor}">
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_add(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_add(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr += val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_sub(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_sub(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr -= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_mul(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_mul(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr *= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_div(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_div(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr /= val;
  }
  return old;
}

// nvc++ rejects the atomic shifts of the 64-bit types ("Unsupported type used with
// atomic shift") and emits a compare-and-swap loop for the other ones, like the
// generic implementation.
#ifndef __NVCOMPILER
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_lshift(
    T* ptr, const unsigned int val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr = *ptr << val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_rshift(
    T* ptr, const unsigned int val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr = *ptr >> val;
  }
  return old;
}
#endif

#ifdef __NVCOMPILER
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_min_max_type_v<T>, T> device_atomic_fetch_max(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_max(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  return atomicMax(reinterpret_cast<openacc_min_max_t<T>*>(ptr), val);
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_min_max_type_v<T>, T> device_atomic_fetch_min(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_min(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  return atomicMin(reinterpret_cast<openacc_min_max_t<T>*>(ptr), val);
}
#endif

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_and(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if (acc_on_device(acc_device_host)) {
    return host_atomic_fetch_and(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr &= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_or(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if (acc_on_device(acc_device_host)) {
    return host_atomic_fetch_or(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr |= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_xor(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if (acc_on_device(acc_device_host)) {
    return host_atomic_fetch_xor(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr ^= val;
  }
  return old;
}
//</editor-fold>

//<editor-fold desc="device_atomic_{store,load}">
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, void> device_atomic_store(
    T* const ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_store(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
#pragma acc atomic write
  *ptr = val;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_ordered_load_store_type_v<T>, void> device_atomic_store(
    T* const ptr, const T val, MemoryOrderRelease, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_store(ptr, val, MemoryOrderRelease(), MemoryScopeDevice());
    }
  }
  if (acc_on_device(acc_device_not_host)) {
    // FIXME_OPENACC DESUL's OpenACC backend does not currently
    // support device_atomic_store with MemoryOrderRelease.
    device_atomic_store_with_MemoryOrderRelease_is_unsupported_in_OpenACC_backend();
  }
#pragma acc atomic write
  *ptr = val;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_load(
    const T* const ptr, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_load(ptr, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T retval;
#pragma acc atomic read
  retval = *ptr;
  return retval;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_ordered_load_store_type_v<T>, T> device_atomic_load(
    const T* const ptr, MemoryOrderAcquire, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_load(ptr, MemoryOrderAcquire(), MemoryScopeDevice());
    }
  }
  if (acc_on_device(acc_device_not_host)) {
    // FIXME_OPENACC DESUL's OpenACC backend does not currently
    // support device_atomic_load with MemoryOrderAcquire.
    device_atomic_load_with_MemoryOrderAcquire_is_unsupported_in_OpenACC_backend();
  }
  T retval;
#pragma acc atomic read
  retval = *ptr;
  return retval;
}
//</editor-fold>

}  // namespace Impl
}  // namespace desul

#endif
