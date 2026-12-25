/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

// Atomics called on the host by several threads, whatever the enabled backend.
// No update may be lost.

#include <gtest/gtest.h>

#include <atomic>
#include <desul/atomics.hpp>
#include <thread>
#include <type_traits>
#include <vector>

namespace Test {

constexpr int num_threads = 4;
constexpr int num_iterations = 100000;
constexpr desul::MemoryOrderRelaxed order{};
constexpr desul::MemoryScopeDevice scope{};

// Calls f(thread, iteration) num_iterations times on each thread. The threads start
// together.
template <class F>
void run_on_threads(F const& f) {
  std::atomic<int> num_missing{num_threads};
  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back([&, t] {
      --num_missing;
      while (num_missing > 0) std::this_thread::yield();
      for (int i = 0; i < num_iterations; ++i) f(t, i);
    });
  }
  for (auto& thread : threads) thread.join();
}

template <class T>
class HostThreads : public testing::Test {};

using IntegerTypes = testing::
    Types<int, unsigned int, long, unsigned long, long long, unsigned long long>;
TYPED_TEST_SUITE(HostThreads, IntegerTypes, );

TYPED_TEST(HostThreads, add_sub_inc_dec) {
  using T = TypeParam;
  constexpr T total = T(num_threads) * T(num_iterations);
  T x[8] = {0, 0, 0, 0, total, total, total, total};
  run_on_threads([&](int, int) {
    desul::atomic_fetch_add(&x[0], T(1), order, scope);
    desul::atomic_add_fetch(&x[1], T(1), order, scope);
    desul::atomic_fetch_inc(&x[2], order, scope);
    desul::atomic_inc_fetch(&x[3], order, scope);
    desul::atomic_fetch_sub(&x[4], T(1), order, scope);
    desul::atomic_sub_fetch(&x[5], T(1), order, scope);
    desul::atomic_fetch_dec(&x[6], order, scope);
    desul::atomic_dec_fetch(&x[7], order, scope);
  });
  for (int i = 0; i < 4; ++i) EXPECT_EQ(x[i], total) << "operation " << i;
  for (int i = 4; i < 8; ++i) EXPECT_EQ(x[i], T(0)) << "operation " << i;
}

// Each thread owns one bit, which it sets in the even iterations and clears in the odd
// ones.
TYPED_TEST(HostThreads, and_or_xor) {
  using T = TypeParam;
  T x = 0;
  T y = 0;
  int errors = 0;
  run_on_threads([&](int t, int i) {
    T const bit = T(1) << t;
    bool const is_set = i % 2 != 0;
    T const old_x = is_set ? desul::atomic_fetch_and(&x, T(~bit), order, scope)
                           : desul::atomic_fetch_or(&x, bit, order, scope);
    T const old_y = desul::atomic_fetch_xor(&y, bit, order, scope);
    if (bool(old_x & bit) != is_set || bool(old_y & bit) != is_set) {
      desul::atomic_fetch_add(&errors, 1, order, scope);
    }
  });
  EXPECT_EQ(errors, 0);
  EXPECT_EQ(x, T(0));
  EXPECT_EQ(y, T(0));
}

// The updates that change the value form a chain from its first to its last value.
TYPED_TEST(HostThreads, min_max) {
  using T = TypeParam;
  constexpr T last = T(num_threads) * T(num_iterations);
  T max = 0;
  T min = last;
  T sum_max = 0;
  T sum_min = 0;
  run_on_threads([&](int t, int i) {
    T const up = T(i) * T(num_threads) + T(t) + T(1);
    T const down = last - up;
    T const old_max = desul::atomic_fetch_max(&max, up, order, scope);
    if (old_max < up) desul::atomic_fetch_add(&sum_max, T(up - old_max), order, scope);
    T const old_min = desul::atomic_fetch_min(&min, down, order, scope);
    if (down < old_min)
      desul::atomic_fetch_add(&sum_min, T(old_min - down), order, scope);
  });
  EXPECT_EQ(max, last);
  EXPECT_EQ(sum_max, last);
  EXPECT_EQ(min, T(0));
  EXPECT_EQ(sum_min, last);
}

// Modulo 2^n, the order of the multiplications does not matter.
TYPED_TEST(HostThreads, mul) {
  using T = TypeParam;
  if constexpr (std::is_unsigned_v<T>) {
    T x = 1;
    T expected = 1;
    for (int i = 0; i < num_threads * num_iterations; ++i) expected *= T(3);
    run_on_threads([&](int, int) { desul::atomic_fetch_mul(&x, T(3), order, scope); });
    EXPECT_EQ(x, expected);
  }
}

// The threads work in pairs. Each one stores its progress, then loads the one of its
// partner. With the fence between the two, at least one thread of the pair sees that
// the other has reached the same iteration.
TEST(HostThreads, thread_fence) {
  int progress[num_threads] = {};
  std::vector<char> seen[num_threads];
  for (auto& s : seen) s.resize(num_iterations);
  run_on_threads([&](int t, int i) {
    desul::atomic_store(&progress[t], i + 1, order, scope);
    desul::atomic_thread_fence(desul::MemoryOrderSeqCst(), scope);
    seen[t][i] = desul::atomic_load(&progress[t ^ 1], order, scope) > i;
  });
  int errors = 0;
  for (int t = 0; t < num_threads; t += 2) {
    for (int i = 0; i < num_iterations; ++i) errors += !seen[t][i] && !seen[t + 1][i];
  }
  EXPECT_EQ(errors, 0);
}

}  // namespace Test
