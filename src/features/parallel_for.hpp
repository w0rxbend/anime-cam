#pragma once

// Minimal row-parallel loop on a process-wide pool of persistent worker threads
// (std only). Intended for the per-frame image loops: the calling thread always
// takes part, workers are woken per call, and a call made while the pool is busy
// (another thread, or a nested call) simply runs inline on the caller.

#include <type_traits>

namespace acam {

// std::thread::hardware_concurrency() clamped to 1..64.
int hardware_threads();

namespace detail {
void parallel_run(int begin, int end, int threads, int grain,
                  void (*fn)(void* ctx, int lo, int hi), void* ctx);
} // namespace detail

// Calls fn(lo, hi) for disjoint sub-ranges covering [begin, end), on up to
// `threads` threads (<= 1 = inline). No sub-range is smaller than `grain`
// (except when the whole range is). fn must be safe to call concurrently and
// must not throw. Returns after every sub-range has completed.
template <typename Fn>
void parallel_for(int begin, int end, int threads, int grain, Fn&& fn) {
    if (end <= begin) {
        return;
    }
    if (threads <= 1 || grain >= end - begin) {
        fn(begin, end);
        return;
    }
    // Fn is a reference type when the caller passes a named callable.
    using Callable = std::remove_reference_t<Fn>;
    auto thunk = [](void* ctx, int lo, int hi) { (*static_cast<Callable*>(ctx))(lo, hi); };
    detail::parallel_run(begin, end, threads, grain, thunk, const_cast<void*>(static_cast<const void*>(&fn)));
}

} // namespace acam
