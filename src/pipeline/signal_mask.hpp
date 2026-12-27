#pragma once

#include <csignal>
#include <pthread.h>

namespace acam {

namespace detail {

// The signals that ask the program to stop.
inline sigset_t stop_signal_set() noexcept {
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGINT);
    sigaddset(&mask, SIGTERM);
    return mask;
}

} // namespace detail

// Blocks SIGINT/SIGTERM in the calling thread for the lifetime of the object.
// Threads created meanwhile (our workers, ncnn's lazily spawned pool threads)
// inherit the blocked mask, so stop signals are always delivered to the main
// thread and interrupt its blocking capture poll().
class ScopedStopSignalMask {
public:
    ScopedStopSignalMask() noexcept {
        const sigset_t mask = detail::stop_signal_set();
        if (::pthread_sigmask(SIG_BLOCK, &mask, &prev_mask_) == 0) {
            active_ = true;
        }
    }

    ~ScopedStopSignalMask() {
        if (active_) {
            ::pthread_sigmask(SIG_SETMASK, &prev_mask_, nullptr);
        }
    }

    ScopedStopSignalMask(const ScopedStopSignalMask&) = delete;
    ScopedStopSignalMask& operator=(const ScopedStopSignalMask&) = delete;

private:
    sigset_t prev_mask_{};
    bool active_ = false;
};

// Permanently blocks SIGINT/SIGTERM in the calling (worker) thread.
inline void block_stop_signals_in_this_thread() noexcept {
    const sigset_t mask = detail::stop_signal_set();
    // Cannot fail: SIG_BLOCK is the only error pthread_sigmask() checks for.
    (void)::pthread_sigmask(SIG_BLOCK, &mask, nullptr);
}

} // namespace acam
