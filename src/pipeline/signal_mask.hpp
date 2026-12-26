#pragma once

#include <csignal>
#include <pthread.h>

namespace acam {

// Blocks SIGINT/SIGTERM in the calling thread for the lifetime of the object.
// Threads created meanwhile (our workers, ncnn's lazily spawned pool threads)
// inherit the blocked mask, so stop signals are always delivered to the main
// thread and interrupt its blocking capture poll().
class ScopedStopSignalMask {
public:
    ScopedStopSignalMask() {
        sigset_t mask;
        sigemptyset(&mask);
        sigaddset(&mask, SIGINT);
        sigaddset(&mask, SIGTERM);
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
inline void block_stop_signals_in_this_thread() {
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGINT);
    sigaddset(&mask, SIGTERM);
    ::pthread_sigmask(SIG_BLOCK, &mask, nullptr);
}

} // namespace acam
