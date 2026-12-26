#pragma once

// LatestSlot<T>: single-slot, latest-wins mailbox between a fast producer and
// a slower consumer (capture -> stylizer, stylizer -> encoder, ...).
//
// The producer never blocks behind the consumer and nothing ever queues: a
// publish that finds an untaken value simply replaces it (counted as a drop),
// so the consumer always works on the freshest frame with zero queue latency.
//
// Both sides exchange buffers by swap, so after warm-up no allocation happens
// on either side:
//   producer:  fill `buf`; slot.publish(buf);   // buf now holds an older buffer to refill
//   consumer:  while (slot.wait_take(work, 100)) { use(work); }
//
// Lifecycle: close() wakes every waiter and makes the slot inert (publishes
// are ignored, takes fail) until reopen(). A value still pending at close() is
// discarded, mirroring the stop path of the worker this is modelled on: a
// consumer must never start work on a frame after shutdown was requested.
//
// Thread-safety: all members may be called concurrently from any thread.
// `closed_` is only written under `mu_`, so a waiter can never miss the wakeup
// between evaluating its predicate and going to sleep.
//
// Requirements on T: default-constructible and swappable.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <utility>

namespace acam {

template <class T>
class LatestSlot {
public:
    LatestSlot() = default;
    LatestSlot(const LatestSlot&) = delete;
    LatestSlot& operator=(const LatestSlot&) = delete;

    // Swap `value` into the slot and mark it fresh. On return `value` holds
    // whatever the slot held before (an older buffer the caller can reuse).
    // Ignored while closed: `value` is left untouched and nothing is counted.
    void publish(T& value) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_.load(std::memory_order_relaxed)) {
                return;
            }
            using std::swap;
            swap(slot_, value);
            if (fresh_) {
                dropped_.fetch_add(1, std::memory_order_relaxed);
            }
            fresh_ = true;
            published_.fetch_add(1, std::memory_order_relaxed);
        }
        cv_.notify_one();
    }

    // Block until a fresh value arrives, the slot is closed, or `timeout_ms`
    // elapses (negative = wait without a deadline, 0 = poll). Returns true
    // only when a fresh value was swapped into `out`; `out` is untouched
    // otherwise. Use closed() to tell a timeout from a shutdown.
    bool wait_take(T& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        const auto ready = [this] {
            return fresh_ || closed_.load(std::memory_order_relaxed);
        };
        if (timeout_ms < 0) {
            cv_.wait(lk, ready);
        } else if (timeout_ms > 0) {
            cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
        }
        return take_locked(out);
    }

    // Non-blocking wait_take.
    bool try_take(T& out) {
        std::lock_guard<std::mutex> lk(mu_);
        return take_locked(out);
    }

    // Wake all waiters and reject further publishes/takes until reopen().
    // Idempotent. Any untaken value is discarded (its buffer stays in the slot
    // for reuse and is handed back by the next publish after reopen()).
    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_.store(true, std::memory_order_release);
            fresh_ = false;
        }
        cv_.notify_all();
    }

    // Re-arm a closed slot. The slot starts empty; counters keep running.
    void reopen() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_.store(false, std::memory_order_release);
        fresh_ = false;
    }

    bool closed() const { return closed_.load(std::memory_order_acquire); }

    // Number of accepted publishes since construction.
    uint64_t published_count() const { return published_.load(std::memory_order_relaxed); }

    // Number of accepted publishes that overwrote a value nobody had taken.
    uint64_t dropped_count() const { return dropped_.load(std::memory_order_relaxed); }

private:
    bool take_locked(T& out) {
        if (closed_.load(std::memory_order_relaxed) || !fresh_) {
            return false;
        }
        using std::swap;
        swap(slot_, out);
        fresh_ = false;
        return true;
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    T slot_{};
    bool fresh_ = false;
    std::atomic<bool> closed_{false};
    std::atomic<uint64_t> published_{0};
    std::atomic<uint64_t> dropped_{0};
};

} // namespace acam
