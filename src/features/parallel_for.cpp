#include "features/parallel_for.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace acam {

namespace {

constexpr int kMaxThreads = 64;

struct Job {
    void (*fn)(void*, int, int) = nullptr;
    void* ctx = nullptr;
    int begin = 0;
    int end = 0;
    int chunk = 1;
    std::atomic<int64_t> next{0};

    void run() {
        for (;;) {
            // 64-bit counter: claims past the end cannot overflow.
            const int64_t lo = next.fetch_add(chunk, std::memory_order_relaxed);
            if (lo >= end) {
                return;
            }
            const int hi = static_cast<int>(std::min<int64_t>(lo + chunk, end));
            fn(ctx, static_cast<int>(lo), hi);
        }
    }
};

class Pool {
public:
    void run(int begin, int end, int threads, int grain, void (*fn)(void*, int, int), void* ctx) {
        std::unique_lock<std::mutex> owner(owner_mu_, std::try_to_lock);
        if (!owner.owns_lock()) {
            fn(ctx, begin, end); // pool busy: stay on the calling thread
            return;
        }
        const int range = end - begin;
        grain = std::max(grain, 1);
        int parts = std::min({threads, kMaxThreads, range / grain});
        if (parts <= 1) {
            fn(ctx, begin, end);
            return;
        }
        ensure_workers(parts - 1);
        parts = std::min(parts, static_cast<int>(workers_.size()) + 1);
        if (parts <= 1) {
            fn(ctx, begin, end);
            return;
        }

        Job job;
        job.fn = fn;
        job.ctx = ctx;
        job.begin = begin;
        job.end = end;
        job.chunk = (range + parts - 1) / parts;
        job.next.store(begin, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mu_);
            job_ = &job;
            open_slots_ = parts - 1;
            ++generation_;
        }
        if (parts - 1 >= static_cast<int>(workers_.size())) {
            work_cv_.notify_all();
        } else {
            for (int i = 0; i < parts - 1; ++i) {
                work_cv_.notify_one();
            }
        }

        job.run();

        std::unique_lock<std::mutex> lock(mu_);
        open_slots_ = 0; // workers that have not woken up yet are no longer needed
        done_cv_.wait(lock, [this] { return active_ == 0; });
        job_ = nullptr;
    }

private:
    void ensure_workers(int wanted) {
        wanted = std::min(wanted, kMaxThreads - 1);
        while (static_cast<int>(workers_.size()) < wanted) {
            try {
                workers_.emplace_back([this] { worker_loop(); });
                workers_.back().detach();
            } catch (...) {
                return; // cannot create threads: run with what exists
            }
        }
    }

    void worker_loop() {
        tls_in_worker = true;
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            work_cv_.wait(lock, [&] { return generation_ != seen && open_slots_ > 0; });
            seen = generation_;
            --open_slots_;
            ++active_;
            Job* job = job_;
            lock.unlock();
            job->run();
            lock.lock();
            if (--active_ == 0) {
                done_cv_.notify_all();
            }
        }
    }

public:
    static thread_local bool tls_in_worker;

private:
    std::mutex owner_mu_; // one parallel region at a time
    std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_; // detached; guarded by owner_mu_
    Job* job_ = nullptr;
    uint64_t generation_ = 0;
    int open_slots_ = 0;
    int active_ = 0;
};

thread_local bool Pool::tls_in_worker = false;

Pool& pool() {
    // Intentionally leaked: detached workers may still be parked on the
    // condition variable while static destructors run at process exit.
    static Pool* instance = new Pool();
    return *instance;
}

} // namespace

int hardware_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return static_cast<int>(std::clamp<unsigned>(n, 1U, static_cast<unsigned>(kMaxThreads)));
}

namespace detail {

void parallel_run(int begin, int end, int threads, int grain, void (*fn)(void*, int, int), void* ctx) {
    if (end <= begin) {
        return;
    }
    if (threads <= 1 || Pool::tls_in_worker) {
        fn(ctx, begin, end);
        return;
    }
    // Mark the caller too, so a nested parallel_for inside fn runs inline
    // instead of re-entering the pool.
    Pool::tls_in_worker = true;
    pool().run(begin, end, threads, grain, fn, ctx);
    Pool::tls_in_worker = false;
}

} // namespace detail

} // namespace acam
