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

// Set on pool workers and, for the duration of a parallel region, on the thread
// that started it: a parallel_for called from inside fn then runs inline instead
// of re-entering the pool.
thread_local bool tls_in_parallel_region = false;

struct Job {
    void (*fn)(void*, int, int) = nullptr;
    void* ctx = nullptr;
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
        tls_in_parallel_region = true;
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

    std::mutex owner_mu_; // one parallel region at a time
    std::vector<std::thread> workers_; // detached; guarded by owner_mu_

    // Lock order: owner_mu_ (run() only), then mu_.
    std::mutex mu_; // guards everything below
    std::condition_variable work_cv_; // a new generation with open slots was published
    std::condition_variable done_cv_; // active_ dropped to 0
    Job* job_ = nullptr;      // lives on run()'s stack; valid while open_slots_ > 0 or active_ > 0
    uint64_t generation_ = 0; // bumped per job, so a worker joins each job at most once
    int open_slots_ = 0;      // workers the current job can still take
    int active_ = 0;          // workers currently inside job_->run()
};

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
    if (threads <= 1 || tls_in_parallel_region) {
        fn(ctx, begin, end);
        return;
    }
    // fn must not throw (see parallel_for), so the flag needs no scope guard.
    tls_in_parallel_region = true;
    pool().run(begin, end, threads, grain, fn, ctx);
    tls_in_parallel_region = false;
}

} // namespace detail

} // namespace acam
