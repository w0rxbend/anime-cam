#include "core/latest_slot.hpp"
#include "test_macros.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

int64_t elapsed_ms(Clock::time_point since) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count();
}

// Generous upper bound for "this returned promptly" on a loaded CI box / under TSan.
constexpr int64_t kPromptMs = 2000;

struct Frame {
    uint64_t seq = 0;
    std::vector<uint8_t> data;
};

void test_single_thread_semantics() {
    acam::LatestSlot<int> slot;
    CHECK(!slot.closed());
    CHECK(slot.published_count() == 0 && slot.dropped_count() == 0);

    // Empty slot: nothing to take, output untouched.
    int out = -1;
    CHECK(!slot.try_take(out) && out == -1);
    CHECK(!slot.wait_take(out, 0) && out == -1);

    // publish swaps: the caller gets the previous slot content back.
    int v = 10;
    slot.publish(v);
    CHECK(v == 0); // default-constructed initial slot content
    CHECK(slot.published_count() == 1 && slot.dropped_count() == 0);

    // take swaps: the slot keeps the consumer's old value as the next recycled buffer.
    out = 77;
    CHECK(slot.try_take(out) && out == 10);
    CHECK(!slot.try_take(out) && out == 10); // not fresh any more
    v = 11;
    slot.publish(v);
    CHECK(v == 77);
    CHECK(slot.wait_take(out, 0) && out == 11);
    CHECK(slot.published_count() == 2 && slot.dropped_count() == 0);

    // A fresh value is returned immediately regardless of the timeout flavour.
    v = 12;
    slot.publish(v);
    auto t0 = Clock::now();
    CHECK(slot.wait_take(out, 60000) && out == 12);
    CHECK(elapsed_ms(t0) < kPromptMs);
    v = 13;
    slot.publish(v);
    t0 = Clock::now();
    CHECK(slot.wait_take(out, -1) && out == 13);
    CHECK(elapsed_ms(t0) < kPromptMs);
}

void test_drop_counting() {
    acam::LatestSlot<int> slot;
    int v = 1;
    slot.publish(v);
    v = 2;
    slot.publish(v);
    CHECK(v == 1); // the overwritten, never-taken value comes back to the producer
    v = 3;
    slot.publish(v);
    CHECK(v == 2);
    CHECK(slot.published_count() == 3 && slot.dropped_count() == 2);

    int out = 0;
    CHECK(slot.try_take(out) && out == 3); // latest wins
    CHECK(!slot.try_take(out));

    // Publishing after a take is not a drop.
    v = 4;
    slot.publish(v);
    CHECK(slot.published_count() == 4 && slot.dropped_count() == 2);
    CHECK(slot.try_take(out) && out == 4);
}

void test_buffer_recycling() {
    // After warm-up the same heap buffers circulate between producer, slot and consumer.
    acam::LatestSlot<Frame> slot;
    Frame prod;
    Frame cons;
    prod.data.assign(1024, 1);
    const uint8_t* first_buf = prod.data.data();
    slot.publish(prod);
    CHECK(prod.data.empty());
    CHECK(slot.try_take(cons));
    CHECK(cons.data.data() == first_buf && cons.data.size() == 1024);

    prod.data.assign(1024, 2);
    const uint8_t* second_buf = prod.data.data();
    slot.publish(prod);          // prod now holds the consumer's initial (empty) frame
    CHECK(slot.try_take(cons));  // cons gets second, slot keeps first
    CHECK(cons.data.data() == second_buf);
    prod.data.assign(1024, 3);
    slot.publish(prod);          // prod gets `first_buf` back
    CHECK(prod.data.data() == first_buf);

    // Move-only payloads work (swap only, never copy).
    acam::LatestSlot<std::unique_ptr<int>> ptr_slot;
    auto p = std::make_unique<int>(5);
    ptr_slot.publish(p);
    CHECK(p == nullptr);
    std::unique_ptr<int> q;
    CHECK(ptr_slot.try_take(q) && q && *q == 5);
}

void test_timeout() {
    acam::LatestSlot<int> slot;
    int out = -1;
    const auto t0 = Clock::now();
    CHECK(!slot.wait_take(out, 60));
    const int64_t waited = elapsed_ms(t0);
    CHECK(waited >= 55); // allow for coarse clock rounding
    CHECK(waited < kPromptMs + 60);
    CHECK(out == -1);
    CHECK(!slot.closed());

    // A value published while a consumer is blocked wakes it up before the timeout.
    std::atomic<bool> got{false};
    int taken = -1;
    std::thread consumer([&] { got.store(slot.wait_take(taken, 30000)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    int v = 99;
    const auto t1 = Clock::now();
    slot.publish(v);
    consumer.join();
    CHECK(elapsed_ms(t1) < kPromptMs);
    CHECK(got.load() && taken == 99);
}

void test_close_and_reopen() {
    // close() wakes a waiter that would otherwise block forever.
    {
        acam::LatestSlot<int> slot;
        std::atomic<int> result{-1};
        std::atomic<bool> entered{false};
        int out = 5;
        std::thread waiter([&] {
            entered.store(true);
            result.store(slot.wait_take(out, -1) ? 1 : 0);
        });
        while (!entered.load()) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const auto t0 = Clock::now();
        slot.close();
        waiter.join();
        CHECK(elapsed_ms(t0) < kPromptMs);
        CHECK(result.load() == 0);
        CHECK(out == 5);
        CHECK(slot.closed());
    }

    // close() wakes every waiter, including ones with a long timeout.
    {
        acam::LatestSlot<int> slot;
        std::atomic<int> woke{0};
        std::atomic<int> took{0};
        std::vector<std::thread> waiters;
        for (int i = 0; i < 4; ++i) {
            waiters.emplace_back([&, i] {
                int out = 0;
                if (slot.wait_take(out, (i % 2 == 0) ? -1 : 60000)) {
                    took.fetch_add(1);
                }
                woke.fetch_add(1);
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const auto t0 = Clock::now();
        slot.close();
        for (auto& t : waiters) {
            t.join();
        }
        CHECK(elapsed_ms(t0) < kPromptMs);
        CHECK(woke.load() == 4 && took.load() == 0);
    }

    // While closed: takes fail immediately (even with a pending value and an infinite
    // timeout), publishes are ignored and leave the caller's value alone.
    {
        acam::LatestSlot<int> slot;
        int v = 1;
        slot.publish(v);
        slot.close();
        slot.close(); // idempotent
        int out = -1;
        const auto t0 = Clock::now();
        CHECK(!slot.wait_take(out, -1));
        CHECK(!slot.wait_take(out, 60000));
        CHECK(!slot.try_take(out));
        CHECK(elapsed_ms(t0) < kPromptMs);
        CHECK(out == -1);

        v = 2;
        slot.publish(v);
        CHECK(v == 2);
        CHECK(slot.published_count() == 1 && slot.dropped_count() == 0);

        // reopen(): empty slot, the value pending at close() is gone, normal service resumes.
        slot.reopen();
        CHECK(!slot.closed());
        CHECK(!slot.try_take(out));
        CHECK(!slot.wait_take(out, 10));
        v = 3;
        slot.publish(v);
        CHECK(slot.wait_take(out, -1) && out == 3);
        CHECK(slot.published_count() == 2 && slot.dropped_count() == 0);
    }
}

void test_stress_fast_producer() {
    // Producer is far faster than the consumer: the consumer must only ever see strictly
    // increasing sequence numbers with intact payloads, and every publish must be accounted
    // for as either taken or dropped.
    constexpr uint64_t kPublishes = 20000;
    constexpr size_t kPayload = 256;
    acam::LatestSlot<Frame> slot;
    std::atomic<uint64_t> taken{0};
    std::atomic<bool> corrupt{false};
    std::atomic<bool> out_of_order{false};
    std::atomic<uint64_t> last_seen{0};

    std::thread consumer([&] {
        Frame work;
        uint64_t last = 0;
        for (;;) {
            if (!slot.wait_take(work, 50)) {
                if (slot.closed()) {
                    break;
                }
                continue;
            }
            if (work.seq <= last) {
                out_of_order.store(true);
            }
            last = work.seq;
            if (work.data.size() != kPayload) {
                corrupt.store(true);
            } else {
                const auto expect = static_cast<uint8_t>(work.seq & 0xFF);
                for (uint8_t byte : work.data) {
                    if (byte != expect) {
                        corrupt.store(true);
                        break;
                    }
                }
            }
            taken.fetch_add(1);
            if ((work.seq % 64) == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(200)); // slow consumer
            }
        }
        last_seen.store(last);
    });

    // An observer hammering the lock-free accessors and try_take-free paths.
    std::atomic<bool> observe{true};
    std::atomic<bool> counter_regressed{false};
    std::thread observer([&] {
        uint64_t prev_pub = 0;
        uint64_t prev_drop = 0;
        while (observe.load()) {
            const uint64_t d = slot.dropped_count();
            const uint64_t p = slot.published_count();
            if (p < prev_pub || d < prev_drop || d > p) {
                counter_regressed.store(true);
            }
            prev_pub = p;
            prev_drop = d;
            (void)slot.closed();
            std::this_thread::yield();
        }
    });

    Frame buf;
    for (uint64_t seq = 1; seq <= kPublishes; ++seq) {
        buf.seq = seq;
        buf.data.assign(kPayload, static_cast<uint8_t>(seq & 0xFF));
        slot.publish(buf);
    }

    // Let the consumer drain the final value, then shut down.
    const auto deadline = Clock::now() + std::chrono::seconds(20);
    while (taken.load() + slot.dropped_count() < kPublishes && Clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    slot.close();
    consumer.join();
    observe.store(false);
    observer.join();

    CHECK(!corrupt.load());
    CHECK(!out_of_order.load());
    CHECK(!counter_regressed.load());
    CHECK(slot.published_count() == kPublishes);
    CHECK(taken.load() >= 1);
    CHECK(taken.load() + slot.dropped_count() == kPublishes);
    CHECK(last_seen.load() == kPublishes); // the newest frame is never lost
    CHECK(slot.dropped_count() > 0);       // producer really outran the consumer
}

void test_stress_close_races() {
    // close()/reopen() racing against publishers and blocking consumers must neither
    // deadlock nor leave a waiter asleep.
    acam::LatestSlot<Frame> slot;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> takes{0};

    std::vector<std::thread> threads;
    for (int p = 0; p < 2; ++p) {
        threads.emplace_back([&, p] {
            Frame buf;
            uint64_t seq = 0;
            while (!stop.load()) {
                buf.seq = ++seq;
                buf.data.assign(64, static_cast<uint8_t>(p));
                slot.publish(buf);
            }
        });
    }
    for (int c = 0; c < 2; ++c) {
        threads.emplace_back([&, c] {
            Frame work;
            while (!stop.load()) {
                const bool ok = (c == 0) ? slot.wait_take(work, 5) : slot.try_take(work);
                if (ok) {
                    takes.fetch_add(1);
                    CHECK(work.data.size() == 64);
                } else if (c != 0) {
                    std::this_thread::yield();
                }
            }
        });
    }
    for (int i = 0; i < 300; ++i) {
        slot.close();
        std::this_thread::yield();
        slot.reopen();
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    stop.store(true);
    slot.close();
    for (auto& t : threads) {
        t.join();
    }
    CHECK(slot.closed());
    CHECK(slot.dropped_count() <= slot.published_count());
    CHECK(takes.load() <= slot.published_count());

    // Final shutdown: a blocked consumer on a closed-then-reopened slot still wakes on close.
    slot.reopen();
    std::thread last([&] {
        Frame work;
        CHECK(!slot.wait_take(work, -1));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    slot.close();
    last.join();
}

} // namespace

int main() {
    test_single_thread_semantics();
    test_drop_counting();
    test_buffer_recycling();
    test_timeout();
    test_close_and_reopen();
    test_stress_fast_producer();
    test_stress_close_races();
    std::cout << "latest_slot_test: all checks passed\n";
    return 0;
}
