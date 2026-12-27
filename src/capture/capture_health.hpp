#pragma once

#include <algorithm>
#include <cstdint>

namespace acam {

enum class GrabFailureAction {
    Retry,
    Reopen,
};

struct GrabFailureDecision {
    GrabFailureAction action = GrabFailureAction::Retry;
    int64_t backoff_ms = 0;
    bool should_log = false;
    bool should_settle = false;
};

enum class ReopenAction {
    Reopen,
    FatalExit,
};

struct ReopenDecision {
    ReopenAction action = ReopenAction::Reopen;
    int64_t backoff_ms = 0;
};

// Pure failure-classification and reopen-budget state machine for V4L2 capture loops.
class CaptureHealth {
public:
    static constexpr int kMaxReopenAttempts = 15;
    static constexpr int64_t kMaxFatalWindowMs = 30000;
    static constexpr int64_t kFastFailThresholdMs = 5;
    static constexpr int64_t kGrabStallSettleMs = 350;
    static constexpr int kReopenErrorThreshold = 10;
    static constexpr int kLogErrorThreshold = 4;
    static constexpr int64_t kLogRateLimitMs = 5000;
    static constexpr int64_t kFastBackoffStepMs = 25;
    static constexpr int64_t kFastBackoffMaxMs = 250;
    static constexpr int64_t kReopenBackoffStepMs = 250;
    static constexpr int64_t kReopenBackoffMaxMs = 1000;
    // Reopen backoff grows linearly for this many attempts, then stays at the maximum.
    static constexpr int kReopenBackoffMaxSteps =
        static_cast<int>(kReopenBackoffMaxMs / kReopenBackoffStepMs);

    void record_success() {
        consecutive_errors_ = 0;
        consecutive_fast_errors_ = 0;
        reopen_attempts_ = 0;
        fatal_since_ms_ = 0;
        has_fatal_since_ = false;
        needs_reopen_ = false;
    }

    bool should_log(int64_t now_ms) {
        if (!has_last_log_ || elapsed_at_least(now_ms, last_log_ms_, kLogRateLimitMs)) {
            has_last_log_ = true;
            last_log_ms_ = now_ms;
            return true;
        }
        return false;
    }

    GrabFailureDecision classify_grab_failure(int64_t now_ms, int64_t elapsed_ms, bool disconnected) {
        const bool fast_fail = (elapsed_ms < kFastFailThresholdMs);
        ++consecutive_errors_;
        consecutive_fast_errors_ = fast_fail ? (consecutive_fast_errors_ + 1) : 0;

        GrabFailureDecision decision{};
        if (disconnected || fast_fail || consecutive_errors_ >= kLogErrorThreshold) {
            decision.should_log = should_log(now_ms);
        }

        if (disconnected ||
            consecutive_fast_errors_ >= kReopenErrorThreshold ||
            consecutive_errors_ >= kReopenErrorThreshold) {
            needs_reopen_ = true;
            decision.action = GrabFailureAction::Reopen;
            decision.should_settle = true;
            return decision;
        }

        decision.should_settle =
            (elapsed_ms >= kGrabStallSettleMs || consecutive_errors_ >= kLogErrorThreshold);

        if (fast_fail) {
            decision.backoff_ms = std::min<int64_t>(
                kFastBackoffMaxMs,
                kFastBackoffStepMs * static_cast<int64_t>(consecutive_fast_errors_));
        }
        return decision;
    }

    ReopenDecision plan_reopen(int64_t now_ms) {
        if (!has_fatal_since_) {
            has_fatal_since_ = true;
            fatal_since_ms_ = now_ms;
        }
        if (reopen_attempts_ >= kMaxReopenAttempts ||
            elapsed_at_least(now_ms, fatal_since_ms_, kMaxFatalWindowMs)) {
            return ReopenDecision{ReopenAction::FatalExit, 0};
        }

        const int64_t step =
            static_cast<int64_t>(std::min(reopen_attempts_ + 1, kReopenBackoffMaxSteps));
        const int64_t backoff_ms = std::min<int64_t>(kReopenBackoffMaxMs, kReopenBackoffStepMs * step);
        return ReopenDecision{ReopenAction::Reopen, backoff_ms};
    }

    void record_reopen_success() {
        ++reopen_attempts_;
        // Keep reopen_attempts_ and fatal_since_ms_ until a grab succeeds to bound reopen-then-fail loops.
        needs_reopen_ = false;
        consecutive_errors_ = 0;
        consecutive_fast_errors_ = 0;
    }

    bool record_reopen_failure(int64_t now_ms) {
        ++reopen_attempts_;
        needs_reopen_ = true;
        return should_log(now_ms);
    }

    bool needs_reopen() const { return needs_reopen_; }
    int consecutive_errors() const { return consecutive_errors_; }
    int consecutive_fast_errors() const { return consecutive_fast_errors_; }
    int reopen_attempts() const { return reopen_attempts_; }

private:
    static constexpr bool elapsed_at_least(int64_t now_ms, int64_t since_ms, int64_t threshold_ms) {
        if (now_ms < since_ms) {
            return false;
        }
        const uint64_t delta =
            static_cast<uint64_t>(now_ms) - static_cast<uint64_t>(since_ms);
        return delta >= static_cast<uint64_t>(threshold_ms);
    }

    int consecutive_errors_ = 0;
    int consecutive_fast_errors_ = 0;
    int reopen_attempts_ = 0;
    int64_t fatal_since_ms_ = 0;
    int64_t last_log_ms_ = 0;
    bool has_fatal_since_ = false;
    bool has_last_log_ = false;
    bool needs_reopen_ = false;
};

} // namespace acam
