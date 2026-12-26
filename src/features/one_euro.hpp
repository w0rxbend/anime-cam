#pragma once

// 1-Euro adaptive low-pass filter (Casiez, Roussel, Vogel 2012): heavy smoothing
// while the signal is still, almost no lag while it moves fast. Double precision
// so that pixel coordinates in the thousands keep sub-1e-6 resolution.

#include <cmath>

namespace acam {

class OneEuroFilter {
public:
    OneEuroFilter() = default;
    OneEuroFilter(double min_cutoff_hz, double beta, double d_cutoff_hz = 1.0) {
        set_params(min_cutoff_hz, beta, d_cutoff_hz);
    }

    // min_cutoff_hz: cutoff at rest (lower = steadier, more lag).
    // beta: cutoff increase per unit of signal speed (units/second).
    // d_cutoff_hz: cutoff of the speed estimate.
    // Non-finite or out-of-range values keep the previous setting.
    void set_params(double min_cutoff_hz, double beta, double d_cutoff_hz = 1.0) {
        if (std::isfinite(min_cutoff_hz) && min_cutoff_hz > 0.0) {
            min_cutoff_ = min_cutoff_hz;
        }
        if (std::isfinite(beta) && beta >= 0.0) {
            beta_ = beta;
        }
        if (std::isfinite(d_cutoff_hz) && d_cutoff_hz > 0.0) {
            d_cutoff_ = d_cutoff_hz;
        }
    }

    void reset() {
        initialized_ = false;
        x_hat_ = 0.0;
        dx_hat_ = 0.0;
    }

    // Restart from a known value with zero speed.
    void reset(double x) {
        initialized_ = std::isfinite(x);
        x_hat_ = initialized_ ? x : 0.0;
        dx_hat_ = 0.0;
    }

    bool initialized() const { return initialized_; }
    double value() const { return x_hat_; }
    double speed() const { return dx_hat_; }

    // Shift the internal state without disturbing the speed estimate (used for
    // angle unwrapping).
    void offset(double delta) {
        if (initialized_ && std::isfinite(delta)) {
            x_hat_ += delta;
        }
    }

    // Feed one sample taken dt_sec after the previous one. A non-finite sample
    // or a non-positive / non-finite dt leaves the state untouched and returns
    // the current estimate.
    double filter(double x, double dt_sec) {
        if (!std::isfinite(x)) {
            return x_hat_;
        }
        if (!initialized_) {
            reset(x);
            return x_hat_;
        }
        if (!std::isfinite(dt_sec) || dt_sec <= 0.0) {
            return x_hat_;
        }
        const double dx = (x - x_hat_) / dt_sec;
        dx_hat_ += alpha(d_cutoff_, dt_sec) * (dx - dx_hat_);
        const double cutoff = min_cutoff_ + beta_ * std::fabs(dx_hat_);
        x_hat_ += alpha(cutoff, dt_sec) * (x - x_hat_);
        if (!std::isfinite(x_hat_) || !std::isfinite(dx_hat_)) {
            reset(x);
        }
        return x_hat_;
    }

private:
    static double alpha(double cutoff_hz, double dt_sec) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        const double tau = 1.0 / (kTwoPi * cutoff_hz);
        return 1.0 / (1.0 + tau / dt_sec);
    }

    double min_cutoff_ = 1.0;
    double beta_ = 0.0;
    double d_cutoff_ = 1.0;
    bool initialized_ = false;
    double x_hat_ = 0.0;
    double dx_hat_ = 0.0;
};

} // namespace acam
