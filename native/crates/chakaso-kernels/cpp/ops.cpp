// Element-wise and row-wise kernels: RMSNorm, GELU, rotary positions, cross-entropy, AdamW.
// Each one is the float32 counterpart of a line in src/chakaso/training/decoder.py or of the torch
// operator it calls, and says which.

#include <cmath>
#include <cstdint>
#include <limits>

#include "chakaso_kernels.h"

namespace {
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
}  // namespace

// decoder.RMSNorm.forward: values * (mean(values^2) + eps).rsqrt() * weight
extern "C" void ck_rmsnorm_forward(const float* x, const float* w, float* out, float* rstd, int64_t rows,
                                   int64_t d, float eps) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * d;
        float* yr = out + r * d;
        double ss = 0.0;
        for (int64_t i = 0; i < d; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        const float s = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + eps);
        if (rstd) rstd[r] = s;
        for (int64_t i = 0; i < d; ++i) yr[i] = xr[i] * s * w[i];
    }
}

// y = x * r * w with r = (mean(x^2) + eps)^-1/2:
//   dx = r * (dy * w) - (r^3 / d) * x * sum(dy * w * x),   dw += dy * x * r
extern "C" void ck_rmsnorm_backward(const float* dout, const float* x, const float* w, const float* rstd,
                                    float* dx, float* dw, int64_t rows, int64_t d) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* g = dout + r * d;
        const float* xr = x + r * d;
        float* dxr = dx + r * d;
        const float s = rstd[r];
        double dot = 0.0;
        for (int64_t i = 0; i < d; ++i) dot += static_cast<double>(g[i]) * w[i] * xr[i];
        const float coef = static_cast<float>(dot) * s * s * s / static_cast<float>(d);
        for (int64_t i = 0; i < d; ++i) {
            dxr[i] = s * g[i] * w[i] - coef * xr[i];
            if (dw) dw[i] += g[i] * xr[i] * s;
        }
    }
}

// torch.nn.functional.gelu (approximate='none')
extern "C" void ck_gelu_forward(const float* x, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * kInvSqrt2));
}

extern "C" void ck_gelu_backward(const float* x, const float* dout, float* dx, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        const float cdf = 0.5f * (1.0f + std::erf(v * kInvSqrt2));
        const float pdf = kInvSqrt2Pi * std::exp(-0.5f * v * v);
        dx[i] = dout[i] * (cdf + v * pdf);
    }
}

// decoder.rope_angles + decoder.apply_rotary. Angles are computed in float32 exactly as torch does:
// scale_i = theta ** (i / pairs) and angle = float(position) / scale_i.
extern "C" void ck_rope(float* x, const int64_t* positions, int64_t tokens, int64_t heads, int64_t head_dim,
                        int64_t stride, float theta, int inverse) {
    const int64_t pairs = head_dim / 2;
    float scales[512];
    for (int64_t i = 0; i < pairs && i < 512; ++i)
        scales[i] = std::pow(theta, static_cast<float>(i) / static_cast<float>(pairs));
    const float sign = inverse ? -1.0f : 1.0f;
    for (int64_t t = 0; t < tokens; ++t) {
        const float pos = static_cast<float>(positions[t]);
        float cs[512];
        float sn[512];
        for (int64_t i = 0; i < pairs; ++i) {
            const float angle = pos / scales[i];
            cs[i] = std::cos(angle);
            sn[i] = sign * std::sin(angle);
        }
        float* row = x + t * stride;
        for (int64_t h = 0; h < heads; ++h) {
            float* v = row + h * head_dim;
            for (int64_t i = 0; i < pairs; ++i) {
                const float e = v[2 * i];
                const float o = v[2 * i + 1];
                v[2 * i] = e * cs[i] - o * sn[i];
                v[2 * i + 1] = o * cs[i] + e * sn[i];
            }
        }
    }
}

// torch.nn.functional.cross_entropy(ignore_index=...), per row, fused with its gradient.
extern "C" void ck_cross_entropy(float* logits, const int64_t* targets, float* losses, int64_t rows,
                                 int64_t vocab, int64_t ignore_index, float grad_scale) {
    for (int64_t r = 0; r < rows; ++r) {
        float* row = logits + r * vocab;
        const int64_t t = targets[r];
        if (t == ignore_index) {
            losses[r] = 0.0f;
            for (int64_t j = 0; j < vocab; ++j) row[j] = 0.0f;
            continue;
        }
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < vocab; ++j) mx = row[j] > mx ? row[j] : mx;
        float lanes[16] = {0};
        int64_t j = 0;
        for (; j + 16 <= vocab; j += 16) {
            for (int l = 0; l < 16; ++l) {
                const float e = ck_fast_exp(row[j + l] - mx);
                row[j + l] = e;
                lanes[l] += e;
            }
        }
        double sum = 0.0;
        for (int l = 0; l < 16; ++l) sum += lanes[l];
        for (; j < vocab; ++j) {
            const float e = ck_fast_exp(row[j] - mx);
            row[j] = e;
            sum += e;
        }
        const float picked = row[t];
        losses[r] = static_cast<float>(std::log(sum) - std::log(static_cast<double>(picked)));
        const float inv = static_cast<float>(1.0 / sum);
        for (int64_t j = 0; j < vocab; ++j) row[j] = row[j] * inv * grad_scale;
        row[t] -= grad_scale;
    }
}

extern "C" void ck_log_prob(const float* logits, const int64_t* targets, float* out, int64_t rows,
                            int64_t vocab) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = logits + r * vocab;
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < vocab; ++j) mx = row[j] > mx ? row[j] : mx;
        double sum = 0.0;
        for (int64_t j = 0; j < vocab; ++j) sum += std::exp(static_cast<double>(row[j] - mx));
        out[r] = static_cast<float>(static_cast<double>(row[targets[r]] - mx) - std::log(sum));
    }
}

// torch.optim.AdamW (single-tensor path, amsgrad=False, maximize=False).
extern "C" void ck_adamw(float* param, const float* grad, float* m, float* v, int64_t n, float lr, float beta1,
                         float beta2, float eps, float weight_decay, int64_t step) {
    const float decay = 1.0f - lr * weight_decay;
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(step));
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(step));
    const float step_size = static_cast<float>(lr / bc1);
    const float bc2_sqrt = static_cast<float>(std::sqrt(bc2));
    for (int64_t i = 0; i < n; ++i) {
        const float g = grad[i];
        float p = param[i] * decay;
        const float mi = m[i] + (1.0f - beta1) * (g - m[i]);
        const float vi = v[i] * beta2 + (1.0f - beta2) * g * g;
        m[i] = mi;
        v[i] = vi;
        const float denom = std::sqrt(vi) / bc2_sqrt + eps;
        p -= step_size * mi / denom;
        param[i] = p;
    }
}

extern "C" void ck_quantize_i8(const float* x, int8_t* out, float* scale, int64_t n) {
    float mx = 0.0f;
    for (int64_t i = 0; i < n; ++i) mx = std::fabs(x[i]) > mx ? std::fabs(x[i]) : mx;
    const float s = mx > 0.0f ? mx / 127.0f : 1.0f;
    const float inv = 1.0f / s;
    for (int64_t i = 0; i < n; ++i) {
        float q = std::nearbyint(x[i] * inv);
        q = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
        out[i] = static_cast<int8_t>(q);
    }
    *scale = s;
}
