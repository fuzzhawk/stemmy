#include "Fft.h"

#include <cmath>
#include <stdexcept>

namespace stm {

static constexpr double kPi = 3.14159265358979323846;

void Fft::resize(int n) {
    n_ = n;
    if (n <= 0) return;
    if (!isPowerOfTwo(n)) throw std::invalid_argument("FFT size must be a power of two");
    twiddle_.resize(n / 2);
    for (int i = 0; i < n / 2; ++i)
        twiddle_[i] = cf(static_cast<float>(std::cos(-2.0 * kPi * i / n)),
                         static_cast<float>(std::sin(-2.0 * kPi * i / n)));
    rev_.resize(n);
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
        rev_[i] = r;
    }
}

void Fft::run(cf* a, bool inverse) const {
    const int n = n_;
    for (int i = 0; i < n; ++i)
        if (i < rev_[i]) std::swap(a[i], a[rev_[i]]);
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len / 2, step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                cf w = twiddle_[j * step];
                if (inverse) w = std::conj(w);
                const cf u = a[i + j], v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
            }
        }
    }
}

Stft::Stft(int nfft, int hop) : nfft_(nfft), hop_(hop), fft_(nfft), window_(nfft) {
    for (int i = 0; i < nfft; ++i)
        window_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / nfft));
}

static inline long reflectIndex(long i, long n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

void Stft::analyseFrame(const float* x, size_t length, int t, cf* out) const {
    scratch_.resize(nfft_);
    const long half = nfft_ / 2, n = static_cast<long>(length);
    const long start = static_cast<long>(t) * hop_ - half;
    for (int i = 0; i < nfft_; ++i) {
        const long idx = start + i;
        const float v = n > 0 ? x[(idx >= 0 && idx < n) ? idx : reflectIndex(idx, n)] : 0.0f;
        scratch_[i] = cf(v * window_[i], 0.0f);
    }
    fft_.forward(scratch_.data());
    for (int f = 0; f < bins(); ++f) out[f] = scratch_[f];
}

Stft::Accumulator Stft::makeAccumulator(size_t length) const {
    Accumulator a;
    a.length = length;
    const size_t total = static_cast<size_t>(framesFor(length) - 1) * hop_ + nfft_;
    a.acc.assign(total, 0.0f);
    a.norm.assign(total, 0.0f);
    return a;
}

void Stft::synthesiseFrame(const cf* in, int t, Accumulator& a) const {
    scratch_.resize(nfft_);
    const int B = bins();
    for (int f = 0; f < B; ++f) scratch_[f] = in[f];
    for (int f = B; f < nfft_; ++f) scratch_[f] = std::conj(in[nfft_ - f]);
    fft_.inverse(scratch_.data());
    const float scale = 1.0f / nfft_;
    const size_t off = static_cast<size_t>(t) * hop_;
    for (int i = 0; i < nfft_; ++i) {
        a.acc[off + i] += scratch_[i].real() * scale * window_[i];
        a.norm[off + i] += window_[i] * window_[i];
    }
}

std::vector<float> Stft::finish(const Accumulator& a) const {
    std::vector<float> out(a.length, 0.0f);
    const size_t half = nfft_ / 2;
    for (size_t i = 0; i < a.length; ++i) {
        const size_t j = i + half;
        if (j < a.acc.size() && a.norm[j] > 1e-8f) out[i] = a.acc[j] / a.norm[j];
    }
    return out;
}

Spectrogram Stft::forward(const float* x, size_t length) const {
    Spectrogram s;
    s.frames = framesFor(length);
    s.bins = bins();
    s.data.assign(static_cast<size_t>(s.frames) * s.bins, cf{});
    std::vector<cf> buf(nfft_);
    const long half = nfft_ / 2, n = static_cast<long>(length);
    for (int t = 0; t < s.frames; ++t) {
        const long start = static_cast<long>(t) * hop_ - half;
        for (int i = 0; i < nfft_; ++i) {
            const long idx = start + i;
            const float v = n > 0 ? x[(idx >= 0 && idx < n) ? idx : reflectIndex(idx, n)] : 0.0f;
            buf[i] = cf(v * window_[i], 0.0f);
        }
        fft_.forward(buf.data());
        cf* row = s.frame(t);
        for (int f = 0; f < s.bins; ++f) row[f] = buf[f];
    }
    return s;
}

std::vector<float> Stft::inverse(const Spectrogram& s, size_t length) const {
    const long half = nfft_ / 2;
    const size_t total = static_cast<size_t>(s.frames - 1) * hop_ + nfft_;
    std::vector<float> acc(total, 0.0f), norm(total, 0.0f);
    std::vector<cf> buf(nfft_);
    const float scale = 1.0f / nfft_;
    for (int t = 0; t < s.frames; ++t) {
        const cf* row = s.frame(t);
        for (int f = 0; f < s.bins; ++f) buf[f] = row[f];
        for (int f = s.bins; f < nfft_; ++f) buf[f] = std::conj(row[nfft_ - f]);
        fft_.inverse(buf.data());
        const size_t off = static_cast<size_t>(t) * hop_;
        for (int i = 0; i < nfft_; ++i) {
            acc[off + i] += buf[i].real() * scale * window_[i];
            norm[off + i] += window_[i] * window_[i];
        }
    }
    std::vector<float> out(length, 0.0f);
    for (size_t i = 0; i < length; ++i) {
        const size_t j = i + half;
        if (j < total && norm[j] > 1e-8f) out[i] = acc[j] / norm[j];
    }
    return out;
}

std::vector<float> Stft::magnitude(const float* x, size_t length, int& outFrames) const {
    Spectrogram s = forward(x, length);
    outFrames = s.frames;
    std::vector<float> m(s.data.size());
    for (size_t i = 0; i < m.size(); ++i) m[i] = std::abs(s.data[i]);
    return m;
}

} // namespace stm
