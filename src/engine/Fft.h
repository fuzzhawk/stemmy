// Complex radix-2 FFT and a real-signal STFT on top of it.
#pragma once

#include <complex>
#include <vector>

namespace stm {

using cf = std::complex<float>;

class Fft {
public:
    explicit Fft(int n = 0) { resize(n); }
    void resize(int n);
    int size() const noexcept { return n_; }
    // In place. inverse() is unscaled (caller divides by n).
    void forward(cf* data) const { run(data, false); }
    void inverse(cf* data) const { run(data, true); }

private:
    void run(cf* data, bool inverse) const;
    int n_ = 0;
    std::vector<cf> twiddle_;
    std::vector<int> rev_;
};

inline bool isPowerOfTwo(int n) { return n > 0 && (n & (n - 1)) == 0; }

// A spectrogram: frames x bins, row-major by frame.
struct Spectrogram {
    int frames = 0;
    int bins = 0;
    std::vector<cf> data;
    cf* frame(int t) { return data.data() + static_cast<size_t>(t) * bins; }
    const cf* frame(int t) const { return data.data() + static_cast<size_t>(t) * bins; }
    cf& at(int t, int f) { return data[static_cast<size_t>(t) * bins + f]; }
    cf at(int t, int f) const { return data[static_cast<size_t>(t) * bins + f]; }
};

// General-purpose STFT used by analysis and post-processing: Hann window,
// centred frames (reflect padding), perfect reconstruction by weighted
// overlap-add.
class Stft {
public:
    Stft(int nfft, int hop);
    int nfft() const noexcept { return nfft_; }
    int hop() const noexcept { return hop_; }
    int bins() const noexcept { return nfft_ / 2 + 1; }
    int framesFor(size_t length) const { return static_cast<int>(length / hop_) + 1; }

    Spectrogram forward(const float* x, size_t length) const;
    std::vector<float> inverse(const Spectrogram& s, size_t length) const;
    // Frame-at-a-time access, for processing that cannot afford whole
    // spectrograms in memory. `out`/`in` hold bins() values.
    void analyseFrame(const float* x, size_t length, int t, cf* out) const;
    // Overlap-adds one frame into an accumulator created by makeAccumulator().
    struct Accumulator { std::vector<float> acc, norm; size_t length = 0; };
    Accumulator makeAccumulator(size_t length) const;
    void synthesiseFrame(const cf* in, int t, Accumulator& a) const;
    std::vector<float> finish(const Accumulator& a) const;
    // Magnitudes only, frames x bins.
    std::vector<float> magnitude(const float* x, size_t length, int& outFrames) const;

private:
    int nfft_, hop_;
    Fft fft_;
    std::vector<float> window_;
    mutable std::vector<cf> scratch_;
};

} // namespace stm
