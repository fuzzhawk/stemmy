#include "Player.h"

#include <algorithm>
#include <cmath>

namespace stm::app {

Player::Player() {
    meter_[0] = 0.0f;
    meter_[1] = 0.0f;
}

Player::~Player() { close(); }

bool Player::open(std::string& error) {
    device_ = acm::platform::createAudioDevice(acm::platform::AudioBackend::Wasapi);
    acm::platform::AudioDeviceSettings s;
    s.enableInput = false;
    s.blockSize = 512;
    const bool ok = device_->open(s, [this](const float*, int, float* out, int ch, int frames) {
        render(out, ch, frames);
    });
    if (!ok) {
        error = device_->status().error;
        return false;
    }
    deviceRate_ = device_->status().sampleRate > 0 ? device_->status().sampleRate : 48000.0;
    return true;
}

void Player::close() {
    if (device_) device_->close();
    device_.reset();
}

std::string Player::description() const { return device_ ? device_->description() : "no audio device"; }

void Player::setTracks(std::vector<std::shared_ptr<const Audio>> tracks) {
    std::lock_guard<std::mutex> lock(mutex_);
    tracks_ = std::move(tracks);
    gains_.resize(tracks_.size(), 1.0f);
}

void Player::setGain(size_t i, float g) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (i < gains_.size()) gains_[i] = g;
}

size_t Player::trackCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tracks_.size();
}

void Player::play(double from) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int sr = tracks_.empty() ? 44100 : tracks_[0]->sampleRate;
    pos_ = std::max(0.0, from) * sr;
    playing_ = true;
}

void Player::stop() { playing_ = false; }

double Player::position() const { return reportedPos_.load(); }

void Player::seek(double s) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int sr = tracks_.empty() ? 44100 : tracks_[0]->sampleRate;
    pos_ = std::max(0.0, s) * sr;
    reportedPos_ = std::max(0.0, s);
}

void Player::setLoop(double a, double b) {
    std::lock_guard<std::mutex> lock(mutex_);
    loopStart_ = a;
    loopEnd_ = b;
}

void Player::audition(std::shared_ptr<const Audio> clip) {
    std::lock_guard<std::mutex> lock(mutex_);
    clip_ = std::move(clip);
    clipPos_ = 0.0;
    auditionActive_ = clip_ != nullptr;
}

void Player::stopAudition() {
    std::lock_guard<std::mutex> lock(mutex_);
    clip_.reset();
    auditionActive_ = false;
}

static inline float sampleAt(const Audio& a, int ch, double pos) {
    const size_t n = a.frames();
    const size_t i = static_cast<size_t>(pos);
    if (i + 1 >= n) return i < n ? a.channels[std::min(ch, a.channelCount() - 1)][i] : 0.0f;
    const float f = static_cast<float>(pos - double(i));
    const auto& c = a.channels[std::min(ch, a.channelCount() - 1)];
    return c[i] + (c[i + 1] - c[i]) * f;
}

void Player::render(float* out, int channels, int frames) {
    std::fill(out, out + static_cast<size_t>(channels) * frames, 0.0f);
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) return;   // the UI is swapping buffers; one quiet block
    float peak[2] = { 0, 0 };
    if (playing_ && !tracks_.empty()) {
        const int sr = tracks_[0]->sampleRate;
        const double step = sr / deviceRate_;
        const double len = static_cast<double>(tracks_[0]->frames());
        for (int i = 0; i < frames; ++i) {
            if (loopEnd_ > loopStart_ && pos_ >= loopEnd_ * sr) pos_ = loopStart_ * sr;
            if (pos_ >= len) { playing_ = false; break; }
            for (size_t t = 0; t < tracks_.size(); ++t) {
                if (gains_[t] == 0.0f) continue;
                for (int c = 0; c < std::min(channels, 2); ++c)
                    out[i * channels + c] += sampleAt(*tracks_[t], c, pos_) * gains_[t];
            }
            pos_ += step;
        }
        reportedPos_ = pos_ / sr;
    }
    if (clip_) {
        const double step = clip_->sampleRate / deviceRate_;
        const double len = static_cast<double>(clip_->frames());
        for (int i = 0; i < frames && clipPos_ < len; ++i) {
            for (int c = 0; c < std::min(channels, 2); ++c) out[i * channels + c] += sampleAt(*clip_, c, clipPos_);
            clipPos_ += step;
        }
        if (clipPos_ >= len) { clip_.reset(); auditionActive_ = false; }
    }
    for (int i = 0; i < frames; ++i)
        for (int c = 0; c < std::min(channels, 2); ++c) peak[c] = std::max(peak[c], std::fabs(out[i * channels + c]));
    if (channels == 1) peak[1] = peak[0];
    for (int c = 0; c < 2; ++c) meter_[c] = std::max(peak[c], meter_[c].load() * 0.85f);
}

} // namespace stm::app
