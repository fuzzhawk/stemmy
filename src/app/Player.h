// Preview playback through WASAPI: the mixture, the stems with solo and mute,
// or a single clip being auditioned.
#pragma once

#include "engine/Audio.h"
#include "platform/AudioDevice.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace stm::app {

class Player {
public:
    Player();
    ~Player();

    bool open(std::string& error);
    void close();
    std::string description() const;

    // The tracks summed for playback. Replacing them keeps the position.
    void setTracks(std::vector<std::shared_ptr<const Audio>> tracks);
    void setGain(size_t track, float gain);
    size_t trackCount() const;

    void play(double fromSeconds);
    void stop();
    bool playing() const { return playing_.load(); }
    double position() const;
    void seek(double seconds);
    void setLoop(double start, double end);   // end <= start disables

    // Plays a clip once, over whatever was playing.
    void audition(std::shared_ptr<const Audio> clip);
    void stopAudition();
    bool auditioning() const { return auditionActive_.load(); }

    float level(int channel) const { return meter_[channel & 1].load(); }

private:
    void render(float* out, int channels, int frames);

    std::unique_ptr<acm::platform::AudioDevice> device_;
    double deviceRate_ = 48000.0;

    mutable std::mutex mutex_;
    std::vector<std::shared_ptr<const Audio>> tracks_;
    std::vector<float> gains_;
    double pos_ = 0.0;          // in track frames
    std::atomic<bool> playing_{ false };
    double loopStart_ = 0, loopEnd_ = 0;

    std::shared_ptr<const Audio> clip_;
    double clipPos_ = 0.0;
    std::atomic<bool> auditionActive_{ false };

    std::atomic<double> reportedPos_{ 0.0 };
    std::atomic<float> meter_[2];
};

} // namespace stm::app
