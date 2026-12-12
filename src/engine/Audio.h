// Audio buffers and file I/O.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace stm {

struct Audio {
    int sampleRate = 44100;
    std::vector<std::vector<float>> channels;   // planar

    int channelCount() const { return static_cast<int>(channels.size()); }
    size_t frames() const { return channels.empty() ? 0 : channels[0].size(); }
    double seconds() const { return sampleRate > 0 ? double(frames()) / sampleRate : 0.0; }
    bool empty() const { return frames() == 0; }

    static Audio silent(int channels, size_t frames, int sampleRate);
    std::vector<float> mono() const;
    Audio slice(size_t start, size_t count) const;   // zero-pads past the end
    void mixIn(const Audio& other, float gain = 1.0f);
    float peak() const;
};

enum class SampleFormat { Pcm16, Pcm24, Float32 };

// WAV is decoded everywhere; on Windows, Media Foundation adds MP3, FLAC,
// AAC/M4A, WMA and anything else the system has a decoder for.
bool loadAudio(const std::string& utf8Path, Audio& out, std::string* error = nullptr);
bool writeWav(const std::string& utf8Path, const Audio& audio,
              SampleFormat format = SampleFormat::Pcm24, std::string* error = nullptr);

// Band-limited (windowed-sinc) sample rate conversion.
Audio resample(const Audio& in, int targetRate);
// Converts to stereo: mono is duplicated, extra channels are folded down.
Audio toStereo(const Audio& in);

// UTF-8 path helpers that work on Windows and elsewhere.
bool makeDirectories(const std::string& utf8Path);
bool fileExists(const std::string& utf8Path);
// Size and modification time, for noticing that a file changed; empty if absent.
std::string fileSignature(const std::string& utf8Path);
std::string joinPath(const std::string& a, const std::string& b);
std::string fileStem(const std::string& path);
std::string parentPath(const std::string& path);
bool writeTextFile(const std::string& utf8Path, const std::string& text);
bool readTextFile(const std::string& utf8Path, std::string& out);
bool writeBinaryFile(const std::string& utf8Path, const std::vector<std::uint8_t>& data);

} // namespace stm

namespace stm {
// The folder holding the running executable (models/ sits beside it).
std::string executableDirectory();
// Audio files in a folder (non-recursive), sorted.
std::vector<std::string> listAudioFiles(const std::string& folder);
}
