// Discrete sound events: onsets, clustering into sound types, one-shot clips.
#pragma once

#include "Audio.h"
#include "Settings.h"

#include <string>
#include <vector>

namespace stm {

struct SoundEvent {
    double time = 0;          // onset, seconds
    double duration = 0;      // until the next onset or the decay end
    int cluster = -1;
    float peakDb = -120;
    float pitchHz = 0;        // 0 when unpitched
    float centroidHz = 0;
    float flatness = 0;
    float quality = 0;        // 0..1, how isolated the hit is (for picking clips)
    std::vector<float> features;
};

struct EventCluster {
    int id = 0;
    std::string name;        // "kick-like", "hat-like", "tonal A3"...
    int count = 0;
    int representative = -1; // index into events
    float centroidHz = 0;
    float pitchHz = 0;
    float meanDb = -120;
    float meanDuration = 0;
    int midiNote = 60;
    bool include = true;
};

struct EventMap {
    std::string source = "mix";
    std::vector<SoundEvent> events;
    std::vector<EventCluster> clusters;
};

void detectEvents(const Audio& source, const EventSettings& settings, EventMap& out);
// Re-clusters existing events with a new count (0 = automatic).
void clusterEvents(EventMap& map, const EventSettings& settings);

// Writes <folder>/<cluster>/<name>_NNN.wav for every included cluster, plus
// <folder>/<cluster>/best.wav and <folder>/oneshots.json. Returns clip count.
int exportOneShots(const Audio& source, const EventMap& map, const EventSettings& settings,
                   const std::string& folder, SampleFormat format, std::string* error);

// The audio of one event, trimmed and faded as it would be exported.
Audio extractClip(const Audio& source, const SoundEvent& e, const EventSettings& settings);

} // namespace stm
