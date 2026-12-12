// Standard MIDI file export of the event map.
#pragma once

#include "Events.h"

#include <string>
#include <vector>

namespace stm {

struct MidiOptions {
    float bpm = 120.0f;
    bool trackPerCluster = true;
    bool drumChannelForUnpitched = true;
    bool velocityFromLevel = true;
    float quantiseBeats = 0.0f;   // 0 = off, else grid in beats (0.25 = 16ths)
    std::vector<double> beats;    // when given, quantise to the tracked beat grid
};

bool writeEventMidi(const std::string& path, const EventMap& map, const MidiOptions& options,
                    std::string* error);

} // namespace stm
