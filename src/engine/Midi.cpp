#include "Midi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace stm {

namespace {
void varLen(std::vector<std::uint8_t>& b, std::uint32_t v) {
    std::uint8_t tmp[5]; int n = 0;
    tmp[n++] = v & 0x7F;
    while (v >>= 7) tmp[n++] = static_cast<std::uint8_t>((v & 0x7F) | 0x80);
    while (n) b.push_back(tmp[--n]);
}
void be32(std::vector<std::uint8_t>& b, std::uint32_t v) { for (int i = 3; i >= 0; --i) b.push_back(static_cast<std::uint8_t>(v >> (i * 8))); }
void be16(std::vector<std::uint8_t>& b, std::uint16_t v) { b.push_back(static_cast<std::uint8_t>(v >> 8)); b.push_back(static_cast<std::uint8_t>(v)); }

struct Note { std::uint32_t on, off; std::uint8_t note, vel, ch; };

void track(std::vector<std::uint8_t>& file, const std::vector<std::uint8_t>& body) {
    file.insert(file.end(), { 'M', 'T', 'r', 'k' });
    be32(file, static_cast<std::uint32_t>(body.size()));
    file.insert(file.end(), body.begin(), body.end());
}

void metaName(std::vector<std::uint8_t>& b, const std::string& name) {
    varLen(b, 0); b.push_back(0xFF); b.push_back(0x03);
    varLen(b, static_cast<std::uint32_t>(name.size()));
    b.insert(b.end(), name.begin(), name.end());
}

std::vector<std::uint8_t> notesTrack(const std::string& name, std::vector<Note> notes) {
    std::vector<std::uint8_t> b;
    metaName(b, name);
    struct Ev { std::uint32_t t; bool on; Note n; };
    std::vector<Ev> ev;
    for (const auto& n : notes) { ev.push_back({ n.on, true, n }); ev.push_back({ std::max(n.off, n.on + 1), false, n }); }
    std::stable_sort(ev.begin(), ev.end(), [](const Ev& a, const Ev& c) { return a.t < c.t || (a.t == c.t && !a.on && c.on); });
    std::uint32_t last = 0;
    for (const auto& e : ev) {
        varLen(b, e.t - last); last = e.t;
        b.push_back(static_cast<std::uint8_t>((e.on ? 0x90 : 0x80) | e.n.ch));
        b.push_back(e.n.note);
        b.push_back(e.on ? e.n.vel : 0);
    }
    varLen(b, 0); b.push_back(0xFF); b.push_back(0x2F); b.push_back(0);
    return b;
}
} // namespace

bool writeEventMidi(const std::string& path, const EventMap& map, const MidiOptions& o, std::string* err) {
    const int ppq = 480;
    const double bpm = o.bpm > 0 ? o.bpm : 120.0;
    // With a tracked beat grid, time maps through the beats (so a drifting
    // performance lands on the grid); otherwise through the constant tempo.
    auto toTicks = [&](double sec) -> double {
        if (o.beats.size() >= 2) {
            const auto& b = o.beats;
            if (sec <= b.front()) return (sec - b.front()) / (b[1] - b[0]) * ppq + 0.0;
            for (size_t i = 0; i + 1 < b.size(); ++i)
                if (sec < b[i + 1]) return (i + (sec - b[i]) / (b[i + 1] - b[i])) * ppq;
            const double last = b.back() - b[b.size() - 2];
            return (b.size() - 1 + (sec - b.back()) / last) * ppq;
        }
        return sec * bpm / 60.0 * ppq;
    };
    const double offset = o.beats.size() >= 2 ? std::max(0.0, -toTicks(0.0)) : 0.0;
    auto q = [&](double ticks) {
        if (o.quantiseBeats > 0) { const double g = o.quantiseBeats * ppq; ticks = std::round(ticks / g) * g; }
        return static_cast<std::uint32_t>(std::max(0.0, ticks + offset));
    };

    float minDb = 0, maxDb = -120;
    for (const auto& e : map.events) { minDb = std::min(minDb, e.peakDb); maxDb = std::max(maxDb, e.peakDb); }

    std::vector<std::vector<Note>> perTrack(o.trackPerCluster ? map.clusters.size() : 1);
    for (const auto& e : map.events) {
        if (e.cluster < 0 || e.cluster >= static_cast<int>(map.clusters.size())) continue;
        const auto& c = map.clusters[e.cluster];
        if (!c.include) continue;
        Note n;
        n.on = q(toTicks(e.time));
        n.off = std::max(n.on + 1, static_cast<std::uint32_t>(toTicks(e.time + std::max(0.03, e.duration * 0.9)) + offset));
        const bool drum = o.drumChannelForUnpitched && c.pitchHz <= 0;
        n.ch = drum ? 9 : static_cast<std::uint8_t>(std::min(8, e.cluster % 9));
        int note = c.midiNote;
        if (!drum && e.pitchHz > 0) note = static_cast<int>(std::lround(69 + 12 * std::log2(e.pitchHz / 440.0)));
        n.note = static_cast<std::uint8_t>(std::clamp(note, 0, 127));
        const float norm = maxDb > minDb ? (e.peakDb - std::max(minDb, maxDb - 40)) / (maxDb - std::max(minDb, maxDb - 40)) : 1.0f;
        n.vel = static_cast<std::uint8_t>(o.velocityFromLevel ? std::clamp(static_cast<int>(20 + 107 * std::clamp(norm, 0.0f, 1.0f)), 1, 127) : 100);
        perTrack[o.trackPerCluster ? e.cluster : 0].push_back(n);
    }

    std::vector<std::uint8_t> file = { 'M', 'T', 'h', 'd' };
    be32(file, 6); be16(file, 1);
    be16(file, static_cast<std::uint16_t>(perTrack.size() + 1)); be16(file, ppq);
    std::vector<std::uint8_t> tempo;
    metaName(tempo, "tempo");
    const std::uint32_t usPerBeat = static_cast<std::uint32_t>(60000000.0 / bpm);
    varLen(tempo, 0); tempo.insert(tempo.end(), { 0xFF, 0x51, 0x03,
        static_cast<std::uint8_t>(usPerBeat >> 16), static_cast<std::uint8_t>(usPerBeat >> 8), static_cast<std::uint8_t>(usPerBeat) });
    varLen(tempo, 0); tempo.insert(tempo.end(), { 0xFF, 0x58, 0x04, 4, 2, 24, 8 });
    varLen(tempo, 0); tempo.insert(tempo.end(), { 0xFF, 0x2F, 0x00 });
    track(file, tempo);
    for (size_t i = 0; i < perTrack.size(); ++i)
        track(file, notesTrack(o.trackPerCluster ? map.clusters[i].name : "events", perTrack[i]));
    if (!writeBinaryFile(path, file)) { if (err) *err = "could not write " + path; return false; }
    return true;
}

} // namespace stm
