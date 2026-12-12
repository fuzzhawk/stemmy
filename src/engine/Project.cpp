#include "Project.h"
#include "Json.h"

namespace stm {

namespace {
void writePost(JsonWriter& w, const PostSettings& p) {
    w.beginObject();
    w.field("maskIterations", p.maskIterations).field("residual", std::string(residualName(p.residual)));
    w.key("stems").beginObject();
    for (const auto& [name, s] : p.stems) {
        w.key(name).beginObject()
            .field("enabled", s.enabled).field("gainDb", double(s.gainDb))
            .field("maskExponent", double(s.maskExponent)).field("maskAmount", double(s.maskAmount))
            .field("bleedThreshold", double(s.bleedThreshold)).field("bleedReductionDb", double(s.bleedReductionDb))
            .field("lowCutHz", double(s.lowCutHz)).field("highCutHz", double(s.highCutHz))
            .field("gateDb", double(s.gateDb)).field("gateReleaseMs", double(s.gateReleaseMs))
            .endObject();
    }
    w.endObject().endObject();
}

void readPost(const JsonValue& v, PostSettings& p) {
    p.maskIterations = static_cast<int>(v.numOr("maskIterations", p.maskIterations));
    const std::string r = v.strOr("residual", residualName(p.residual));
    p.residual = r == "discard" ? ResidualMode::Discard : r == "stem" ? ResidualMode::OwnStem : ResidualMode::ToOther;
    for (const auto& [name, sv] : v["stems"].object) {
        StemParams& s = p.stems[name];
        s.enabled = sv.boolOr("enabled", s.enabled);
        s.gainDb = static_cast<float>(sv.numOr("gainDb", s.gainDb));
        s.maskExponent = static_cast<float>(sv.numOr("maskExponent", s.maskExponent));
        s.maskAmount = static_cast<float>(sv.numOr("maskAmount", s.maskAmount));
        s.bleedThreshold = static_cast<float>(sv.numOr("bleedThreshold", s.bleedThreshold));
        s.bleedReductionDb = static_cast<float>(sv.numOr("bleedReductionDb", s.bleedReductionDb));
        s.lowCutHz = static_cast<float>(sv.numOr("lowCutHz", s.lowCutHz));
        s.highCutHz = static_cast<float>(sv.numOr("highCutHz", s.highCutHz));
        s.gateDb = static_cast<float>(sv.numOr("gateDb", s.gateDb));
        s.gateReleaseMs = static_cast<float>(sv.numOr("gateReleaseMs", s.gateReleaseMs));
    }
}
} // namespace

std::string settingsToJson(const SeparationSettings& s, const EventSettings& e, const LayerSettings& l) {
    JsonWriter w;
    w.beginObject().field("stemmy", 1);
    w.key("stems").beginArray();
    for (const auto& n : s.stems) w.value(n);
    w.endArray();
    w.key("inference").beginObject()
        .field("quality", std::string(qualityName(s.inference.quality)))
        .field("ensemble", std::string(s.inference.ensemble == EnsembleMode::Specialists ? "specialists" : "average"))
        .field("shifts", s.inference.shiftsOverride).field("overlap", double(s.inference.overlapOverride))
        .field("device", s.inference.device).endObject();
    w.key("post"); writePost(w, s.post);
    w.field("overrideCrossfadeMs", double(s.overrideCrossfadeMs));
    w.key("overrides").beginArray();
    for (const auto& o : s.overrides) {
        w.beginObject().field("label", o.label).field("start", o.start).field("end", o.end).field("enabled", o.enabled);
        w.key("post"); writePost(w, o.post);
        w.endObject();
    }
    w.endArray();
    w.key("events").beginObject()
        .field("sensitivity", double(e.sensitivity)).field("minGapMs", double(e.minGapMs))
        .field("clusters", e.clusters).field("maxClusters", e.maxClusters)
        .field("maxLengthMs", double(e.maxLengthMs)).field("tailDb", double(e.tailDb))
        .field("normalise", e.normalise).field("clipsPerCluster", e.clipsPerCluster).endObject();
    w.key("layers").beginObject()
        .field("components", l.components).field("iterations", l.iterations)
        .field("maskExponent", double(l.maskExponent)).endObject();
    w.endObject();
    return w.str();
}

bool settingsFromJson(const std::string& json, SeparationSettings& s, EventSettings& e, LayerSettings& l,
                      std::string* err) {
    JsonValue v;
    if (!parseJson(json, v, err)) return false;
    if (v.has("stems")) {
        s.stems.clear();
        for (const auto& n : v["stems"].array) s.stems.push_back(n.str);
    }
    const auto& inf = v["inference"];
    const std::string q = inf.strOr("quality", qualityName(s.inference.quality));
    s.inference.quality = q == "draft" ? Quality::Draft : q == "high" ? Quality::High
                        : q == "extreme" ? Quality::Extreme : Quality::Highest;
    s.inference.ensemble = inf.strOr("ensemble", "specialists") == "average" ? EnsembleMode::AverageAll : EnsembleMode::Specialists;
    s.inference.shiftsOverride = static_cast<int>(inf.numOr("shifts", s.inference.shiftsOverride));
    s.inference.overlapOverride = static_cast<float>(inf.numOr("overlap", s.inference.overlapOverride));
    s.inference.device = static_cast<int>(inf.numOr("device", s.inference.device));
    if (v.has("post")) readPost(v["post"], s.post);
    s.overrideCrossfadeMs = static_cast<float>(v.numOr("overrideCrossfadeMs", s.overrideCrossfadeMs));
    if (v.has("overrides")) {
        s.overrides.clear();
        for (const auto& o : v["overrides"].array) {
            SectionOverride so;
            so.label = o.strOr("label", "");
            so.start = o.numOr("start", 0);
            so.end = o.numOr("end", 0);
            so.enabled = o.boolOr("enabled", true);
            so.post = s.post;
            readPost(o["post"], so.post);
            s.overrides.push_back(so);
        }
    }
    const auto& ev = v["events"];
    e.sensitivity = static_cast<float>(ev.numOr("sensitivity", e.sensitivity));
    e.minGapMs = static_cast<float>(ev.numOr("minGapMs", e.minGapMs));
    e.clusters = static_cast<int>(ev.numOr("clusters", e.clusters));
    e.maxClusters = static_cast<int>(ev.numOr("maxClusters", e.maxClusters));
    e.maxLengthMs = static_cast<float>(ev.numOr("maxLengthMs", e.maxLengthMs));
    e.tailDb = static_cast<float>(ev.numOr("tailDb", e.tailDb));
    e.normalise = ev.boolOr("normalise", e.normalise);
    e.clipsPerCluster = static_cast<int>(ev.numOr("clipsPerCluster", e.clipsPerCluster));
    const auto& lv = v["layers"];
    l.components = static_cast<int>(lv.numOr("components", l.components));
    l.iterations = static_cast<int>(lv.numOr("iterations", l.iterations));
    l.maskExponent = static_cast<float>(lv.numOr("maskExponent", l.maskExponent));
    return true;
}

} // namespace stm
