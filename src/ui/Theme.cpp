#include "Theme.h"

namespace acm::ui {

Theme& theme() {
    static Theme instance;
    return instance;
}

Colour Theme::stemColour(const std::string& stem) const {
    if (stem == "vocals") return Colour::fromHex(0xFF8A6B);   // coral
    if (stem == "drums")  return Colour::fromHex(0xE9A13B);   // amber
    if (stem == "bass")   return Colour::fromHex(0xA98BF0);   // violet
    if (stem == "guitar") return Colour::fromHex(0x8FE07A);   // mint
    if (stem == "piano")  return Colour::fromHex(0x6BB6F0);   // sky
    if (stem == "other")  return Colour::fromHex(0x3FE0C0);   // teal
    return Colour::fromHex(0x9AA6B2);
}

Colour Theme::paletteColour(int i) const {
    static const unsigned hex[] = { 0x3FE0C0, 0xE9A13B, 0xA98BF0, 0xFF8A6B, 0x6BB6F0, 0x8FE07A,
                                    0xF06BB6, 0xE9E03B, 0x5FD9D9, 0xC08B5F, 0x9A9AF0, 0xF0A0A0 };
    return Colour::fromHex(hex[((i % 12) + 12) % 12]);
}

Colour Theme::meterColour(float level) const {
    // Thresholds in linear amplitude: -12 dBFS and -3 dBFS, where a performer
    // starts caring and where they start worrying.
    constexpr float midThreshold = 0.25f;
    constexpr float highThreshold = 0.71f;

    if (level < midThreshold) return meterLow;
    if (level < highThreshold)
        return gfx::lerp(meterLow, meterMid, (level - midThreshold) / (highThreshold - midThreshold));
    return gfx::lerp(meterMid, meterHigh,
                     clampValue((level - highThreshold) / (1.0f - highThreshold), 0.0f, 1.0f));
}

void registerThemeFonts(gfx::FontAtlas& atlas, float uiScale) {
    Theme& t = theme();

    const float scale = clampValue(uiScale, 0.75f, 3.0f);
    t.scale = scale;

    // Segoe UI is on every Windows 10 install; Consolas is the numeric face,
    // because parameter values in a proportional font jitter as they change.
    t.fontUi = atlas.addFont("Segoe UI", 13.0f * scale, false, false);
    t.fontUiBold = atlas.addFont("Segoe UI", 13.0f * scale, true, false);
    t.fontSmall = atlas.addFont("Segoe UI", 11.0f * scale, false, false);
    t.fontMono = atlas.addFont("Consolas", 12.0f * scale, false, true);
    t.fontTitle = atlas.addFont("Segoe UI", 17.0f * scale, true, false);

    // Metrics scale with the fonts, so the whole interface tracks display DPI
    // rather than only the text.
    //
    // Scaled from a pristine set of defaults rather than multiplied in place: a
    // display change re-registers the fonts, and multiplying what is already
    // scaled compounds - two moves between monitors and every row is twice the
    // height it should be.
    const Theme design;
    t.cornerRadius = design.cornerRadius * scale;
    t.cornerRadiusLarge = design.cornerRadiusLarge * scale;
    t.rowHeight = design.rowHeight * scale;
    t.smallRowHeight = design.smallRowHeight * scale;
    t.padding = design.padding * scale;
    t.smallPadding = design.smallPadding * scale;
    t.portRadius = design.portRadius * scale;
    t.nodeHeaderHeight = design.nodeHeaderHeight * scale;
    t.nodeMinWidth = design.nodeMinWidth * scale;
    t.scrollBarWidth = design.scrollBarWidth * scale;
    t.cableThickness = design.cableThickness * scale;
}

} // namespace acm::ui
