#include "App.h"

#include "engine/Midi.h"
#include "engine/Project.h"
#include "platform/FileDialog.h"
#include "ui/Theme.h"

#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace stm::app {

using acm::ui::theme;
using acm::ui::Ui;
using Align = acm::gfx::DrawList::Align;

namespace {

std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

std::string timeLabel(double s) {
    char b[32];
    const int m = static_cast<int>(s / 60);
    std::snprintf(b, sizeof b, "%d:%04.1f", m, s - m * 60);
    return b;
}

// Perceptual-ish colour map for the spectrogram: black, indigo, magenta,
// orange, pale yellow.
std::uint32_t heat(float v) {
    static const float stops[5][3] = { { 0.02f, 0.02f, 0.04f }, { 0.20f, 0.06f, 0.42f }, { 0.72f, 0.16f, 0.48f },
                                       { 0.98f, 0.52f, 0.18f }, { 0.99f, 0.96f, 0.70f } };
    v = std::clamp(v, 0.0f, 1.0f) * 4.0f;
    const int i = std::min(3, static_cast<int>(v));
    const float f = v - i;
    float c[3];
    for (int k = 0; k < 3; ++k) c[k] = stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f;
    return Colour{ c[0], c[1], c[2], 1.0f }.packed();
}

const char* kTabNames[] = { "Stems", "Sections", "Events", "Layers", "Paint", "Output" };

} // namespace

// ---------------------------------------------------------------------------

bool App::initialise(const std::string& fileToOpen) {
    if (!window_.create("stemmy", 1600, 960)) { error_ = "could not create the window"; return false; }
    if (!renderer_.initialise(window_.handle(), window_.width(), window_.height())) {
        error_ = renderer_.errorText();
        return false;
    }
    acm::ui::registerThemeFonts(fonts_, window_.dpiScale());
    if (!fonts_.build()) { error_ = "could not build the font atlas"; return false; }
    fontTexture_ = renderer_.uploadFontAtlas(fonts_);
    fonts_.releasePixels();
    ui_.setFontAtlas(&fonts_);
    ui_.draw().setDefaultTexture(fontTexture_);
    ui_.draw().setWhitePixelUv(fonts_.whitePixelUv());
    ui_.overlay().setDefaultTexture(fontTexture_);
    ui_.overlay().setWhitePixelUv(fonts_.whitePixelUv());
    window_.onResize = [this](int w, int h) { renderer_.resize(w, h); };

    gutter_ = theme().scaled(140.0f);

    std::string err;
    if (!player_.open(err)) ui_.notify("no audio output: " + err, theme().danger, 8.0f);

    modelsDir_ = joinPath(executableDirectory(), "models");
    if (!loadManifest(modelsDir_, models_, &err)) {
        modelNote_ = "no models found in " + modelsDir_ + " - analysis works, separation needs the model pack";
        ui_.notify(modelNote_, theme().warning, 10.0f);
    } else {
        modelNote_ = std::to_string(models_.size()) + " networks";
    }
    for (const auto& s : sixStems()) sep_.post.stem(s);
    if (!fileToOpen.empty()) openFile(fileToOpen);
    return true;
}

void App::shutdown() {
    worker_.cancel();
    player_.close();
    renderer_.shutdown();
    window_.destroy();
}

int App::run() {
    using Clock = std::chrono::steady_clock;
    auto prev = Clock::now();
    while (window_.pumpEvents(input_)) {
        const auto now = Clock::now();
        const float dt = std::clamp(std::chrono::duration<float>(now - prev).count(), 0.0f, 0.1f);
        prev = now;
        frame(dt);
    }
    shutdown();
    return 0;
}

void App::frame(float dt) {
    const Vec2 size{ static_cast<float>(window_.width()), static_cast<float>(window_.height()) };
    if (size.x < 1 || size.y < 1) { ::Sleep(16); return; }
    worker_.service();
    for (const auto& f : input_.droppedFiles) { openFile(f); break; }
    if (postDelay_ > 0) {
        postDelay_ -= dt;
        if (postDelay_ <= 0 && !worker_.busy()) startPost();
        else if (postDelay_ <= 0) postDelay_ = 0.1f;
    }

    ui_.beginFrame(input_, size, dt);
    layout();
    if (!ui_.keyboardCaptured() && ui_.input().keyPressed(acm::ui::key::Space)) {
        if (player_.playing()) player_.stop();
        else player_.play(player_.position());
    }
    ui_.endFrame();
    window_.applyCursor(ui_.cursor());
    renderer_.beginFrame(theme().background);
    renderer_.render(ui_.draw());
    renderer_.render(ui_.overlay());
    renderer_.endFrame(true);
}

void App::layout() {
    const auto& t = theme();
    const Vec2 size = ui_.displaySize();
    const float barH = t.scaled(44), statusH = t.scaled(24), sideW = t.scaled(400);
    toolbar(Rect{ 0, 0, size.x, barH });
    timeline(Rect{ 0, barH, size.x - sideW, size.y - barH - statusH });
    sidePanel(Rect{ size.x - sideW, barH, sideW, size.y - barH - statusH });
    statusBar(Rect{ 0, size.y - statusH, size.x, statusH });
}

Rect App::nextRow(Rect& c, float h) {
    if (h <= 0) h = theme().rowHeight;
    Rect r{ c.x, c.y, c.width, h };
    c.y += h + theme().smallPadding;
    return r;
}

bool App::slider(const char* id, Rect& cursor, const char* label, float& v, float lo, float hi,
                 const char* format, bool logScale, float def) {
    const auto& t = theme();
    const Rect row = nextRow(cursor);
    const float labelW = row.width * 0.38f, valueW = t.scaled(70);
    ui_.labelDim(Rect{ row.x, row.y, labelW, row.height }, label);
    const Rect track{ row.x + labelW, row.y + row.height * 0.25f, row.width - labelW - valueW - t.smallPadding, row.height * 0.5f };
    auto toN = [&](float x) {
        if (logScale) return std::log(std::max(x, lo) / lo) / std::log(hi / lo);
        return (x - lo) / (hi - lo);
    };
    auto fromN = [&](float n) {
        if (logScale) return lo * std::pow(hi / lo, n);
        return lo + n * (hi - lo);
    };
    float n = std::clamp(toN(v), 0.0f, 1.0f);
    const float before = n;
    const bool dbl = ui_.hovering(track) && ui_.input().mouseDoubleClicked[0];
    bool changed = ui_.sliderNormalised(ui_.id(id), track, n, t.control);
    if (dbl) { v = def; changed = true; }
    else if (changed && n != before) v = fromN(n);
    ui_.label(Rect{ track.right() + t.smallPadding, row.y, valueW, row.height }, fmt(format, v), t.text, t.fontMono, Align::Right);
    return changed;
}

// ---------------------------------------------------------------------------
// Toolbar and status

void App::toolbar(const Rect& r) {
    const auto& t = theme();
    ui_.draw().addRectFilled(r, t.panelHeader);
    ui_.draw().addLine({ r.x, r.bottom() - 0.5f }, { r.right(), r.bottom() - 0.5f }, t.border);
    float x = r.x + t.padding;
    const float h = t.scaled(28), y = r.y + (r.height - h) / 2;
    auto btn = [&](const char* label, float w, bool enabled = true, Ui::ButtonStyle style = Ui::ButtonStyle::Normal) {
        const bool hit = ui_.button(ui_.id(label), Rect{ x, y, t.scaled(w), h }, label, style, false, enabled);
        x += t.scaled(w) + t.smallPadding;
        return hit;
    };
    ui_.label(Rect{ x, y, t.scaled(70), h }, "stemmy", t.accent, t.fontTitle);
    x += t.scaled(78);
    const bool idle = !worker_.busy();
    if (btn("Open...", 70, idle)) {
        const std::string p = acm::platform::openFileDialog(window_.handle(), "Open a song",
            { { "Audio", "*.wav;*.mp3;*.flac;*.m4a;*.aac;*.wma;*.aif;*.aiff" }, { "All files", "*.*" } });
        if (!p.empty()) openFile(p);
    }
    const bool loaded = mix_ != nullptr;
    if (btn("1  Analyse", 90, idle && loaded, analysed_ ? Ui::ButtonStyle::Normal : Ui::ButtonStyle::Primary)) startAnalysis();
    if (btn("2  Separate", 96, idle && loaded && !models_.empty(), analysed_ && !final_ ? Ui::ButtonStyle::Primary : Ui::ButtonStyle::Normal)) startSeparation();
    if (btn("3  Export stems", 120, idle && final_ != nullptr)) exportStems();

    x += t.padding;
    ui_.labelDim(Rect{ x, y, t.scaled(52), h }, "quality");
    x += t.scaled(52);
    int q = static_cast<int>(sep_.inference.quality);
    if (ui_.combo(ui_.id("quality"), Rect{ x, y, t.scaled(96), h }, { "draft", "high", "highest", "extreme" }, q))
        sep_.inference.quality = static_cast<Quality>(q);
    x += t.scaled(100);
    ui_.labelDim(Rect{ x, y, t.scaled(46), h }, "device");
    x += t.scaled(46);
    ui_.combo(ui_.id("device"), Rect{ x, y, t.scaled(84), h }, { "auto", "GPU", "CPU" }, sep_.inference.device);
    x += t.scaled(92);

    // Transport.
    if (ui_.iconButton(ui_.id("play"), Rect{ x, y, h, h }, player_.playing() ? Ui::Icon::Stop : Ui::Icon::Play, t.accent)) {
        if (player_.playing()) player_.stop();
        else player_.play(player_.position());
    }
    x += h + t.smallPadding;
    if (final_) {
        if (ui_.button(ui_.id("ab"), Rect{ x, y, t.scaled(86), h }, monitorOriginal_ ? "hear: mix" : "hear: stems",
                       Ui::ButtonStyle::Toggle, monitorOriginal_)) {
            monitorOriginal_ = !monitorOriginal_;
            refreshPlayback();
        }
        x += t.scaled(90);
    }
    ui_.label(Rect{ x, y, t.scaled(80), h }, timeLabel(player_.position()), t.text, t.fontMono);
    x += t.scaled(80);
    ui_.stereoMeter(Rect{ x, y + 4, t.scaled(60), h - 8 }, player_.level(0), player_.level(1), false);
    x += t.scaled(70);

    // Progress.
    if (worker_.busy()) {
        std::string stage;
        const float p = worker_.progress(stage);
        const float w = std::max(t.scaled(120), r.right() - x - t.scaled(90));
        const Rect bar{ x, y + 4, w, h - 8 };
        ui_.draw().addRectFilled(bar, t.widgetTrack, t.cornerRadius);
        ui_.draw().addRectFilled(Rect{ bar.x, bar.y, bar.width * std::clamp(p, 0.0f, 1.0f), bar.height }, t.accentDim, t.cornerRadius);
        ui_.label(bar.deflated(4), stage + "  " + fmt("%.0f%%", p * 100), t.text, t.fontSmall);
        if (ui_.button(ui_.id("cancel"), Rect{ bar.right() + t.smallPadding, y, t.scaled(76), h }, "Cancel", Ui::ButtonStyle::Danger))
            worker_.cancel();
    }
}

void App::statusBar(const Rect& r) {
    const auto& t = theme();
    ui_.draw().addRectFilled(r, t.panelHeader);
    std::string s = path_.empty() ? "drop a song on the window, or Open..." : path_;
    if (original_) s += "   " + fmt("%.0f Hz", original_->sampleRate) + "  " + timeLabel(original_->seconds());
    if (analysed_) s += "   " + fmt("%.1f BPM", analysis_.bpm) + "  " + analysis_.key;
    if (raw_) s += "   models ran on " + raw_->deviceNote;
    s += "   |   " + modelNote_ + "   |   " + player_.description();
    ui_.label(r.deflated(t.smallPadding), s, t.textDim, t.fontSmall);
}

// ---------------------------------------------------------------------------
// Timeline: ruler, sections, spectrogram, lanes

float App::timeToX(double s) const { return timelineArea_.x + gutter_ + static_cast<float>((s - viewStart_) / secondsPerPixel_); }
double App::xToTime(float x) const { return viewStart_ + (x - timelineArea_.x - gutter_) * secondsPerPixel_; }

void App::timeline(const Rect& r) {
    const auto& t = theme();
    timelineArea_ = r;
    ui_.draw().addRectFilled(r, t.canvas);
    if (!mix_) {
        ui_.label(r, "drop a song here", t.textFaint, t.fontTitle, Align::Centre);
        return;
    }
    const double dur = mix_->seconds();
    const float plotW = r.width - gutter_;
    // Navigation: wheel scrolls, Ctrl+wheel zooms around the pointer.
    const auto& in = ui_.input();
    // Over the lanes the wheel scrolls them vertically, unless Ctrl is held.
    const bool overLanes = in.mousePosition.y >= lanesTop_;
    if (ui_.hovering(r) && in.wheel != 0 && !ui_.popupOpen(ui_.currentPopup()) && (in.ctrl || !overLanes)) {
        if (in.ctrl) {
            const double at = xToTime(in.mousePosition.x);
            secondsPerPixel_ = std::clamp(secondsPerPixel_ * std::pow(0.85, in.wheel), 0.0005, dur / plotW * 1.05);
            viewStart_ = at - (in.mousePosition.x - r.x - gutter_) * secondsPerPixel_;
        } else {
            viewStart_ -= in.wheel * 60 * secondsPerPixel_;
        }
    }
    secondsPerPixel_ = std::min(secondsPerPixel_, dur / plotW * 1.05);
    viewStart_ = std::clamp(viewStart_, 0.0, std::max(0.0, dur - plotW * secondsPerPixel_));
    const double viewEnd = viewStart_ + plotW * secondsPerPixel_;

    float y = r.y;
    const Rect plot{ r.x + gutter_, r.y, plotW, r.height };
    ui_.pushClip(r);

    // Ruler.
    const float rulerH = t.scaled(20);
    const Rect ruler{ plot.x, y, plot.width, rulerH };
    ui_.draw().addRectFilled(Rect{ r.x, y, r.width, rulerH }, t.panel);
    {
        double step = 1;
        for (double s : { 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0 })
            if (s / secondsPerPixel_ > t.scaled(70)) { step = s; break; }
        for (double s = std::floor(viewStart_ / step) * step; s < viewEnd; s += step) {
            const float x = timeToX(s);
            ui_.draw().addLine({ x, y + rulerH * 0.5f }, { x, y + rulerH }, t.border);
            ui_.label(Rect{ x + 3, y, t.scaled(60), rulerH }, timeLabel(s), t.textDim, t.fontSmall);
        }
        bool hov, held;
        if (ui_.buttonBehaviour(ui_.id("ruler"), ruler, hov, held) || held)
            player_.seek(std::clamp(xToTime(in.mousePosition.x), 0.0, dur));
    }
    y += rulerH;

    // Sections lane.
    const float secH = t.scaled(24);
    ui_.labelDim(Rect{ r.x + t.padding, y, gutter_, secH }, "sections");
    if (analysed_) {
        for (size_t i = 0; i < analysis_.sections.size(); ++i) {
            const auto& s = analysis_.sections[i];
            const Rect sr{ timeToX(s.start), y + 2, timeToX(s.end) - timeToX(s.start) - 1, secH - 4 };
            const Colour c = t.paletteColour(s.label[0] - 'A');
            bool has = false;
            for (const auto& o : sep_.overrides) if (o.enabled && std::fabs(o.start - s.start) < 1e-6) has = true;
            ui_.draw().addRectFilled(sr, c.withAlpha(static_cast<int>(i) == selectedSection_ ? 0.55f : 0.25f), t.cornerRadius);
            if (has) ui_.draw().addRect(sr, t.control, 2.0f, t.cornerRadius);
            ui_.label(sr.deflated(4), s.label + "  " + s.key, t.text, t.fontSmall);
            bool hov, held;
            if (ui_.buttonBehaviour(ui_.idFrom(&s), sr, hov, held)) { selectedSection_ = static_cast<int>(i); tab_ = Tab::Sections; }
            if (hov) ui_.setTooltip(s.label + "  " + timeLabel(s.start) + " - " + timeLabel(s.end) + "   " + fmt("%.1f dB", s.loudnessDb));
        }
        for (double b : analysis_.beats) {
            if (b < viewStart_ || b > viewEnd) continue;
            const float x = timeToX(b);
            ui_.draw().addLine({ x, y + secH - 4 }, { x, y + secH }, t.textFaint);
        }
    }
    y += secH;

    // Spectrogram with painted regions.
    const float lanesH = std::min(r.height * 0.5f, t.scaled(18) * 6 + t.scaled(44) + t.scaled(14) * std::min<size_t>(layers_.layers.size(), 12)
                                  + (final_ ? t.scaled(40) * final_->names.size() : 0.0f) + t.scaled(30));
    const float specH = std::max(t.scaled(120), r.bottom() - y - lanesH);
    const Rect spec{ plot.x, y, plot.width, specH };
    ui_.draw().addRectFilled(spec, t.panelSunken);
    const auto& img = analysis_.spectrum;
    if (spectrumTexture_ && img.frames > 0) {
        const double total = img.frames * img.hopSeconds;
        ui_.draw().addImage(spectrumTexture_, spec, { static_cast<float>(viewStart_ / total), 0.0f },
                            { static_cast<float>(viewEnd / total), 1.0f });
        auto hzToY = [&](float hz) { return spec.bottom() - img.hzToBin(hz) / (img.bins - 1) * spec.height; };
        for (float hz : { 50.f, 100.f, 200.f, 500.f, 1000.f, 2000.f, 5000.f, 10000.f }) {
            const float yy = hzToY(hz);
            ui_.draw().addLine({ r.x + gutter_ - 6, yy }, { r.x + gutter_, yy }, t.textFaint);
            ui_.label(Rect{ r.x, yy - 8, gutter_ - 8, 16 }, hz >= 1000 ? fmt("%.0fk", hz / 1000) : fmt("%.0f", hz), t.textFaint, t.fontSmall, Align::Right);
        }
        for (size_t i = 0; i < regions_.size(); ++i) {
            const auto& q = regions_[i];
            const Rect rr = Rect::fromCorners({ timeToX(q.t0), hzToY(q.f1) }, { timeToX(q.t1), hzToY(q.f0) });
            ui_.draw().addRectFilled(rr, t.accent.withAlpha(0.12f));
            ui_.draw().addRect(rr, t.accent, 1.5f);
            if (ui_.hovering(rr) && in.mousePressed[1]) { regions_.erase(regions_.begin() + i); break; }
        }
        // Paint (Paint tab, or Shift anywhere) / click to seek.
        const bool paintMode = tab_ == Tab::Paint || in.shift;
        bool hov, held;
        const acm::ui::UiId sid = ui_.id("spectrogram");
        const bool clicked = ui_.buttonBehaviour(sid, spec, hov, held);
        if (hov) ui_.setCursor(paintMode ? acm::ui::Cursor::Crosshair : acm::ui::Cursor::Arrow);
        if (hov && in.mousePressed[0] && paintMode) { painting_ = true; paintStart_ = in.mousePosition; }
        if (painting_) {
            const Rect pr = Rect::fromCorners(paintStart_, in.mousePosition);
            ui_.draw().addRect(pr, t.control, 1.5f);
            if (!in.mouseDown[0]) {
                painting_ = false;
                if (pr.width > 3 && pr.height > 3) {
                    auto yToHz = [&](float yy) { return img.binToHz((spec.bottom() - yy) / spec.height * (img.bins - 1)); };
                    regions_.push_back({ std::max(0.0, xToTime(pr.x)), std::min(dur, xToTime(pr.right())), yToHz(pr.bottom()), yToHz(pr.y) });
                    tab_ = Tab::Paint;
                }
            }
        } else if (clicked && !paintMode) {
            player_.seek(std::clamp(xToTime(in.mousePosition.x), 0.0, dur));
        }
        if (hov && !painting_) {
            const float hz = img.binToHz((spec.bottom() - in.mousePosition.y) / spec.height * (img.bins - 1));
            ui_.setTooltip(timeLabel(xToTime(in.mousePosition.x)) + "   " + fmt("%.0f Hz", hz)
                           + (paintMode ? "   drag to paint a region" : "   click to seek, Shift-drag to paint"));
        }
    } else {
        // Waveform overview until analysis has produced the spectrogram.
        const float mid = spec.y + spec.height / 2;
        const double hop = double(kOverviewHop) / mix_->sampleRate;
        for (float x = 0; x < spec.width; x += 1) {
            const size_t a = static_cast<size_t>(std::max(0.0, (viewStart_ + x * secondsPerPixel_) / hop));
            const size_t b = std::min(overviewMin_.size(), static_cast<size_t>((viewStart_ + (x + 1) * secondsPerPixel_) / hop) + 1);
            float lo = 0, hi = 0;
            for (size_t i = a; i < b; ++i) { lo = std::min(lo, overviewMin_[i]); hi = std::max(hi, overviewMax_[i]); }
            ui_.draw().addLine({ spec.x + x, mid - hi * spec.height / 2 }, { spec.x + x, mid - lo * spec.height / 2 + 1 }, t.accentDim);
        }
        ui_.label(Rect{ spec.x, spec.y, spec.width, t.scaled(24) }, "  run Analyse to see the spectrogram, instruments, sections and events", t.textDim, t.fontSmall);
    }
    ui_.labelDim(Rect{ r.x + t.padding, y + 2, gutter_, t.scaled(18) }, "spectrum");
    y += specH + t.smallPadding;

    // Lanes.
    const Rect lanes{ r.x, y, r.width, r.bottom() - y };
    lanesTop_ = y;
    Rect c = ui_.beginScroll(ui_.id("lanes"), lanes, laneContent_ + t.scaled(8));
    float ly = c.y;
    auto laneLabel = [&](float yy, float h, const std::string& s, const Colour& col) {
        ui_.draw().addRectFilled(Rect{ r.x + 4, yy + h / 2 - 3, 6, 6 }, col, 3.0f);
        ui_.label(Rect{ r.x + 14, yy, gutter_ - 18, h }, s, t.textDim, t.fontSmall);
    };
    // Instrument timeline.
    if (!analysis_.presence.empty()) {
        const float h = t.scaled(18);
        for (const auto& p : analysis_.presence) {
            const Colour col = t.stemColour(p.name);
            laneLabel(ly, h, p.name + fmt("  %.0f%%", p.coverage * 100), col);
            float mx = -120;
            for (float d : p.db) mx = std::max(mx, d);
            const int i0 = std::max(0, static_cast<int>(viewStart_ / p.hopSeconds));
            const int i1 = std::min(static_cast<int>(p.db.size()), static_cast<int>(viewEnd / p.hopSeconds) + 1);
            for (int i = i0; i < i1; ++i) {
                const float a = std::clamp((p.db[i] - (mx - 40)) / 40.0f, 0.0f, 1.0f);
                if (a <= 0) continue;
                const float x0 = timeToX(i * p.hopSeconds), x1 = timeToX((i + 1) * p.hopSeconds);
                ui_.draw().addRectFilled(Rect{ x0, ly + 2, std::max(1.0f, x1 - x0), h - 4 }, col.withAlpha(0.15f + 0.75f * a * a));
            }
            ly += h;
        }
    } else if (analysed_) {
        ui_.label(Rect{ plot.x, ly, plot.width, t.scaled(18) }, analysisNote_.empty() ? "instrument timeline needs the models" : analysisNote_, t.textFaint, t.fontSmall);
        ly += t.scaled(18);
    }
    // Events.
    if (!events_.events.empty()) {
        const float h = t.scaled(44);
        laneLabel(ly, h, "events (" + events_.source + ")", t.accent);
        const int K = std::max<int>(1, static_cast<int>(events_.clusters.size()));
        for (const auto& e : events_.events) {
            if (e.time < viewStart_ || e.time > viewEnd || e.cluster < 0) continue;
            const float x = timeToX(e.time);
            const float yy = ly + 4 + (h - 8) * (e.cluster + 0.5f) / K;
            const bool sel = e.cluster == selectedCluster_;
            const Colour col = t.paletteColour(e.cluster);
            const float w = std::max(2.0f, static_cast<float>(e.duration / secondsPerPixel_));
            ui_.draw().addRectFilled(Rect{ x, yy - 2, std::min(w, t.scaled(30)), 4 }, col.withAlpha(sel ? 0.9f : 0.35f));
            ui_.draw().addCircleFilled({ x, yy }, sel ? 3.5f : 2.5f, col);
        }
        ly += h;
    }
    // Layers.
    for (size_t i = 0; i < layers_.layers.size(); ++i) {
        const auto& L = layers_.layers[i];
        const float h = t.scaled(14);
        const Colour col = t.paletteColour(L.group);
        laneLabel(ly, h, L.name, col);
        float mx = 1e-9f;
        for (float v : L.activation) mx = std::max(mx, v);
        const double hop = double(layers_.hop) / layers_.sampleRate;
        const int step = std::max(1, static_cast<int>(secondsPerPixel_ / hop));
        for (int k = std::max(0, static_cast<int>(viewStart_ / hop)); k < std::min<int>(static_cast<int>(L.activation.size()), static_cast<int>(viewEnd / hop) + 1); k += step) {
            float v = 0;
            for (int q = k; q < std::min<int>(k + step, static_cast<int>(L.activation.size())); ++q) v = std::max(v, L.activation[q]);
            const float a = std::sqrt(v / mx);
            if (a < 0.05f) continue;
            const float x0 = timeToX(k * hop), x1 = timeToX((k + step) * hop);
            ui_.draw().addRectFilled(Rect{ x0, ly + 1, std::max(1.0f, x1 - x0), h - 2 }, col.withAlpha(L.include ? a : a * 0.25f));
        }
        ly += h;
    }
    // Separated stems with solo / mute.
    if (final_) {
        ly += 6;
        const float h = t.scaled(40);
        for (size_t i = 0; i < final_->names.size(); ++i) {
            const Colour col = t.stemColour(final_->names[i]);
            ui_.pushId(i);
            laneLabel(ly, h * 0.5f, final_->names[i], col);
            const float bw = t.scaled(22);
            if (ui_.button(ui_.id("S"), Rect{ r.x + 14, ly + h * 0.5f, bw, h * 0.45f }, "S", Ui::ButtonStyle::Toggle, solo_[i])) { solo_[i] = !solo_[i]; refreshPlayback(); }
            if (ui_.button(ui_.id("M"), Rect{ r.x + 18 + bw, ly + h * 0.5f, bw, h * 0.45f }, "M", Ui::ButtonStyle::Toggle, mute_[i])) { mute_[i] = !mute_[i]; refreshPlayback(); }
            ui_.popId();
            const Audio& a = final_->audio[i].empty() ? *mix_ : final_->audio[i];
            const float mid = ly + h / 2;
            const size_t n = a.frames();
            for (float x = 0; x < plot.width; x += 1) {
                const size_t s0 = static_cast<size_t>(std::max(0.0, (viewStart_ + x * secondsPerPixel_) * a.sampleRate));
                const size_t s1 = std::min(n, static_cast<size_t>((viewStart_ + (x + 1) * secondsPerPixel_) * a.sampleRate));
                float pk = 0;
                for (size_t k = s0; k < s1; k += std::max<size_t>(1, (s1 - s0) / 48)) pk = std::max(pk, std::fabs(a.channels[0][k]));
                if (pk > 0.001f) ui_.draw().addLine({ plot.x + x, mid - pk * h * 0.48f }, { plot.x + x, mid + pk * h * 0.48f }, col.withAlpha(mute_[i] ? 0.25f : 0.8f));
            }
            ly += h;
        }
    }
    laneContent_ = ly - c.y;
    ui_.endScroll();

    // Playhead.
    const float px = timeToX(player_.position());
    if (px >= plot.x && px <= plot.right()) ui_.draw().addLine({ px, r.y }, { px, r.bottom() }, t.control.withAlpha(0.9f), 1.5f);
    ui_.popClip();
}

// ---------------------------------------------------------------------------
// Side panel

void App::sidePanel(const Rect& r) {
    const auto& t = theme();
    ui_.draw().addRectFilled(r, t.panel);
    ui_.draw().addLine({ r.x + 0.5f, r.y }, { r.x + 0.5f, r.bottom() }, t.border);
    const float tabH = t.scaled(28);
    const float tw = (r.width - t.padding * 2) / 6;
    for (int i = 0; i < 6; ++i) {
        if (ui_.button(ui_.id(kTabNames[i]), Rect{ r.x + t.padding + tw * i, r.y + t.smallPadding, tw - 2, tabH }, kTabNames[i],
                       Ui::ButtonStyle::Toggle, static_cast<int>(tab_) == i))
            tab_ = static_cast<Tab>(i);
    }
    const Rect body{ r.x + t.padding, r.y + tabH + t.padding * 1.5f, r.width - t.padding * 2, r.bottom() - r.y - tabH - t.padding * 2 };
    Rect c = ui_.beginScroll(ui_.id(kTabNames[static_cast<int>(tab_)]), body, t.scaled(1900));
    switch (tab_) {
    case Tab::Stems: stemsTab(c); break;
    case Tab::Sections: sectionsTab(c); break;
    case Tab::Events: eventsTab(c); break;
    case Tab::Layers: layersTab(c); break;
    case Tab::Paint: paintTab(c); break;
    case Tab::Output: outputTab(c); break;
    }
    ui_.endScroll();
}

bool App::stemEditor(Rect& c, PostSettings& post, const char* idp) {
    const auto& t = theme();
    bool changed = false;
    ui_.pushId(idp);
    float iters = static_cast<float>(post.maskIterations);
    if (slider("iters", c, "mask refinement passes", iters, 1, 6, "%.0f", false, 1)) { post.maskIterations = static_cast<int>(std::lround(iters)); changed = true; }
    {
        const Rect row = nextRow(c);
        ui_.labelDim(Rect{ row.x, row.y, row.width * 0.38f, row.height }, "residual goes to");
        int m = static_cast<int>(post.residual);
        if (ui_.combo(ui_.id("residual"), Rect{ row.x + row.width * 0.38f, row.y, row.width * 0.62f, row.height },
                      { "nowhere (discard)", "the other stem", "its own stem" }, m)) { post.residual = static_cast<ResidualMode>(m); changed = true; }
    }
    c.y += t.smallPadding;
    for (const auto& name : sep_.stems) {
        StemParams& p = post.stem(name);
        ui_.pushId(name);
        const Rect head = nextRow(c, t.scaled(26));
        const bool open = expandedStem_ == name;
        ui_.draw().addRectFilled(head, t.panelRaised, t.cornerRadius);
        ui_.draw().addRectFilled(Rect{ head.x, head.y, 4, head.height }, t.stemColour(name));
        bool en = p.enabled;
        if (ui_.checkbox(ui_.id("en"), Rect{ head.x + 10, head.y, t.scaled(26), head.height }, "", en)) { p.enabled = en; changed = true; }
        bool hov, held;
        const Rect title{ head.x + t.scaled(36), head.y, head.width - t.scaled(36), head.height };
        if (ui_.buttonBehaviour(ui_.id("head"), title, hov, held)) expandedStem_ = open ? "" : name;
        std::string summary = name + (p.gainDb != 0 ? fmt("  %+.1f dB", p.gainDb) : "");
        if (p.lowCutHz > 0 || p.highCutHz > 0) summary += "  band";
        if (p.bleedThreshold > 0) summary += "  debleed";
        if (p.gateDb > -119) summary += "  gate";
        ui_.label(title, summary, open ? t.text : t.textDim, t.fontUiBold);
        if (open) {
            changed |= slider("gain", c, "gain", p.gainDb, -24, 12, "%+.1f dB", false, 0);
            changed |= slider("mexp", c, "mask sharpness", p.maskExponent, 0.5f, 6, "%.2f", false, 2);
            changed |= slider("mamt", c, "re-mask amount", p.maskAmount, 0, 1, "%.2f", false, 0.5f);
            changed |= slider("bthr", c, "bleed threshold", p.bleedThreshold, 0, 0.9f, "%.2f", false, 0);
            changed |= slider("bred", c, "bleed reduction", p.bleedReductionDb, -60, 0, "%.0f dB", false, 0);
            changed |= slider("lc", c, "low cut", p.lowCutHz, 0, 2000, p.lowCutHz <= 0 ? "off" : "%.0f Hz", false, 0);
            float hc = p.highCutHz <= 0 ? 20000 : p.highCutHz;
            if (slider("hc", c, "high cut", hc, 1000, 20000, hc >= 19999 ? "off" : "%.0f Hz", true, 20000)) { p.highCutHz = hc >= 19999 ? 0 : hc; changed = true; }
            changed |= slider("gate", c, "gate threshold", p.gateDb, -120, -20, p.gateDb <= -119 ? "off" : "%.0f dB", false, -120);
            changed |= slider("rel", c, "gate release", p.gateReleaseMs, 5, 1000, "%.0f ms", true, 80);
            c.y += t.smallPadding;
        }
        ui_.popId();
    }
    ui_.popId();
    return changed;
}

void App::stemsTab(Rect c) {
    const auto& t = theme();
    ui_.label(nextRow(c), "Stems to separate", t.text, t.fontUiBold);
    {
        const Rect row = nextRow(c);
        const float w = row.width / 3;
        int i = 0;
        for (const auto& s : sixStems()) {
            const Rect cell{ row.x + w * (i % 3), row.y + (i / 3) * (row.height + 2), w, row.height };
            bool on = std::find(sep_.stems.begin(), sep_.stems.end(), s) != sep_.stems.end();
            if (ui_.checkbox(ui_.id(s + "-pick"), cell, s, on)) {
                if (on) sep_.stems.push_back(s);
                else sep_.stems.erase(std::remove(sep_.stems.begin(), sep_.stems.end(), s), sep_.stems.end());
                std::vector<std::string> ordered;
                for (const auto& x : sixStems()) if (std::find(sep_.stems.begin(), sep_.stems.end(), x) != sep_.stems.end()) ordered.push_back(x);
                sep_.stems = ordered;
            }
            ++i;
        }
        c.y += row.height + 2;
    }
    c.y += t.padding;
    ui_.label(nextRow(c), "Models", t.text, t.fontUiBold);
    {
        const Rect row = nextRow(c);
        ui_.labelDim(Rect{ row.x, row.y, row.width * 0.38f, row.height }, "ensemble");
        int e = static_cast<int>(sep_.inference.ensemble);
        if (ui_.combo(ui_.id("ens"), Rect{ row.x + row.width * 0.38f, row.y, row.width * 0.62f, row.height },
                      { "specialist per stem", "average every network" }, e))
            sep_.inference.ensemble = static_cast<EnsembleMode>(e);
    }
    int sh; float ov;
    qualityDefaults(sep_.inference.quality, sh, ov);
    float shifts = static_cast<float>(sep_.inference.shiftsOverride >= 0 ? sep_.inference.shiftsOverride : sh);
    if (slider("shifts", c, "time shifts", shifts, 0, 10, "%.0f", false, static_cast<float>(sh))) sep_.inference.shiftsOverride = static_cast<int>(std::lround(shifts));
    float overlap = sep_.inference.overlapOverride >= 0 ? sep_.inference.overlapOverride : ov;
    if (slider("overlap", c, "segment overlap", overlap, 0, 0.9f, "%.2f", false, ov)) sep_.inference.overlapOverride = overlap;
    if (!models_.empty()) {
        std::string err;
        auto plan = planEnsemble(models_, sep_.stems, sep_.inference.ensemble, &err);
        for (const auto& p : plan) {
            std::string s = p.model->name + ":";
            for (const auto& u : p.use) s += " " + u;
            ui_.label(nextRow(c, t.scaled(16)), s, t.textFaint, t.fontSmall);
        }
        if (!err.empty()) ui_.label(nextRow(c), err, t.danger, t.fontSmall);
        const float passes = static_cast<float>(plan.size()) * std::max(1.0f, shifts);
        ui_.label(nextRow(c, t.scaled(16)), fmt("%.0f network passes over the song", passes), t.textFaint, t.fontSmall);
    }
    c.y += t.padding;
    ui_.label(nextRow(c), raw_ ? "Post-processing (live)" : "Post-processing", t.text, t.fontUiBold);
    ui_.label(nextRow(c, t.scaled(16)), "changes here re-render instantly, no model re-run", t.textFaint, t.fontSmall);
    if (stemEditor(c, sep_.post, "global")) schedulePost();
}

void App::sectionsTab(Rect c) {
    const auto& t = theme();
    if (!analysed_) { ui_.label(nextRow(c), "Analyse first to find the sections.", t.textDim, t.fontUi); return; }
    ui_.label(nextRow(c), "Per-section overrides", t.text, t.fontUiBold);
    ui_.label(nextRow(c, t.scaled(32)), "Tick a section to give it its own post-processing.\nSimilar sections share a letter.", t.textFaint, t.fontSmall);
    if (slider("xfade", c, "cross-fade", sep_.overrideCrossfadeMs, 5, 500, "%.0f ms", true, 60)) schedulePost();
    for (size_t i = 0; i < analysis_.sections.size(); ++i) {
        const auto& s = analysis_.sections[i];
        ui_.pushId(i);
        const Rect row = nextRow(c, t.scaled(26));
        const bool sel = static_cast<int>(i) == selectedSection_;
        ui_.draw().addRectFilled(row, sel ? t.widgetActive : t.panelRaised, t.cornerRadius);
        ui_.draw().addRectFilled(Rect{ row.x, row.y, 4, row.height }, t.paletteColour(s.label[0] - 'A'));
        auto it = std::find_if(sep_.overrides.begin(), sep_.overrides.end(), [&](const SectionOverride& o) { return std::fabs(o.start - s.start) < 1e-6; });
        bool on = it != sep_.overrides.end() && it->enabled;
        if (ui_.checkbox(ui_.id("ov"), Rect{ row.x + 10, row.y, t.scaled(26), row.height }, "", on)) {
            if (it == sep_.overrides.end()) {
                SectionOverride o;
                o.label = s.label; o.start = s.start; o.end = s.end; o.post = sep_.post;
                sep_.overrides.push_back(o);
            } else it->enabled = on;
            selectedSection_ = static_cast<int>(i);
            schedulePost();
        }
        bool hov, held;
        const Rect title{ row.x + t.scaled(36), row.y, row.width - t.scaled(70), row.height };
        if (ui_.buttonBehaviour(ui_.id("sel"), title, hov, held)) selectedSection_ = static_cast<int>(i);
        ui_.label(title, s.label + "   " + timeLabel(s.start) + " - " + timeLabel(s.end) + "   " + s.key, t.text, t.fontUi);
        if (ui_.iconButton(ui_.id("loop"), Rect{ row.right() - t.scaled(28), row.y + 2, t.scaled(24), row.height - 4 }, Ui::Icon::Loop, t.accent)) {
            player_.setLoop(s.start, s.end);
            player_.play(s.start);
        }
        ui_.popId();
    }
    if (ui_.button(ui_.id("noloop"), nextRow(c), "stop looping")) player_.setLoop(0, 0);
    c.y += t.padding;
    if (selectedSection_ >= 0 && selectedSection_ < static_cast<int>(analysis_.sections.size())) {
        const auto& s = analysis_.sections[selectedSection_];
        auto it = std::find_if(sep_.overrides.begin(), sep_.overrides.end(), [&](const SectionOverride& o) { return std::fabs(o.start - s.start) < 1e-6; });
        if (it != sep_.overrides.end() && it->enabled) {
            ui_.label(nextRow(c), "Settings for section " + s.label, t.control, t.fontUiBold);
            if (ui_.button(ui_.id("copyall"), nextRow(c), "apply to every '" + s.label.substr(0, 1) + "' section")) {
                for (const auto& other : analysis_.sections) {
                    if (other.label[0] != s.label[0]) continue;
                    auto jt = std::find_if(sep_.overrides.begin(), sep_.overrides.end(), [&](const SectionOverride& o) { return std::fabs(o.start - other.start) < 1e-6; });
                    if (jt == sep_.overrides.end()) { SectionOverride o; o.label = other.label; o.start = other.start; o.end = other.end; sep_.overrides.push_back(o); jt = sep_.overrides.end() - 1; it = std::find_if(sep_.overrides.begin(), sep_.overrides.end(), [&](const SectionOverride& o2) { return std::fabs(o2.start - s.start) < 1e-6; }); }
                    jt->enabled = true;
                    jt->post = it->post;
                }
                schedulePost();
            }
            if (stemEditor(c, it->post, "section")) schedulePost();
        } else {
            ui_.label(nextRow(c), "Tick the section to override its settings.", t.textDim, t.fontSmall);
        }
    }
}

void App::eventsTab(Rect c) {
    const auto& t = theme();
    ui_.label(nextRow(c), "Discrete sounds and one-shots", t.text, t.fontUiBold);
    {
        const Rect row = nextRow(c);
        ui_.labelDim(Rect{ row.x, row.y, row.width * 0.38f, row.height }, "find in");
        auto names = sourceNames();
        eventSource_ = std::min(eventSource_, static_cast<int>(names.size()) - 1);
        ui_.combo(ui_.id("evsrc"), Rect{ row.x + row.width * 0.38f, row.y, row.width * 0.62f, row.height }, names, eventSource_);
    }
    slider("sens", c, "sensitivity", eventSettings_.sensitivity, 0, 1, "%.2f", false, 0.5f);
    slider("gap", c, "min gap", eventSettings_.minGapMs, 10, 300, "%.0f ms", true, 40);
    float k = static_cast<float>(eventSettings_.clusters);
    if (slider("k", c, "sound types", k, 0, 24, k < 0.5f ? "auto" : "%.0f", false, 0)) eventSettings_.clusters = static_cast<int>(std::lround(k));
    slider("len", c, "max clip length", eventSettings_.maxLengthMs, 50, 5000, "%.0f ms", true, 1500);
    slider("tail", c, "trim tail below", eventSettings_.tailDb, -90, -10, "%.0f dB", false, -50);
    float per = static_cast<float>(eventSettings_.clipsPerCluster);
    if (slider("per", c, "clips per type", per, 0, 64, per < 0.5f ? "all" : "%.0f", false, 0)) eventSettings_.clipsPerCluster = static_cast<int>(std::lround(per));
    ui_.checkbox(ui_.id("norm"), nextRow(c), "normalise clips", eventSettings_.normalise);
    const Rect brow = nextRow(c, t.scaled(28));
    if (ui_.button(ui_.id("detect"), Rect{ brow.x, brow.y, brow.width * 0.5f - 2, brow.height }, "Find events", Ui::ButtonStyle::Primary, false, !worker_.busy() && mix_))
        startEvents();
    if (ui_.button(ui_.id("recluster"), Rect{ brow.x + brow.width * 0.5f + 2, brow.y, brow.width * 0.5f - 2, brow.height }, "Re-group", Ui::ButtonStyle::Normal, false, !events_.events.empty())) {
        clusterEvents(events_, eventSettings_);
    }
    c.y += t.padding;
    if (events_.clusters.empty()) return;
    ui_.label(nextRow(c), fmt("%.0f events", static_cast<double>(events_.events.size())) + " in " + std::to_string(events_.clusters.size()) + " sound types", t.textDim, t.fontSmall);
    for (auto& cl : events_.clusters) {
        ui_.pushId(cl.id);
        const Rect row = nextRow(c, t.scaled(26));
        const bool sel = cl.id == selectedCluster_;
        ui_.draw().addRectFilled(row, sel ? t.widgetActive : t.panelRaised, t.cornerRadius);
        ui_.draw().addRectFilled(Rect{ row.x, row.y, 4, row.height }, t.paletteColour(cl.id));
        ui_.checkbox(ui_.id("inc"), Rect{ row.x + 8, row.y, t.scaled(24), row.height }, "", cl.include);
        ui_.textField(ui_.id("name"), Rect{ row.x + t.scaled(34), row.y + 2, row.width * 0.42f, row.height - 4 }, cl.name);
        ui_.label(Rect{ row.x + t.scaled(40) + row.width * 0.42f, row.y, t.scaled(44), row.height }, "x" + std::to_string(cl.count), t.textDim, t.fontSmall);
        int note = cl.midiNote;
        if (ui_.intField(ui_.id("note"), Rect{ row.right() - t.scaled(96), row.y + 2, t.scaled(40), row.height - 4 }, note, 0, 127)) cl.midiNote = note;
        if (ui_.iconButton(ui_.id("aud"), Rect{ row.right() - t.scaled(52), row.y + 2, t.scaled(24), row.height - 4 }, Ui::Icon::Play, t.accent) && cl.representative >= 0 && eventAudio_) {
            selectedCluster_ = cl.id;
            player_.audition(std::make_shared<Audio>(extractClip(*eventAudio_, events_.events[cl.representative], eventSettings_)));
        }
        if (ui_.iconButton(ui_.id("sel"), Rect{ row.right() - t.scaled(26), row.y + 2, t.scaled(24), row.height - 4 }, Ui::Icon::Target, sel ? t.control : t.textDim))
            selectedCluster_ = sel ? -1 : cl.id;
        ui_.popId();
    }
    c.y += t.padding;
    const Rect erow = nextRow(c, t.scaled(28));
    if (ui_.button(ui_.id("exp"), Rect{ erow.x, erow.y, erow.width * 0.5f - 2, erow.height }, "Export one-shots", Ui::ButtonStyle::Primary, false, !worker_.busy())) exportOneShots();
    if (ui_.button(ui_.id("midi"), Rect{ erow.x + erow.width * 0.5f + 2, erow.y, erow.width * 0.5f - 2, erow.height }, "Export MIDI")) exportMidi();
}

void App::layersTab(Rect c) {
    const auto& t = theme();
    ui_.label(nextRow(c), "Discover layers", t.text, t.fontUiBold);
    ui_.label(nextRow(c, t.scaled(32)), "Factorises the spectrogram into recurring sounds\nthat no model knows - pads, arps, risers, textures.", t.textFaint, t.fontSmall);
    {
        const Rect row = nextRow(c);
        ui_.labelDim(Rect{ row.x, row.y, row.width * 0.38f, row.height }, "look in");
        auto names = sourceNames();
        layerSource_ = std::min(layerSource_, static_cast<int>(names.size()) - 1);
        ui_.combo(ui_.id("lsrc"), Rect{ row.x + row.width * 0.38f, row.y, row.width * 0.62f, row.height }, names, layerSource_);
    }
    float comps = static_cast<float>(layerSettings_.components);
    if (slider("comps", c, "layers", comps, 2, 32, "%.0f", false, 8)) layerSettings_.components = static_cast<int>(std::lround(comps));
    float its = static_cast<float>(layerSettings_.iterations);
    if (slider("its", c, "iterations", its, 20, 400, "%.0f", true, 120)) layerSettings_.iterations = static_cast<int>(std::lround(its));
    slider("lexp", c, "mask sharpness", layerSettings_.maskExponent, 0.5f, 4, "%.2f", false, 1);
    if (ui_.button(ui_.id("disc"), nextRow(c, t.scaled(28)), "Find layers", Ui::ButtonStyle::Primary, false, !worker_.busy() && mix_)) startLayers();
    c.y += t.padding;
    if (layers_.layers.empty()) return;
    ui_.label(nextRow(c, t.scaled(32)), "Give layers the same group number to export\nthem as one stem. Untick to leave one out.", t.textFaint, t.fontSmall);
    for (size_t i = 0; i < layers_.layers.size(); ++i) {
        auto& L = layers_.layers[i];
        ui_.pushId(i);
        const Rect row = nextRow(c, t.scaled(26));
        ui_.draw().addRectFilled(row, t.panelRaised, t.cornerRadius);
        ui_.draw().addRectFilled(Rect{ row.x, row.y, 4, row.height }, t.paletteColour(L.group));
        ui_.checkbox(ui_.id("inc"), Rect{ row.x + 8, row.y, t.scaled(24), row.height }, "", L.include);
        ui_.textField(ui_.id("name"), Rect{ row.x + t.scaled(34), row.y + 2, row.width * 0.42f, row.height - 4 }, L.name);
        ui_.label(Rect{ row.x + t.scaled(40) + row.width * 0.42f, row.y, t.scaled(60), row.height }, fmt("%.0f%%", L.energyShare * 100), t.textDim, t.fontSmall);
        int g = L.group + 1;
        if (ui_.intField(ui_.id("grp"), Rect{ row.right() - t.scaled(74), row.y + 2, t.scaled(40), row.height - 4 }, g, 1, 64)) L.group = g - 1;
        if (ui_.iconButton(ui_.id("aud"), Rect{ row.right() - t.scaled(28), row.y + 2, t.scaled(24), row.height - 4 }, Ui::Icon::Play, t.accent) && layerAudio_) {
            LayerModel solo = layers_;
            for (auto& o : solo.layers) o.include = &o - solo.layers.data() == static_cast<long>(i);
            auto r = renderLayerGroups(*layerAudio_, solo, layerSettings_.maskExponent);
            if (!r.empty()) player_.audition(std::make_shared<Audio>(std::move(r[0].second)));
        }
        ui_.popId();
    }
    if (ui_.button(ui_.id("lexp"), nextRow(c, t.scaled(28)), "Export layer groups", Ui::ButtonStyle::Primary, false, !worker_.busy())) exportLayers();
}

void App::paintTab(Rect c) {
    const auto& t = theme();
    ui_.label(nextRow(c), "Paint a sound to extract it", t.text, t.fontUiBold);
    ui_.label(nextRow(c, t.scaled(46)), "Drag boxes on the spectrogram around a sound\n(Shift-drag works from any tab). Right-click a\nbox to delete it. Several boxes teach it better.", t.textFaint, t.fontSmall);
    {
        const Rect row = nextRow(c);
        ui_.labelDim(Rect{ row.x, row.y, row.width * 0.38f, row.height }, "extract from");
        auto names = sourceNames();
        paintSource_ = std::min(paintSource_, static_cast<int>(names.size()) - 1);
        ui_.combo(ui_.id("psrc"), Rect{ row.x + row.width * 0.38f, row.y, row.width * 0.62f, row.height }, names, paintSource_);
    }
    slider("str", c, "strength", queryStrength_, 0.5f, 4, "%.2f", false, 1.5f);
    float tk = static_cast<float>(queryTargetK_), bk = static_cast<float>(queryBackK_);
    if (slider("tk", c, "target detail", tk, 1, 8, "%.0f", false, 3)) queryTargetK_ = static_cast<int>(std::lround(tk));
    if (slider("bk", c, "background detail", bk, 2, 32, "%.0f", false, 12)) queryBackK_ = static_cast<int>(std::lround(bk));
    for (size_t i = 0; i < regions_.size(); ++i) {
        const auto& q = regions_[i];
        ui_.label(nextRow(c, t.scaled(18)), timeLabel(q.t0) + " - " + timeLabel(q.t1) + fmt("   %.0f", q.f0) + fmt(" - %.0f Hz", q.f1), t.textDim, t.fontMono);
    }
    const Rect brow = nextRow(c, t.scaled(28));
    if (ui_.button(ui_.id("ext"), Rect{ brow.x, brow.y, brow.width * 0.6f, brow.height }, "Extract", Ui::ButtonStyle::Primary, false, !regions_.empty() && !worker_.busy()))
        startExtract();
    if (ui_.button(ui_.id("clr"), Rect{ brow.x + brow.width * 0.6f + 4, brow.y, brow.width * 0.4f - 4, brow.height }, "Clear boxes")) regions_.clear();
    if (extracted_) {
        c.y += t.padding;
        const Rect r2 = nextRow(c, t.scaled(28));
        if (ui_.button(ui_.id("pt"), Rect{ r2.x, r2.y, r2.width * 0.5f - 2, r2.height }, "Hear extracted")) player_.audition(extracted_);
        if (ui_.button(ui_.id("pr"), Rect{ r2.x + r2.width * 0.5f + 2, r2.y, r2.width * 0.5f - 2, r2.height }, "Hear remainder")) player_.audition(remainder_);
        if (ui_.button(ui_.id("ps"), nextRow(c), "stop audition")) player_.stopAudition();
        if (ui_.button(ui_.id("pe"), nextRow(c, t.scaled(28)), "Export extracted + remainder", Ui::ButtonStyle::Primary)) {
            const std::string dir = outputFolder();
            makeDirectories(dir);
            std::string err;
            const auto f = outputFormat_ ? SampleFormat::Float32 : SampleFormat::Pcm24;
            const std::string base = fileStem(path_);
            const double n = static_cast<double>(regions_.size());
            writeWav(joinPath(dir, base + "_extracted.wav"), *extracted_, f, &err);
            writeWav(joinPath(dir, base + "_remainder.wav"), *remainder_, f, &err);
            ui_.notify(err.empty() ? "exported to " + dir + fmt(" (%.0f boxes)", n) : err, err.empty() ? t.success : t.danger);
        }
    }
}

void App::outputTab(Rect c) {
    const auto& t = theme();
    ui_.label(nextRow(c), "Output", t.text, t.fontUiBold);
    ui_.label(nextRow(c, t.scaled(32)), "Files go beside the song in a folder named\n<song>_stemmy.", t.textFaint, t.fontSmall);
    ui_.label(nextRow(c), outputFolder(), t.textDim, t.fontSmall);
    {
        const Rect row = nextRow(c);
        ui_.labelDim(Rect{ row.x, row.y, row.width * 0.38f, row.height }, "format");
        ui_.combo(ui_.id("fmt"), Rect{ row.x + row.width * 0.38f, row.y, row.width * 0.62f, row.height }, { "WAV 24-bit", "WAV 32-bit float" }, outputFormat_);
    }
    ui_.checkbox(ui_.id("rate"), nextRow(c), "export at the song's own sample rate", exportAtOriginalRate_);
    c.y += t.padding;
    if (ui_.button(ui_.id("es"), nextRow(c, t.scaled(28)), "Export stems", Ui::ButtonStyle::Primary, false, final_ != nullptr && !worker_.busy())) exportStems();
    if (ui_.button(ui_.id("eo"), nextRow(c, t.scaled(28)), "Export one-shots", Ui::ButtonStyle::Normal, false, !events_.events.empty())) exportOneShots();
    if (ui_.button(ui_.id("em"), nextRow(c, t.scaled(28)), "Export events as MIDI", Ui::ButtonStyle::Normal, false, !events_.events.empty())) exportMidi();
    if (ui_.button(ui_.id("el"), nextRow(c, t.scaled(28)), "Export layer groups", Ui::ButtonStyle::Normal, false, !layers_.layers.empty())) exportLayers();
    if (ui_.button(ui_.id("ea"), nextRow(c, t.scaled(28)), "Save analysis report (JSON)", Ui::ButtonStyle::Normal, false, analysed_)) {
        makeDirectories(outputFolder());
        const std::string p = joinPath(outputFolder(), fileStem(path_) + "_analysis.json");
        writeTextFile(p, analysisToJson(analysis_));
        ui_.notify("wrote " + p, t.success);
    }
    c.y += t.padding;
    ui_.label(nextRow(c), "Presets", t.text, t.fontUiBold);
    const Rect prow = nextRow(c, t.scaled(28));
    if (ui_.button(ui_.id("ps"), Rect{ prow.x, prow.y, prow.width * 0.5f - 2, prow.height }, "Save preset...")) savePreset();
    if (ui_.button(ui_.id("pl"), Rect{ prow.x + prow.width * 0.5f + 2, prow.y, prow.width * 0.5f - 2, prow.height }, "Load preset...")) loadPreset();
    ui_.label(nextRow(c, t.scaled(32)), "Presets also drive stemmy-cli:\nstemmy-cli separate <folder> --preset p.json", t.textFaint, t.fontSmall);
    if (!lastExport_.empty()) {
        c.y += t.padding;
        if (ui_.button(ui_.id("open"), nextRow(c, t.scaled(28)), "Open the output folder"))
        {
            const int n = MultiByteToWideChar(CP_UTF8, 0, lastExport_.c_str(), -1, nullptr, 0);
            std::wstring w(n, L'\0');
            MultiByteToWideChar(CP_UTF8, 0, lastExport_.c_str(), -1, w.data(), n);
            ShellExecuteW(nullptr, L"open", w.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
    }
}

// ---------------------------------------------------------------------------
// Jobs

std::vector<std::string> App::sourceNames() const {
    std::vector<std::string> n = { "mix" };
    if (final_) for (const auto& s : final_->names) n.push_back(s);
    return n;
}

Audio App::sourceAudio(const std::string& name) const {
    if (final_)
        for (size_t i = 0; i < final_->names.size(); ++i)
            if (final_->names[i] == name) return final_->audio[i];
    return mix_ ? *mix_ : Audio{};
}

std::string App::outputFolder() const {
    if (path_.empty()) return {};
    return joinPath(parentPath(path_), fileStem(path_) + "_stemmy");
}

void App::openFile(const std::string& path) {
    if (worker_.busy()) { ui_.notify("busy - cancel the current job first", theme().warning); return; }
    player_.stop();
    auto orig = std::make_shared<Audio>();
    auto mix = std::make_shared<Audio>();
    worker_.start("loading", [path, orig, mix](const Progress& p) -> std::string {
        std::string err;
        p(0.1f, "decoding");
        if (!loadAudio(path, *orig, &err)) return err;
        p(0.5f, "resampling");
        *mix = toStereo(orig->sampleRate == 44100 ? *orig : resample(*orig, 44100));
        mix->sampleRate = 44100;
        return {};
    }, [this, path, orig, mix](const std::string& err) {
        if (!err.empty()) { ui_.notify("could not open: " + err, theme().danger, 6.0f); return; }
        path_ = path;
        original_ = orig;
        mix_ = mix;
        overviewMin_.clear();
        overviewMax_.clear();
        {
            const std::vector<float> m = mix_->mono();
            for (size_t a = 0; a < m.size(); a += kOverviewHop) {
                float lo = 0, hi = 0;
                for (size_t i = a; i < std::min(m.size(), a + kOverviewHop); ++i) { lo = std::min(lo, m[i]); hi = std::max(hi, m[i]); }
                overviewMin_.push_back(lo);
                overviewMax_.push_back(hi);
            }
        }
        analysed_ = false;
        analysis_ = AnalysisResult{};
        raw_.reset();
        final_.reset();
        events_ = EventMap{};
        layers_ = LayerModel{};
        layerRenders_.clear();
        regions_.clear();
        extracted_.reset();
        remainder_.reset();
        sep_.overrides.clear();
        selectedSection_ = -1;
        viewStart_ = 0;
        secondsPerPixel_ = mix_->seconds() / std::max(200.0f, timelineArea_.width - gutter_);
        window_.setTitle("stemmy - " + fileStem(path));
        refreshPlayback();
        startAnalysis();
    });
}

void App::startAnalysis() {
    if (!mix_ || worker_.busy()) return;
    auto res = std::make_shared<AnalysisResult>();
    auto note = std::make_shared<std::string>();
    AnalysisOptions o;
    o.modelsDir = modelsDir_;
    o.device = sep_.inference.device;
    o.eventSettings = eventSettings_;
    o.instrumentTimeline = !models_.empty();
    auto mix = mix_;
    worker_.start("analysing", [mix, o, res, note](const Progress& p) -> std::string {
        std::string err;
        if (!analyse(*mix, o, *res, p, &err)) return err.empty() ? "analysis failed" : err;
        *note = err;
        return {};
    }, [this, res, note](const std::string& err) {
        if (!err.empty()) { ui_.notify(err, theme().danger, 6.0f); return; }
        analysis_ = std::move(*res);
        analysisNote_ = *note;
        analysed_ = true;
        events_ = analysis_.events;
        eventAudio_ = mix_;
        if (!note->empty()) ui_.notify(*note, theme().warning, 6.0f);
        rebuildSpectrumTexture();
        ui_.notify(fmt("%.1f BPM, ", analysis_.bpm) + analysis_.key + ", " + std::to_string(analysis_.sections.size()) + " sections, "
                   + std::to_string(events_.clusters.size()) + " sound types", theme().accent, 5.0f);
    });
}

void App::rebuildSpectrumTexture() {
    const auto& img = analysis_.spectrum;
    if (img.frames <= 0) return;
    const int cols = std::min(img.frames, 8192);
    std::vector<std::uint32_t> px(static_cast<size_t>(cols) * img.bins);
    for (int x = 0; x < cols; ++x) {
        const int f0 = static_cast<int>(static_cast<long long>(x) * img.frames / cols);
        const int f1 = std::max(f0 + 1, static_cast<int>(static_cast<long long>(x + 1) * img.frames / cols));
        for (int b = 0; b < img.bins; ++b) {
            float v = -200;
            for (int f = f0; f < f1; ++f) v = std::max(v, img.db[static_cast<size_t>(f) * img.bins + b]);
            px[static_cast<size_t>(img.bins - 1 - b) * cols + x] = heat((v + 90.0f) / 80.0f);
        }
    }
    if (spectrumTexture_) renderer_.destroyTexture(spectrumTexture_);
    spectrumTexture_ = renderer_.createTexture(px.data(), cols, img.bins);
    spectrumColumns_ = cols;
}

void App::startSeparation() {
    if (!mix_ || worker_.busy() || models_.empty()) return;
    auto raw = std::make_shared<RawStems>();
    auto fin = std::make_shared<FinalStems>();
    auto mix = mix_;
    const SeparationSettings s = sep_;
    const auto models = models_;
    worker_.start("separating", [mix, s, models, raw, fin](const Progress& p) -> std::string {
        std::string err;
        Progress sub = p;
        sub.report = [&p](float f, const std::string& st) { p(f * 0.92f, st); };
        if (!runModels(*mix, models, s, *raw, sub, &err)) return err;
        Progress post = p;
        post.report = [&p](float f, const std::string& st) { p(0.92f + f * 0.08f, st); };
        *fin = postProcess(*raw, s, post);
        return {};
    }, [this, raw, fin](const std::string& err) {
        if (!err.empty()) { ui_.notify("separation: " + err, theme().danger, 8.0f); return; }
        raw_ = raw;
        final_ = fin;
        solo_.assign(final_->names.size(), false);
        mute_.assign(final_->names.size(), false);
        monitorOriginal_ = false;
        refreshPlayback();
        std::string fallback;
        for (const auto& n : raw_->loadNotes) if (n.find(": CPU - ") != std::string::npos) fallback = n;
        if (fallback.size() > 180) fallback = fallback.substr(0, 177) + "...";
        if (!fallback.empty()) ui_.notify("GPU not used: " + fallback + "  (details: stemmy-cli selftest)", theme().warning, 12.0f);
        else ui_.notify("separated on " + raw_->deviceNote + " - tweak freely, the models will not re-run", theme().success, 6.0f);
    });
}

void App::schedulePost() {
    if (raw_) postDelay_ = 0.35f;
}

void App::startPost() {
    if (!raw_) return;
    postDelay_ = -1;
    auto raw = raw_;
    auto fin = std::make_shared<FinalStems>();
    const SeparationSettings s = sep_;
    worker_.start("post-processing", [raw, s, fin](const Progress& p) -> std::string {
        *fin = postProcess(*raw, s, p);
        return p.cancelled() ? "cancelled" : "";
    }, [this, fin](const std::string& err) {
        if (!err.empty()) return;
        const bool sameShape = final_ && final_->names == fin->names;
        final_ = fin;
        if (!sameShape) { solo_.assign(final_->names.size(), false); mute_.assign(final_->names.size(), false); }
        refreshPlayback();
    });
}

void App::refreshPlayback() {
    std::vector<std::shared_ptr<const Audio>> tracks;
    if (final_ && !monitorOriginal_) {
        finalShared_.clear();
        for (const auto& a : final_->audio) finalShared_.push_back(std::shared_ptr<const Audio>(final_, &a));
        tracks = finalShared_;
    } else if (mix_) {
        tracks.push_back(mix_);
    }
    const double pos = player_.position();
    player_.setTracks(tracks);
    player_.seek(pos);
    if (final_ && !monitorOriginal_) {
        const bool anySolo = std::find(solo_.begin(), solo_.end(), true) != solo_.end();
        for (size_t i = 0; i < tracks.size(); ++i)
            player_.setGain(i, mute_[i] || (anySolo && !solo_[i]) ? 0.0f : 1.0f);
    }
}

void App::startEvents() {
    if (!mix_ || worker_.busy()) return;
    const auto names = sourceNames();
    const std::string src = names[std::clamp(eventSource_, 0, static_cast<int>(names.size()) - 1)];
    auto audio = std::make_shared<Audio>(sourceAudio(src));
    auto map = std::make_shared<EventMap>();
    const EventSettings s = eventSettings_;
    worker_.start("finding events", [audio, map, s, src](const Progress& p) -> std::string {
        p(0.2f, "onsets in " + src);
        map->source = src;
        detectEvents(*audio, s, *map);
        return {};
    }, [this, map, audio](const std::string& err) {
        if (!err.empty()) return;
        events_ = std::move(*map);
        eventAudio_ = audio;
        selectedCluster_ = -1;
        ui_.notify(std::to_string(events_.events.size()) + " events, " + std::to_string(events_.clusters.size()) + " sound types", theme().accent);
    });
}

void App::startLayers() {
    if (!mix_ || worker_.busy()) return;
    const auto names = sourceNames();
    const std::string src = names[std::clamp(layerSource_, 0, static_cast<int>(names.size()) - 1)];
    auto audio = std::make_shared<Audio>(sourceAudio(src));
    auto model = std::make_shared<LayerModel>();
    const LayerSettings s = layerSettings_;
    worker_.start("finding layers", [audio, model, s, src](const Progress& p) -> std::string {
        if (!discoverLayers(*audio, s, *model, p)) return "cancelled";
        model->source = src;
        return {};
    }, [this, model, audio](const std::string& err) {
        if (!err.empty()) return;
        layers_ = std::move(*model);
        layerAudio_ = audio;
        ui_.notify(std::to_string(layers_.layers.size()) + " layers in " + layers_.source, theme().accent);
    });
}

void App::startExtract() {
    if (!mix_ || worker_.busy() || regions_.empty()) return;
    const auto names = sourceNames();
    const std::string src = names[std::clamp(paintSource_, 0, static_cast<int>(names.size()) - 1)];
    auto audio = std::make_shared<Audio>(sourceAudio(src));
    auto target = std::make_shared<Audio>(), rest = std::make_shared<Audio>();
    const auto regions = regions_;
    const float strength = queryStrength_;
    const int tk = queryTargetK_, bk = queryBackK_;
    worker_.start("extracting", [=](const Progress& p) -> std::string {
        std::string err;
        if (!extractByExample(*audio, regions, tk, bk, strength, *target, *rest, p, &err)) return err.empty() ? "cancelled" : err;
        return {};
    }, [this, target, rest](const std::string& err) {
        if (!err.empty()) { ui_.notify(err, theme().danger); return; }
        extracted_ = target;
        remainder_ = rest;
        player_.audition(extracted_);
        ui_.notify("extracted - playing it now", theme().success);
    });
}

void App::exportStems() {
    if (!final_ || worker_.busy()) return;
    auto fin = final_;
    const std::string dir = outputFolder(), base = fileStem(path_);
    const int rate = exportAtOriginalRate_ && original_ ? original_->sampleRate : 44100;
    const auto f = outputFormat_ ? SampleFormat::Float32 : SampleFormat::Pcm24;
    const std::string preset = settingsToJson(sep_, eventSettings_, layerSettings_);
    worker_.start("exporting", [=](const Progress& p) -> std::string {
        if (!makeDirectories(dir)) return "could not create " + dir;
        std::string err;
        for (size_t i = 0; i < fin->names.size(); ++i) {
            p(float(i) / fin->names.size(), "writing " + fin->names[i]);
            Audio a = rate != fin->audio[i].sampleRate ? resample(fin->audio[i], rate) : fin->audio[i];
            if (!writeWav(joinPath(dir, base + "_" + fin->names[i] + ".wav"), a, f, &err)) return err;
        }
        writeTextFile(joinPath(dir, base + "_settings.json"), preset);
        return {};
    }, [this, dir](const std::string& err) {
        if (!err.empty()) { ui_.notify(err, theme().danger); return; }
        lastExport_ = dir;
        ui_.notify("stems written to " + dir, theme().success, 6.0f);
    });
}

void App::exportOneShots() {
    if (events_.events.empty() || !eventAudio_ || worker_.busy()) return;
    auto map = std::make_shared<EventMap>(events_);
    auto audio = eventAudio_;
    const EventSettings s = eventSettings_;
    const std::string dir = joinPath(outputFolder(), "oneshots_" + events_.source);
    const auto f = outputFormat_ ? SampleFormat::Float32 : SampleFormat::Pcm24;
    auto count = std::make_shared<int>(0);
    worker_.start("writing one-shots", [=](const Progress& p) -> std::string {
        std::string err;
        p(0.1f, "writing clips");
        *count = stm::exportOneShots(*audio, *map, s, dir, f, &err);
        return *count > 0 ? std::string() : (err.empty() ? "nothing to write" : err);
    }, [this, dir, count](const std::string& err) {
        if (!err.empty()) { ui_.notify(err, theme().danger); return; }
        lastExport_ = dir;
        ui_.notify(std::to_string(*count) + " clips written to " + dir, theme().success, 6.0f);
    });
}

void App::exportMidi() {
    if (events_.events.empty()) return;
    MidiOptions o;
    o.bpm = analysis_.bpm > 0 ? analysis_.bpm : 120.0f;
    o.beats = analysis_.beats;
    makeDirectories(outputFolder());
    const std::string p = joinPath(outputFolder(), fileStem(path_) + "_events_" + events_.source + ".mid");
    std::string err;
    if (writeEventMidi(p, events_, o, &err)) { lastExport_ = outputFolder(); ui_.notify("wrote " + p, theme().success, 5.0f); }
    else ui_.notify(err, theme().danger);
}

void App::exportLayers() {
    if (layers_.layers.empty() || !layerAudio_ || worker_.busy()) return;
    auto model = std::make_shared<LayerModel>(layers_);
    auto audio = layerAudio_;
    const float pexp = layerSettings_.maskExponent;
    const std::string dir = joinPath(outputFolder(), "layers_" + layers_.source), base = fileStem(path_);
    const auto f = outputFormat_ ? SampleFormat::Float32 : SampleFormat::Pcm24;
    worker_.start("rendering layers", [=](const Progress& p) -> std::string {
        if (!makeDirectories(dir)) return "could not create " + dir;
        p(0.1f, "rendering");
        auto groups = renderLayerGroups(*audio, *model, pexp);
        std::string err;
        for (auto& [g, a] : groups) {
            std::string name;
            for (const auto& L : model->layers) if (L.group == g && L.include) { name = L.name; break; }
            for (char& ch : name) if (ch == ' ' || ch == '/' || ch == '\\' || ch == ':') ch = '-';
            if (!writeWav(joinPath(dir, base + fmt("_group%02.0f_", g + 1) + name + ".wav"), a, f, &err)) return err;
        }
        return {};
    }, [this, dir](const std::string& err) {
        if (!err.empty()) { ui_.notify(err, theme().danger); return; }
        lastExport_ = dir;
        ui_.notify("layer groups written to " + dir, theme().success, 6.0f);
    });
}

void App::savePreset() {
    const std::string p = acm::platform::saveFileDialog(window_.handle(), "Save preset", { { "stemmy preset", "*.json" } }, {}, "preset.json", "json");
    if (p.empty()) return;
    if (writeTextFile(p, settingsToJson(sep_, eventSettings_, layerSettings_))) ui_.notify("saved " + p, theme().success);
}

void App::loadPreset() {
    const std::string p = acm::platform::openFileDialog(window_.handle(), "Load preset", { { "stemmy preset", "*.json" } });
    if (p.empty()) return;
    std::string text, err;
    SeparationSettings s = sep_;
    EventSettings e = eventSettings_;
    LayerSettings l = layerSettings_;
    if (!readTextFile(p, text) || !settingsFromJson(text, s, e, l, &err)) { ui_.notify("could not read preset: " + err, theme().danger); return; }
    // Section overrides in a preset are keyed by label; re-time them to this song.
    std::vector<SectionOverride> mapped;
    for (const auto& sec : analysis_.sections)
        for (const auto& o : s.overrides)
            if (!o.label.empty() && sec.label.rfind(o.label.substr(0, 1), 0) == 0) {
                SectionOverride m = o;
                m.start = sec.start; m.end = sec.end; m.label = sec.label;
                mapped.push_back(m);
                break;
            }
    s.overrides = mapped;
    sep_ = s;
    eventSettings_ = e;
    layerSettings_ = l;
    schedulePost();
    ui_.notify("loaded " + p, theme().success);
}

} // namespace stm::app
