// The stemmy window: analysis up front, separation with every knob exposed,
// discovery of layers and one-shots, and export.
#pragma once

#include "Player.h"
#include "Worker.h"

#include "engine/Analysis.h"
#include "engine/Layers.h"
#include "engine/Separator.h"
#include "gfx/FontAtlas.h"
#include "gfx/Renderer.h"
#include "platform/Window.h"
#include "ui/Ui.h"

#include <memory>
#include <string>
#include <vector>

namespace stm::app {

using acm::gfx::Colour;
using acm::gfx::Rect;
using acm::gfx::Vec2;

class App {
public:
    bool initialise(const std::string& fileToOpen);
    int run();
    const std::string& errorText() const { return error_; }
    void shutdown();

private:
    enum class Tab { Stems, Sections, Events, Layers, Paint, Output };

    void frame(float dt);
    void layout();
    void toolbar(const Rect& r);
    void timeline(const Rect& r);
    void sidePanel(const Rect& r);
    void statusBar(const Rect& r);

    void stemsTab(Rect r);
    void sectionsTab(Rect r);
    void eventsTab(Rect r);
    void layersTab(Rect r);
    void paintTab(Rect r);
    void outputTab(Rect r);

    // A labelled slider with its value printed; returns true when it moved.
    bool slider(const char* id, Rect& row, const char* label, float& value, float lo, float hi,
                const char* format, bool logScale = false, float defaultValue = 0.0f);
    bool stemEditor(Rect& row, PostSettings& post, const char* idPrefix);
    Rect nextRow(Rect& cursor, float height = 0.0f);

    // Jobs.
    void openFile(const std::string& path);
    void startAnalysis();
    void startSeparation();
    void schedulePost();
    void startPost();
    void startEvents();
    void startLayers();
    void startExtract();
    void exportStems();
    void exportOneShots();
    void exportMidi();
    void exportLayers();
    void savePreset();
    void loadPreset();

    void rebuildSpectrumTexture();
    void refreshPlayback();
    Audio sourceAudio(const std::string& name) const;
    std::vector<std::string> sourceNames() const;
    std::string outputFolder() const;

    // Timeline mapping.
    float timeToX(double t) const;
    double xToTime(float x) const;

    acm::platform::Window window_;
    acm::gfx::Renderer renderer_;
    acm::gfx::FontAtlas fonts_;
    acm::gfx::TextureId fontTexture_ = 0;
    acm::ui::Ui ui_;
    acm::ui::InputState input_;
    Player player_;
    Worker worker_;
    std::string error_;
    std::string modelsDir_;
    std::vector<ModelInfo> models_;
    std::string modelNote_;

    // The song.
    std::string path_;
    std::shared_ptr<Audio> original_;
    std::shared_ptr<Audio> mix_;          // stereo, 44.1 kHz
    std::vector<float> overviewMin_, overviewMax_;   // 1 value per kOverviewHop samples
    static constexpr int kOverviewHop = 256;
    AnalysisResult analysis_;
    bool analysed_ = false;
    std::string analysisNote_;

    // Separation.
    SeparationSettings sep_;
    EventSettings eventSettings_;
    LayerSettings layerSettings_;
    std::shared_ptr<RawStems> raw_;
    std::shared_ptr<FinalStems> final_;
    std::vector<std::shared_ptr<const Audio>> finalShared_;
    std::vector<bool> solo_, mute_;
    bool monitorOriginal_ = false;
    float postDelay_ = -1.0f;
    bool postPending_ = false;

    // Discovery.
    EventMap events_;
    int eventSource_ = 0;
    std::string eventSourceName_ = "mix";
    std::shared_ptr<Audio> eventAudio_;
    LayerModel layers_;
    int layerSource_ = 0;
    std::shared_ptr<Audio> layerAudio_;
    std::vector<std::pair<int, std::shared_ptr<const Audio>>> layerRenders_;
    std::vector<QueryRegion> regions_;
    bool painting_ = false;
    Vec2 paintStart_{};
    float queryStrength_ = 1.5f;
    int queryTargetK_ = 3, queryBackK_ = 12;
    std::shared_ptr<const Audio> extracted_, remainder_;
    int paintSource_ = 0;

    // View.
    Tab tab_ = Tab::Stems;
    int selectedSection_ = -1;
    int selectedCluster_ = -1;
    double viewStart_ = 0.0;
    double secondsPerPixel_ = 0.05;
    Rect timelineArea_{};
    float gutter_ = 140.0f;
    float lanesTop_ = 1e9f;        // last frame's, to route the mouse wheel
    float laneContent_ = 0.0f;
    acm::gfx::TextureId spectrumTexture_ = 0;
    int spectrumColumns_ = 0;
    std::string expandedStem_ = "vocals";
    int outputFormat_ = 0;   // 0 = 24-bit, 1 = 32-bit float
    bool exportAtOriginalRate_ = true;
    std::string lastExport_;
};

} // namespace stm::app
