// Settings <-> JSON, shared by the GUI's presets and the CLI's --preset.
#pragma once

#include "Settings.h"

#include <string>

namespace stm {

std::string settingsToJson(const SeparationSettings& s, const EventSettings& e, const LayerSettings& l);
bool settingsFromJson(const std::string& json, SeparationSettings& s, EventSettings& e, LayerSettings& l,
                      std::string* error);

} // namespace stm
