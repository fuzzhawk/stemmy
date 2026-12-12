# stemmy

An offline stem separation lab for Windows 10. It listens to a song first -
tempo, key, sections, which instruments play where, and every discrete sound
in it - and then splits it, with every stage of the split exposed for
tweaking.

- **Up-front analysis.** Tempo and beat grid, key (per section too), song
  sections found by self-similarity and labelled so repeats share a letter
  (A, B, A2...), an instrument timeline showing where vocals, drums, bass,
  guitar, piano and other are audible, and an event map: every onset, grouped
  into sound types (kick-like, snare-like, hat-like, tonal C#3...) you can
  audition, rename and pick.
- **Six-stem separation** - vocals, drums, bass, guitar, piano, other - with
  Hybrid Transformer Demucs run through ONNX Runtime on the GPU or the CPU.
  NVIDIA cards (a GTX 1650 is fine) use CUDA through the optional CUDA
  add-on; other DirectX 12 cards use DirectML. Every GPU path is checked
  against the CPU before it is trusted, and the CPU takes over if a driver
  gets the maths wrong. The default
  ensemble uses the fine-tuned specialist network for each of drums, bass and
  vocals and the six-source network for guitar, piano and other.
- **Lots of knobs, none of which re-run the models.** The network output is
  cached; post-processing re-renders in a second or two. Per stem: gain, mask
  sharpness, re-mask amount, bleed threshold and reduction, low and high cut,
  noise gate. Globally: mask refinement passes and where the residual goes.
- **Per-section overrides.** Give the chorus different settings from the
  verse; apply one section's settings to every section with the same letter.
- **Discovery.** Find layers no model was trained on (pads, arps, risers,
  textures) by factorising the spectrogram, group them, export them. Paint
  boxes on the spectrogram around a sound and extract everything that sounds
  like it.
- **One-shots.** Pull every hit out of the mix or any stem, grouped by sound
  type, trimmed, faded and normalised, plus the cleanest example of each.
- **MIDI.** The event map as a MIDI file on the analysed beat grid: drum-like
  sounds on channel 10 with General MIDI notes, tonal ones at their pitch.
- **Output** as WAV 24-bit or 32-bit float, at the song's own sample rate.
- **CLI** for all of it, including batch processing of a folder, driven by the
  same presets the GUI saves.

## Getting it

Download `stemmy-windows-x64.zip` from the latest
[release](../../releases) or from the artifacts of the latest
[build](../../actions/workflows/build.yml) run, unzip it anywhere, run
`stemmy.exe`. The models are in the zip (about 900 MB); nothing is ever
downloaded, nothing leaves the machine.

## Using it

1. Drop a song on the window (WAV, MP3, FLAC, M4A/AAC, WMA, AIFF).
2. Analysis starts by itself. The spectrogram, sections, instrument timeline
   and event lane fill in.
3. Pick stems and quality, press **Separate**.
4. Solo and mute stems in the lanes, tweak in the **Stems** tab, override per
   section in **Sections**, pull out one-shots in **Events**, layers in
   **Layers**, painted sounds in **Paint**.
5. **Export**.

See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for every control, and
[docs/CLI.md](docs/CLI.md) for the command line.

## Building

See [docs/BUILDING.md](docs/BUILDING.md). In short: MSVC, CMake, the ONNX
Runtime DirectML NuGet package, and models exported with
`tools/export_models.py`. CI does all of it.

## Credits

- Separation networks: [Demucs](https://github.com/facebookresearch/demucs)
  (Hybrid Transformer Demucs, `htdemucs_6s` and `htdemucs_ft`), MIT licence,
  by Alexandre Défossez, Simon Rouard and Meta AI.
- Inference: [ONNX Runtime](https://onnxruntime.ai) with DirectML, or with
  CUDA and NVIDIA's CUDA/cuDNN libraries in the CUDA add-on (their licences
  are in `cuda\licenses`).
- The renderer, immediate-mode UI, window and WASAPI layers (`src/gfx`,
  `src/ui`, `src/platform`, `src/core`) come from
  [acomposter](https://github.com/fuzzhawk/acomposter).
