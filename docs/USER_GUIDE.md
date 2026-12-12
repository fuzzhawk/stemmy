# stemmy user guide

## The window

- **Toolbar**: Open, the three steps (Analyse, Separate, Export stems),
  quality, device, transport, the "hear: stems / hear: mix" A/B switch, the
  output meter, and progress with Cancel while a job runs.
- **Timeline** (left): ruler (click to seek), sections, the spectrogram, and
  lanes below it - instrument timeline, events, layers, and after separation
  one lane per stem with **S**olo and **M**ute.
  - Mouse wheel scrolls, Ctrl+wheel zooms around the pointer.
  - Space plays and stops.
- **Panel** (right): six tabs, below.

## Analysis

Runs as soon as a song is opened.

| Result | How |
|---|---|
| Tempo, beats | Onset strength from a mel spectral flux, tempo from its autocorrelation, beats by dynamic programming |
| Key | Chroma against Krumhansl major and minor profiles; also per section |
| Sections | Beat-synchronous chroma + timbre, self-similarity, checkerboard novelty; sections with similar content share a letter |
| Instrument timeline | A quick draft separation with the six-source network; each stem's level over time, and the spans where it is audible |
| Events | Onsets, then timbre features (band shape, brightness, noisiness, decay, pitch) clustered with k-means, the count chosen by silhouette |

Hover a section for its time range and loudness; click it to edit its
override.

## Separation

**Quality** sets test-time shifts and segment overlap:

| Quality | Shifts | Overlap | Notes |
|---|---|---|---|
| draft | 0 | 0.10 | for checking settings |
| high | 1 | 0.25 | |
| highest | 2 | 0.50 | the default |
| extreme | 6 | 0.75 | slow; marginal gains |

Both can be overridden in the **Stems** tab. The tab also shows which network
produces which stem and how many network passes that adds up to.

**Ensemble**: *specialist per stem* takes drums, bass and vocals each from its
fine-tuned network and guitar, piano and other from the six-source network.
*Average every network* averages all networks that produce a stem (other is
always taken from a network that also separates guitar and piano - a
four-source "other" still contains them).

**Device**: auto uses the GPU and falls back to the CPU. The status bar
says which ran.

### Getting the GPU to work

There are two GPU paths:

- **CUDA** (NVIDIA cards, e.g. a GTX 1650). Download
  `stemmy-cuda-addon-x64.zip` as well and unzip it into the stemmy folder,
  so that a `cuda` folder sits next to `stemmy.exe`. It is a separate
  download because NVIDIA's libraries are over a gigabyte. It needs an
  NVIDIA driver from 2023 or later (one that supports CUDA 12). When the
  folder is there and an NVIDIA GPU answers, stemmy uses it automatically.
- **DirectML** (any DirectX 12 card). Built in; used when the CUDA add-on is
  not installed.

The first time each network runs, stemmy runs a short test clip on the CPU
and on the GPU with several settings (graph optimisation levels; for
DirectML also without vendor "metacommand" kernels or fused operators). A
setting is only used if its result matches the CPU, and of those the fastest
wins. If none match, or the GPU is slower than the CPU, that network runs on
the CPU and a yellow note says why. The verdicts are remembered in
`%LOCALAPPDATA%\stemmy\gpu-check.json`, so later starts skip the test.
They are re-checked when the driver, the GPU, the runtime or a model file
changes, and whenever you run `stemmy-cli selftest`.

To see what happens on your machine, open a Command Prompt in the stemmy
folder and run `stemmy-cli selftest`. It shows which runtime loaded, and for
every network, the time and the error against the CPU for each GPU
configuration.

## Post-processing (Stems tab)

None of this re-runs the networks; it re-renders from their cached output.

- **mask refinement passes** - the soft mask is rebuilt from its own output
  this many times. More passes separate harder and sound more processed.
- **residual goes to** - whatever the stems do not account for: discarded,
  added to *other*, or exported as its own *residual* stem.

Per stem:

- **gain**
- **mask sharpness** - exponent of the soft mask, |S|^p / Σ|S|^p. 1 is
  gentle, 2 is Wiener-like, 4+ is hard.
- **re-mask amount** - 0 keeps the network's own output, 1 replaces it with
  the masked mixture. Masking cannot add anything that is not in the mix, so
  higher values remove network artefacts but can thin the sound.
- **bleed threshold / bleed reduction** - where this stem owns less than the
  threshold share of a time-frequency bin, pull that bin down by the
  reduction. Good for hi-hat in the vocal, vocal reverb in the guitar.
- **low cut / high cut** - fourth-order, zero phase.
- **gate threshold / release** - a plain time-domain gate.
- The tick box disables the stem: it still takes part in the masks, so its
  sound does not leak into the others, but it is not exported.

## Sections tab

Tick a section to give it its own settings; the editor below then edits that
section only. *apply to every 'B' section* copies the settings to the
sections that repeat it. The loop button loops playback over the section.
**cross-fade** sets how gradually settings change at section edges.

## Events tab

Choose where to look (the mix or any separated stem - drums for a kit), set
sensitivity and press **Find events**. Each sound type can be renamed,
auditioned (its most typical, cleanest hit), given a MIDI note, and left out
of exports. **Re-group** re-clusters with a new count without re-detecting.

**Export one-shots** writes `oneshots_<source>/<type>/` folders with every
clip (or the N cleanest), `best.wav` for each type, and `oneshots.json`.

**Export MIDI** writes the events on the analysed beat grid.

## Layers tab

Non-negative matrix factorisation of the spectrogram: each layer is a
spectral shape and its activity over time, shown as a lane. Names are
guesses (low/mid/high, tonal/textured/noisy, hits/bed). Give layers the same
group number to export them together; untick to leave one out.

## Paint tab

Drag boxes on the spectrogram around a sound (Shift-drag works from any tab;
right-click deletes a box). **Extract** learns spectral templates from the
boxes, holds them fixed while free templates explain everything else, and
masks the source with the result: you get *extracted* and *remainder*.
**strength** sharpens the mask; **target detail** and **background detail**
are how many templates each side gets.

## Output tab

WAV 24-bit or 32-bit float, at the song's own sample rate or 44.1 kHz.
Everything lands in `<song>_stemmy` beside the song, with the settings used.
**Presets** save every setting; a preset's section overrides are matched to
the sections of whatever song it is loaded on by their letters.
