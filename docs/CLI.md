# stemmy-cli

```
stemmy-cli analyze  <input> [--json report.json] [--no-timeline]
stemmy-cli separate <input|folder> -o <dir> [options]
stemmy-cli oneshots <input> -o <dir> [--from <stem>] [event options] [--midi]
stemmy-cli discover <input> -o <dir> [--from <stem>] [--layers N]
stemmy-cli extract  <input> -o <dir> --region t0:t1:f0:f1 [--region ...] [--strength p]
stemmy-cli midi     <input> -o <file.mid> [--from <stem>] [--quantise 0.25]
```

Run with no arguments for every option. Examples:

```bat
:: every song in a folder, highest quality, 32-bit float
stemmy-cli separate D:\songs -o D:\stems --float

:: vocals and instrumental only, with the vocal top end tamed
stemmy-cli separate song.mp3 -o out --stems vocals,drums,bass,other --set vocals.highCutHz=16000

:: settings from the GUI, with its per-section overrides mapped onto this song
stemmy-cli separate song.flac -o out --preset chorus-wide.json --sections

:: a drum kit from the drum stem
stemmy-cli oneshots song.wav -o kit --from drums --clips-per-cluster 8 --midi

:: whatever lives at 2-4 kHz in the first ten seconds of the intro
stemmy-cli extract song.wav -o out --region 0:10:2000:4000
```

`--from <stem>` separates first (six stems) and works on that stem.
When the input is a folder, every audio file in it is processed.

## GPU check

```bat
stemmy-cli selftest
```

Prints which ONNX Runtime loaded (CUDA add-on or DirectML) and, for every
network, the CPU time and each GPU configuration's time and error against the
CPU. Errors below 2e-2 are fine; anything marked WRONG is not used, and
`<- used` marks the fastest correct setting, the one stemmy picks. Running
it also clears the remembered GPU verdicts, so the app checks again on its
next start. `--cpu` and `--gpu` on `separate` force a device; `set
STEMMY_ORT=directml` (or `cuda`) forces a runtime.
