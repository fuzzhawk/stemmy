"""Export Demucs models to ONNX for stemmy.

The STFT and inverse STFT are taken out of the graph: stemmy computes them in
C++ (src/engine/DemucsModel.cpp) because ONNX's STFT support is uneven across
execution providers, and DirectML in particular. What remains is pure
convolution and attention, which every provider runs.

Each exported network takes
    mix  [1, 2, L]            the waveform segment, L = model segment length
    spec [1, 4, 2048, T]      complex-as-channels STFT of the segment
and returns
    freq [1, S, 4, 2048, T]   per-source complex spectra (CaC)
    time [1, S, 2, L]         per-source time-branch waveforms
The source is istft(freq) + time.

Usage:
    python tools/export_models.py --out models            # real weights (needs network)
    python tools/export_models.py --out m --random-test   # random weights, for CI tests
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from fractions import Fraction


class Core(torch.nn.Module):
    """HTDemucs.forward with the spectral transforms removed."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mix, spec):
        m = self.m
        x = spec
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
        if m.crosstransformer:
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_upsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_downsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
        S = len(m.sources)
        L = mix.shape[-1]
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, L)
        xt = xt * stdt[:, None] + meant[:, None]
        return x, xt


def reference_spec(m, mix):
    z = m._spec(mix)
    return m._magnitude(z)


def export_one(m, path, opset=17):
    # The fused attention fast path has no ONNX symbolic; the plain path does.
    torch.backends.mha.set_fastpath_enabled(False)
    m.eval()
    L = int(Fraction(m.segment) * m.samplerate)
    mix = torch.randn(1, 2, L) * 0.1
    spec = reference_spec(m, mix)
    core = Core(m).eval()
    with torch.no_grad():
        kwargs = dict(input_names=["mix", "spec"], output_names=["freq", "time"],
                      opset_version=opset)
        try:
            torch.onnx.export(core, (mix, spec), path, dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(core, (mix, spec), path, **kwargs)
    return L, int(spec.shape[-1])


def build_random_6s():
    from demucs.htdemucs import HTDemucs
    torch.manual_seed(0)
    m = HTDemucs(sources=["drums", "bass", "other", "vocals", "guitar", "piano"],
                 segment=Fraction(39, 5), channels=16, t_layers=1, bottom_channels=0)
    return m


def write_reference(m, out_dir, name):
    """Run the full PyTorch model on a fixed signal; the C++ tests compare against it."""
    import numpy as np
    sr = m.samplerate
    L = int(Fraction(m.segment) * sr)
    t = torch.arange(L) / sr
    g = torch.Generator().manual_seed(0)
    # Something music-like: a chord with a bass note, and a drum hit every half second.
    chord = sum(0.15 * torch.sin(2 * math.pi * f * t) for f in (110.0, 277.2, 329.6, 440.0))
    ph = torch.remainder(t, 0.5)
    hit = torch.exp(-ph * 30) * (torch.sin(2 * math.pi * 60 * ph) + 0.4 * torch.randn(L, generator=g))
    mix = torch.stack([chord + hit, 0.8 * chord + hit])[None].float()
    with torch.no_grad():
        out = m(mix)
    np.asarray(mix[0].numpy(), dtype="<f4").tofile(os.path.join(out_dir, name + ".in.f32"))
    np.asarray(out[0].numpy(), dtype="<f4").tofile(os.path.join(out_dir, name + ".out.f32"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--random-test", action="store_true")
    ap.add_argument("--models", default="htdemucs_6s,htdemucs_ft")
    ap.add_argument("--references", action="store_true",
                    help="also write PyTorch reference outputs to <out>/ref for the parity test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    manifest = {"version": 1, "models": []}
    reference_manifest = []

    if a.random_test:
        m = build_random_6s()
        L, T = export_one(m, os.path.join(a.out, "test_6s.onnx"))
        write_reference(m, a.out, "test_6s")
        manifest["models"].append({"name": "test_6s", "file": "test_6s.onnx",
                                   "sources": m.sources, "segment": L, "frames": T,
                                   "samplerate": m.samplerate, "take": m.sources})
    else:
        from demucs.pretrained import get_model
        from demucs.apply import BagOfModels
        for name in a.models.split(","):
            bag = get_model(name)
            subs = bag.models if isinstance(bag, BagOfModels) else [bag]
            weights = bag.weights if isinstance(bag, BagOfModels) else [[1.0] * len(bag.sources)]
            for i, (sub, w) in enumerate(zip(subs, weights)):
                file = f"{name}_{i}.onnx" if len(subs) > 1 else f"{name}.onnx"
                print("exporting", file, flush=True)
                L, T = export_one(sub, os.path.join(a.out, file))
                if a.references:
                    refdir = os.path.join(a.out, "ref")
                    os.makedirs(refdir, exist_ok=True)
                    write_reference(sub, refdir, file[:-5])
                    reference_manifest.append({"name": file[:-5], "file": "../" + file, "sources": sub.sources,
                                               "segment": L, "frames": T, "samplerate": sub.samplerate,
                                               "take": sub.sources})
                take = [s for s, wt in zip(sub.sources, w) if wt > 0]
                manifest["models"].append({"name": name, "file": file, "sources": sub.sources,
                                           "segment": L, "frames": T,
                                           "samplerate": sub.samplerate, "take": take})
    if reference_manifest:
        with open(os.path.join(a.out, "ref", "manifest.json"), "w") as f:
            json.dump({"version": 1, "models": reference_manifest}, f, indent=2)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    sys.exit(main())
