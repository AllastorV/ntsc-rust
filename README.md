<p align="left">
  <img src="assets/app_icon.png" width="56" height="56" alt="NTSC Rust icon" />
</p>

# NTSC Rust (`ntsc-rust`)

Cross-GPU **NTSC** and **VHS** analog video artifact studio written in Rust with `wgpu` compute shaders and `eframe`/`egui` — works across NVIDIA, AMD, and Intel GPUs with no CUDA dependency.

## Screenshots

| Studio Main View (`RGM` Preset) | Interactive Split Compare (`yobelkcip` Preset) |
| --- | --- |
| ![Studio Main View](docs/screenshots/studio-main.png) | ![Interactive Split Compare](docs/screenshots/studio-compare.png) |

## Features

- **Cross-GPU Compute Pipeline (`wgpu`):** Full RGB → YIQ conversion, composite preemphasis, scanline IIR filtering, subcarrier modulation/demodulation, Stockham radix-2 FFT ringing (`ringing1` + `ringPattern.npy` `ringing2`), Lanczos-4 2x chroma blur, and VHS tape emulation run directly in VRAM over Vulkan, DX12, or Metal — with automatic multi-threaded CPU fallback (`rayon` + `rustfft`).
- **Complete `ntsCuda` & `ntscQT` Parity:** All video sliders, effect switches, Pro Mode controls, deterministic Seed generator (`Random`), 4 built-in templates (`yobelkcip`, `Master Nama`, `RGM`, `JaneLon`), and lenient `ntsCuda`/`ntscQT` JSON config import & export.
- **Additional Engine Controls Exposed:** Strengthened `VHS Tape Speed (SP / LP / EP)` with automatic VHS emulation activation, `Subcarrier Amplitude` & `Subcarrier Decode Amp`, `Preemphasis Cutoff`, and sliding-window `Interlaced` fields.
- **Modern Dark NLE Studio UI:** Custom CRT/VHS studio icon, 44px top studio header, collapsible inspector with hairline sliders and toggle pills, full-width timeline scrubber (`MM:SS.ff` timecode), instant frame-by-frame scrubbing by default + opt-in `Live Preview`, on-canvas draggable vertical `Compare` split, drag & drop, and URL image loading.
- **Hardware-Accelerated Export & Analog VHS Audio:** Export to `.mp4` (`NVENC` / `AMF` / `QSV` / `libx264`), lossless `FFV1` `.mkv`, or `.gif` with optional `2x` nearest-neighbor upscale and live synced render progress (`Pause` / `Stop`). Optional multi-stage FFmpeg VHS audio chain applies narrow mono linear track (`stereotools`), steep 24 dB/oct head EQ rolloff, `acompressor` + `tanh` magnetic tape saturation (`asoftclip`), capstan wow & flutter (`vibrato`), and band-limited pink tape hiss + 60 Hz hum.

## Performance

Measured on **NVIDIA GeForce RTX 3070 Ti** (`wgpu`, `RGM` preset):

| Working Resolution | Avg Frame Time | Throughput |
| --- | --- | --- |
| `1066x600` (600p default) | `~6.9 ms` | `~145 fps` |
| `1920x1080` (1080p HD) | `~16–19 ms` | `~53–62 fps` |

## Requirements

- Rust toolchain (`rustc` / `cargo`) to build from source.
- `ffmpeg` and `ffprobe` on `PATH` or placed next to `ntsc-rust.exe` for video import/export (still-image mode works standalone without FFmpeg).

## Build & Run

```powershell
cargo build --release
.\target\release\ntsc-rust.exe
```

Optional startup CLI flags:

```powershell
.\target\release\ntsc-rust.exe path\to\media.png --preset RGM --compare
```

## Credits & Attribution

- **[AllastorV/ntsCuda](https://github.com/AllastorV/ntsCuda)** — CUDA/Triton Python predecessor this Rust engine and studio were re-engineered from.
- **[JargeZ/ntscQT](https://github.com/JargeZ/ntscQT)** — Upstream preset format, UI workflows, and Python NTSC/VHS pipeline.
- **[zhuker/ntsc](https://github.com/zhuker/ntsc)** — Foundational NTSC/VHS composite signal simulation algorithms.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
