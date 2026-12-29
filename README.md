# AIONPU

An experimental Android application for running quantized **Diffusion Transformer (DiT)** models locally on **Qualcomm Snapdragon Hexagon NPU (HTP0)** hardware—with native multi-LoRA stacking, trigger-word management, Img2Img, VAE tiling, and an on-device LoRA dataset builder (**My LoRA Kit**).

> **Status:** Active personal and experimental build tested primarily on **POCO F6 (Snapdragon 8s Gen 3, 12 GB RAM)**.

---

## Features

- **On-Device Hexagon NPU Inference:** Runs split-DiT models directly from local storage (`/sdcard/AIONPU/models/...`) through a native JNI bridge (`libaionpu_dit_jni.so` + `libdit_engine.so`).
- **Multi-LoRA Stacking:** Load, import, preset, and stack multiple `.safetensors` LoRA adapters natively in a single generation pass.
- **Auto-Append Trigger Words:** Manage per-LoRA trigger words and automatically inject them into prompts.
- **My LoRA Kit:** Built-in dataset builder workflow for organizing and preparing custom LoRA training sets directly on Android.
- **Text-to-Image & Image-to-Image:** Supports init-image picking, adjustable denoise strength, quick prompt tags, custom seeds, and optional negative prompts (automatically disabled at CFG `1.0` for distilled models).
- **Model-Aware Controls:** Profile-specific resolution presets, automatic snap-to-multiple sizing, sampler/scheduler controls, and **VAE Tiling** (`Auto` / `On` / `Off`, configurable tile size) to reduce peak RAM usage.
- **Step-Boundary Cancellation:** Cancel active generations cleanly via the native bridge.
- **Multi-Tab Workspace:** Includes **Generate**, **Classify**, **Benchmark**, and **Settings & Guide** (with an in-app Explanation Guide).

---

## Supported Model Profiles

Model profiles are mapped directly to `abiKind` indices inside `DitModelProfile` (`AionpuSettings.kt`) and forwarded to the native DiT engine:

| Profile | `abiKind` | Type | Default / Notes |
| :--- | :---: | :--- | :--- |
| **Z-Image Turbo** | `0` | Split-DiT Image (6B) | **Verified on POCO F6 (HTP0).** 8 steps, CFG `1.0`, `euler`, snap `16px`, Apache 2.0. |
| **FLUX.2 Klein** | `1` | Split-DiT Image (4B) | Lightweight 4-step DiT profile (requires base `Qwen3-4B` TE + FLUX.2 VAE). |
| **Qwen-Image 2.1** | `2` | Split-DiT Image (7B) | Heavy on 12 GB RAM due to `Qwen3-VL-8B` text encoder footprint. |
| **Wan 2.2 TI2V** | `3` | DiT Video | Experimental text/image-to-video profile. |

### Why SDXL / Illustrious-XL Is Not Supported

Although `libdit_engine.so` is derived from `stable-diffusion.cpp` and contains legacy SDXL symbols internally, **single-file SDXL checkpoints (such as Illustrious-XL) do not run in AIONPU**:

1. **Split-DiT Native ABI:** `libdit_engine.so` only exposes `dit_engine_get_api`, and `DitNativeBridge.nativeCreateContext(...)` only passes split-DiT file paths (`diffusionModelPath`, `llmPath`, `llmVisionPath`, `vaePath`, `t5xxlPath`, `taesdPath`). It does not expose a single-file `model_path` or separate CLIP-L / CLIP-G loader paths, causing `new_sd_ctx` initialization to fail on SDXL checkpoints.
2. **Hexagon v73 Limitation:** Snapdragon 8s Gen 3 uses the Hexagon v73 NPU, which is generally excluded from compiled QNN SDXL NPU pipelines (typically targeting 8 Gen 3 / 8 Elite and newer).

---

## Technical Architecture

```text
Kotlin UI (Generate / Settings / My LoRA Kit)
        │
        ▼
DitNativeBridge.kt  (JNI declarations & progress/log callbacks)
        │
        ▼
libaionpu_dit_jni.so  (Thin C++ JNI wrapper, HTP/ADSP library paths)
        │
        ▼
libdit_engine.so  (Native DiT runtime exporting `dit_engine_get_api`)
```

### Key Implementation Notes

- **Direct Disk Paths:** Models are read straight from `/sdcard/AIONPU/models/...` using optional `mmap` / disk streaming rather than copying multi-gigabyte files into app-private storage.
- **Cancel Generation Latency:** Cancellation is checked at **native step boundaries** inside the sampling loop. Tapping **Cancel** signals the native bridge immediately, and generation halts as soon as the current diffusion step finishes.
- **Multi-LoRA Loading:** Active LoRA entries are passed natively into the engine and verified by tensor application logs during context/generation execution.

---

## Model Folder Setup

Place your quantized model files under `/sdcard/AIONPU/models/` (example for **Z-Image Turbo**):

```text
/sdcard/AIONPU/models/z-image-turbo/
├── <diffusion-model>.gguf
├── Qwen3-4B-Instruct-2507-Q4_0.gguf
└── <vae>.safetensors
```

1. Open **Settings & Guide → Controls**.
2. Tap **Auto-fill `/sdcard/AIONPU/models/z-image-turbo`** (or browse for each file manually).
3. On **Generate**, choose **Z-Image Turbo**, pick a resolution (`512x512` or `512x768` recommended on 12 GB RAM), and leave **VAE Tiling** on **Auto** or **On** for higher resolutions.
4. Optionally add one or more `.safetensors` LoRAs under the **LoRAs** card and enable **Auto-append LoRA trigger words**.

---

## Tested Hardware & Reference Timings

Tested on **POCO F6** (Snapdragon 8s Gen 3, Adreno 735, 12 GB RAM, external Peltier cooler):

| Test Case (`Z-Image Turbo`, `512x768`, 8 steps, CFG 1.0) | Observed Runtime |
| :--- | :---: |
| Baseline (no LoRA) | ~102.6 s |
| With LoRA active | ~358.6 s |

*(Timings vary depending on resolution, VAE tiling, quantization, LoRA count, background RAM pressure, and thermal throttling.)*

---

## Disclaimers

- **Personal & Experimental Project:** This repository is built for personal experimentation, on-device AI testing, and learning. APIs, UI layouts, and model compatibility may change without notice, and stability across other Android devices or SoCs is not assured.
- **AI-Assisted Development:** Parts of the Kotlin code, native integration debugging, and documentation in this repository were written and refined with AI assistance, with builds tested directly on-device.
- **No Bundled Model Weights:** No diffusion checkpoints, text encoders, VAEs, or LoRAs are included in this repository. You must obtain model weights independently and follow each model's respective license (for example, Apache 2.0 for Z-Image Turbo / FLUX.2 Klein 4B, or the Qwen Research License for Qwen-Image 2.1).
- **Third-Party & Upstream Components:** Native engine libraries (`libdit_engine.so`, `libaionpu_dit_jni.so`) build upon upstream projects including `stable-diffusion.cpp`, GGML, and Qualcomm Hexagon/QNN runtime interfaces. All trademarks, model names, and upstream libraries belong to their respective owners and remain subject to their original licenses.
- **Thermals & Memory Warning:** Local diffusion inference places heavy sustained load on mobile memory and SoC thermals. High resolutions or large text encoders can cause Android to terminate the app (OOM). Active cooling is recommended for repeated runs.
- **User Responsibility:** Open-weight local models may not include built-in content filters. You are solely responsible for all prompts, custom LoRAs, and content generated with this app.
