<p align="center">
  <img src="assets/branding/echolang_app_icon.png" alt="EchoLang App Icon" width="120" />
</p>

<h1 align="center">EchoLang</h1>

<p align="center">
  <strong>Offline Cross-Platform Mobile End-to-End Automatic Speech Recognition (ASR) &amp; Bidirectional Neural Machine Translation (NMT) for Igbo ⇄ English</strong>
</p>

<p align="center">
  <em>MSc Computer Science Research Project &amp; Dissertation — York St John University (London Campus)</em>
</p>

---

## Overview

**EchoLang** is a fully offline, privacy-preserving cross-platform mobile application (iOS & Android) built with **Flutter** that performs on-device **Igbo Speech-to-Text (STT)** and bidirectional **Igbo ⇄ English Neural Machine Translation (NMT)** without relying on cloud APIs.

### Academic Context
This repository originated as the software artefact and experimental platform for the MSc Computer Science dissertation:

> **Title:** *End-to-End Speech Recognition for Low-Resource Languages: A Cross-Platform Mobile ASR System for Igbo*  
> **Author:** Ikwegbu George Chinedu  
> **Institution:** Department of Computer Science, **York St John University — London Campus**  
> **Degree:** Master of Science (MSc) in Computer Science (January 2026)  
> **Supervisor:** Dr Sneha Verma  

Following dissertation submission, the codebase and experimental suite are being actively expanded with quantized model upgrades, domain fine-tuning, reproducible multi-benchmark ablations, and physical mobile profiling toward peer-reviewed publication. **This README is maintained as a living research log** and is updated continuously as new benchmark and data-collection phases complete.

### Why Igbo?
*Asụsụ Igbo* is a Niger-Congo language spoken by approximately **20 million people** primarily in southeastern Nigeria, featuring **tonal distinctions**, **diacritic-sensitive orthography** (`ị`, `ọ`, `ụ`, `ṅ`), and **over 30 dialectal variants**. Despite its speaker base, Igbo remains severely underrepresented in modern speech and language technologies due to limited transcribed audio corpora and the engineering difficulty of running neural speech models on resource-constrained mobile hardware. EchoLang addresses both gaps by pairing quantized open-source Transformer models with a unified cross-platform mobile inference pipeline.

---

## Key Features

- **100% On-Device & Offline Inference:** Speech recognition and translation run locally on the phone — zero audio leaves the device, preserving user privacy and working in low-connectivity environments.
- **Bidirectional Translation (`Igbo ⇄ English`):** Supports both live voice recording / audio file transcription (`Igbo → English`) and editable text translation in either direction (`Igbo → English` and `English → Igbo`), dynamically swapping ONNX sessions so only one translation model resides in RAM at a time.
- **`source.spm`-Guided Igbo Truecaser & Unicode NFC Normalizer:** Eliminates uncased-ASR → cased-NMT subword fragmentation (restoring proper nouns, months, and TitleCase-only vocabulary tokens in <1 ms) and normalizes decomposed diacritics before SentencePiece tokenization.
- **Configurable Autoregressive Decoding & Streaming Output:** Supports both Greedy (`Beam ×1`) and Beam Search (`Beam ×3`) decoding with live token-by-token UI streaming, strict MarianMT `bad_words_ids` (`<pad>`) logit masking, and repetition guards.
- **Tactile Recording UX:** Supports both tap-to-toggle and press-and-hold voice capture with synthesized pure-Dart PCM16 start/stop chimes, haptic feedback, and bundled Igbo sample recordings.

---

## Technology Stack & Languages

| Layer | Language / Technology | Role in EchoLang |
| :--- | :--- | :--- |
| **Cross-Platform App & Inference Logic** | **Dart (`^3.5.1`)**, **Flutter** (AOT ARM64) | Cross-platform UI, custom pure-Dart **SentencePiece Unigram Viterbi tokenizer** (protobuf parser for `source.spm`), `source.spm`-guided truecaser, Unicode NFC normalizer, MarianMT greedy/beam decoder, and pure-Dart PCM16 audio feedback synthesizer (`lib/`). |
| **On-Device ASR Engine** | **C / C++** (`whisper.cpp` v1.9.5 via `whisper_ggml ^2.14.1`) | Runs quantized GGML Whisper models on CPU with Apple Accelerate (iOS) and ARM NEON (Android). |
| **On-Device NMT Engine** | **C++ / Native FFI** (ONNX Runtime via `flutter_onnxruntime ^1.10.0`) | Executes MarianMT encoder/decoder ONNX graphs locally with per-step tensor memory lifecycle management. |
| **iOS Native Platform** | **Swift**, **Swift Package Manager (SwiftPM)**, Storyboard | **100% SwiftPM integration** (CocoaPods fully deintegrated), iOS `16.0+` deployment target, native Apple Silicon `arm64` simulator & device support, launch screen & app icon set. |
| **Android Native Platform** | **Kotlin**, **Gradle**, XML | Android API 21–35 support, API 26 adaptive launcher icons, API 31+ splash screen, microphone & media permissions. |
| **Audio Capture & Processing** | `record ^6.1.2`, `just_audio ^0.10.5`, `ffmpeg_kit_flutter_new_min` | Cross-platform AAC-LC recording, playback, and canonical `16 kHz` mono 16-bit PCM WAV conversion. |
| **ML Training, Quantization & Benchmarking** | **Python 3**, **PyTorch**, **Hugging Face** (`transformers`, `datasets`, `huggingface_hub`), **ONNX / ONNX Runtime**, `sacrebleu`, `jiwer`, `sentencepiece`, `matplotlib`, **CMake** | Model conversion (`whisper.cpp`), dynamic/selective INT8 quantization, T4 GPU fine-tuning, paired bootstrap significance testing, and camera-ready table/figure generation (`research/scripts/`). |

---

## System Architecture

```mermaid
flowchart LR
    A["Igbo Audio<br/>(Live Mic .m4a / Asset .mp3)"] --> B["FFmpeg Normalization<br/>(16 kHz Mono PCM16 WAV)"]
    B --> C["On-Device ASR<br/>NCAIR1/Igbo-ASR<br/>(whisper.cpp GGML Q5_1)"]
    C --> D["Text Bridge<br/>Unicode NFC +<br/>source.spm Truecaser"]
    D --> E["Pure-Dart SentencePiece<br/>Unigram Viterbi Tokenizer"]
    E --> F["On-Device NMT<br/>Fine-Tuned MarianMT ONNX<br/>(Full-INT8 127 MB, Beam/Greedy)"]
    F --> G["Streaming English Output<br/>(or Reverse EN → IG Text)"]
```

---

## Hugging Face Models Evaluated & Empirical Comparison

### 1. Automatic Speech Recognition (ASR) Models — Table 1 (`FLEURS ig_ng` Test, $n = 150$, 1,000-iter Bootstrap)

Evaluated using the exact `whisper.cpp` C++ inference backend embedded in EchoLang (T4 GPU CUDA, seed `42`, `jiwer` normalization; full table & LaTeX in [`research/benchmarks/out/paper_tables.md`](./research/benchmarks/out/paper_tables.md) and [`paper_tables.tex`](./research/benchmarks/out/paper_tables.tex)):

| Model | Params | Size (MB) | WER (%) | WER 95% CI | CER (%) | WER No-Dia (%) | CER No-Dia (%) | Mean Lat (s) | RTF | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| [`openai/whisper-tiny`](https://huggingface.co/openai/whisper-tiny) (Zero-Shot, `FP16`) | 39M | 74.1 | 104.22 | `[100.9, 109.7]` | 66.65 | 103.11 | 62.76 | 2.488 | 0.138 | Baseline |
| [`benjaminogbonna/whisper-tiny-igbo`](https://huggingface.co/benjaminogbonna/whisper-tiny-igbo) (`FP32`) | 39M | 144.6 | 146.81 | `[125.9, 169.2]` | 133.88 | 146.31 | 129.47 | 7.556 | 0.420 | Superseded Prototype |
| [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) (Zero-Shot, `FP16`) | 244M | 465.0 | 127.77 | `[116.3, 140.1]` | 83.75 | 125.83 | 79.78 | 6.673 | 0.371 | Baseline |
| [`NCAIR1/Igbo-ASR`](https://huggingface.co/NCAIR1/Igbo-ASR) (Small, `FP16`) | 244M | 465.0 | 49.16 | `[44.9, 54.2]` | 19.32 | 42.98 | 16.04 | 1.716 | 0.095 | Reference |
| [`NCAIR1/Igbo-ASR`](https://huggingface.co/NCAIR1/Igbo-ASR) (Small, `Q8_0`) | 244M | 252.2 | **47.92** | `[44.6, 51.0]` | **18.30** | **41.87** | **15.06** | 1.576 | 0.088 | Best Accuracy |
| **[`NCAIR1/Igbo-ASR`](https://huggingface.co/NCAIR1/Igbo-ASR) (Small, `Q5_1`)** | **244M** | **181.3** | **48.70** | **`[45.2, 52.0]`** | **18.82** | **42.55** | **15.45** | **1.520** | **0.084** | **Deployed in App** |
| [`NCAIR1/Igbo-ASR`](https://huggingface.co/NCAIR1/Igbo-ASR) (Small, `Q4_0`) | 244M | **138.7** | 49.32 | `[46.0, 52.7]` | 19.42 | 43.66 | 16.07 | **1.464** | **0.081** | Smallest Footprint |

<p align="center">
  <img src="research/benchmarks/figures/fig1_asr_pareto.png" alt="Igbo ASR Accuracy vs Mobile Model Footprint" width="760" />
</p>

**Key ASR Findings:**
- **−66.8% Relative WER Reduction & −85.9% Relative CER Reduction:** Upgrading from `whisper-tiny-igbo` (`146.81%` WER / `133.88%` CER) to deployed `NCAIR1/Igbo-ASR Q5_1` (`48.70%` WER / `18.82%` CER) cuts WER by **−66.8%** (and **−61.9%** vs. zero-shot `Whisper-Small` at `127.77%`).
- **Flat Quantization Pareto Curve (−70.2% Size, Zero Accuracy Loss):** Compressing `NCAIR1/Igbo-ASR` from `FP16` (`465.0 MB`, `49.16%` WER) down to `Q8_0` (`252.2 MB`, `47.92%`), `Q5_1` (`181.3 MB`, `48.70%`), and `Q4_0` (`138.7 MB`, `49.32%`) preserves overlapping 95% CIs — and **`Q4_0` is 5.9 MB smaller than unquantized `whisper-tiny-igbo` (`144.6 MB`)**.
- **5.0× Latency Inversion:** `NCAIR1/Igbo-ASR Q5_1` (244M params, `1.52 s/clip`) ran **5.0× faster** than `whisper-tiny-igbo` (39M params, `7.56 s/clip`) because unconverged models burn decoder steps in hallucination loops.
- **Diacritic Sensitivity & Corpus Annotation Gap:** Stripping diacritics lowers `NCAIR1 Q5_1` WER by **6.15 points** (`48.70% → 42.55%`), partly because several FLEURS `ig_ng` gold transcripts omit Igbo subdots while `NCAIR1/Igbo-ASR` outputs proper diacritics (`ọrụ`, `ndị`, `ọnụ`).

---

### 2. Neural Machine Translation (NMT) Ablations — Table 2 (`FLEURS`, `MAFAND-MT`, `OPUS-100`, $n = 300$ each)

Both directions are based on University of Helsinki's MarianMT checkpoints ([`Helsinki-NLP/opus-mt-ig-en`](https://huggingface.co/Helsinki-NLP/opus-mt-ig-en) and [`Helsinki-NLP/opus-mt-en-ig`](https://huggingface.co/Helsinki-NLP/opus-mt-en-ig)), exported via verified direct `torch.onnx.export` (replacing `optimum` after discovering its single-token tracing bug):

| Dataset | Variant | Size (MB) | BLEU | chrF++ | Speed (tok/s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FLEURS** *(General)* | Base ONNX `FP32` (Cased) | 499.8 | 8.44 | 29.86 | 23.9 |
| **FLEURS** | Base ONNX `Selective-INT8` (Cased) | 374.4 | 8.36 | 30.21 | 26.7 |
| **FLEURS** | Base ONNX `Full-INT8` (Cased) | **126.6** | 8.42 | 30.10 | **30.8** |
| **FLEURS** | Base ONNX `Selective-INT8` (Uncased) | 374.4 | 7.42 | 29.04 | 26.3 |
| **FLEURS** | Base ONNX `Selective-INT8` (Uncased + Truecaser) | 374.4 | 7.80 | 29.56 | 26.9 |
| **FLEURS** | **Fine-Tuned ONNX `Selective-INT8` (Cased)** | 374.5 | **9.03** | **30.29** | 26.4 |
| **FLEURS** | Fine-Tuned ONNX `Selective-INT8` (Uncased + Truecaser) | 374.5 | 8.55 | 29.50 | 27.1 |
| **MAFAND-MT** *(News)* | Base ONNX `FP32` (Cased) | 499.8 | **7.37** | 28.30 | 28.0 |
| **MAFAND-MT** | Base ONNX `Selective-INT8` (Cased) | 374.4 | 6.89 | **29.02** | 31.4 |
| **MAFAND-MT** | Base ONNX `Full-INT8` (Cased) | **126.6** | 7.11 | 28.79 | **39.1** |
| **MAFAND-MT** | Base ONNX `Selective-INT8` (Uncased) | 374.4 | 4.82 | 25.65 | 28.1 |
| **MAFAND-MT** | Base ONNX `Selective-INT8` (Uncased + Truecaser) | 374.4 | 5.91 | 26.97 | 31.0 |
| **MAFAND-MT** | Fine-Tuned ONNX `Selective-INT8` (Cased) | 374.5 | 6.95 | 28.37 | 31.2 |
| **MAFAND-MT** | Fine-Tuned ONNX `Selective-INT8` (Uncased + Truecaser) | 374.5 | 6.16 | 26.83 | 30.0 |
| **OPUS-100** *(In-Domain)* | Base ONNX `FP32` (Cased) | 499.8 | 60.42 | 67.31 | 29.9 |
| **OPUS-100** | Base ONNX `Selective-INT8` (Cased) | 374.4 | 59.93 | 66.98 | 37.5 |
| **OPUS-100** | Base ONNX `Full-INT8` (Cased) | **126.6** | **60.46** | **67.33** | **51.1** |
| **OPUS-100** | Base ONNX `Selective-INT8` (Uncased) | 374.4 | 50.96 | 56.79 | 37.2 |
| **OPUS-100** | Base ONNX `Selective-INT8` (Uncased + Truecaser) | 374.4 | 56.76 | 64.15 | 36.6 |
| **OPUS-100** | Fine-Tuned ONNX `Selective-INT8` (Cased) | 374.5 | 60.09 | 66.61 | 34.9 |
| **OPUS-100** | Fine-Tuned ONNX `Selective-INT8` (Uncased + Truecaser) | 374.5 | 55.30 | 62.25 | 33.9 |

#### Paired Bootstrap Significance Tests ($n = 1{,}000$)

| Dataset | Comparison | ΔBLEU | ΔchrF++ | p-value (BLEU) | Interpretation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **OPUS-100** | `Truecaser` vs. `Uncased` (Base Sel-INT8) | **+5.80** | **+7.36** | **`0.0033`** | **Statistically significant ($p < 0.01$)** |
| **MAFAND-MT** | `Truecaser` vs. `Uncased` (Base Sel-INT8) | **+1.09** | **+1.32** | **`0.0133`** | **Statistically significant ($p < 0.05$)** |
| **FLEURS** | `Fine-Tuned` vs. `Base` (Sel-INT8 Cased) | **+0.67** | +0.08 | `0.0532` | Marginally significant gain |
| **FLEURS / MAFAND / OPUS** | `Selective-INT8` (374 MB) vs. `Full-INT8` (127 MB) | −0.06 / −0.22 / −0.53 | +0.11 / +0.23 / −0.35 | `0.797` / `0.459` / `0.143` | **No significant loss** — `Full-INT8` saves **248 MB** & runs **1.3–1.7× faster** |

---

### 3. End-to-End Cascaded Speech-to-Translation — Table 3 (`FLEURS ig_ng → en_us`, $n = 150$)

| Pipeline | BLEU | chrF++ | Key Observation |
| :--- | :---: | :---: | :--- |
| **Oracle** (`Gold Igbo → Fine-Tuned Sel-INT8`) | **8.48** | **29.39** | Text-only upper bound on FLEURS `ig_ng → en_us`. |
| **Cascaded:** `NCAIR1 Q5_1 (Raw) → Fine-Tuned Sel-INT8` | 4.03 | 23.71 | Uncased ASR directly into NMT. |
| **Cascaded:** `NCAIR1 Q5_1 + Truecaser → Fine-Tuned Sel-INT8` | **4.29** | **24.83** | **22.6× BLEU** & **+15.68 chrF++** over `Whisper-Tiny-Igbo`; Truecaser adds **+0.26 BLEU / +1.12 chrF++**. |
| **Baseline:** `Whisper-Tiny-Igbo → Fine-Tuned Sel-INT8` | 0.19 | 9.15 | Complete semantic breakdown from unconverged ASR. |

<p align="center">
  <img src="research/benchmarks/figures/fig3_cascaded_s2t.png" alt="Cascaded Igbo Speech to English Translation Results" width="700" />
</p>

*(See [`research/benchmarks/out/qualitative_error_cases.csv`](./research/benchmarks/out/qualitative_error_cases.csv) for all 150 aligned utterances sorted by WER, highlighting near-homophone semantic collapses such as `ebe nketa` "Heritage Site" → `ebe nkịta` "dog place" and `ọnụ ọgụgụ` "population" → `ọnụ ọgwụgwọ` "medical treatment".)*

---

### 4. Bidirectional Domain Fine-Tuning v2 & Full-INT8 Verification (T4 GPU, `MAFAND-MT` + `OPUS-100` + `FLEURS`)

Base `Helsinki-NLP/opus-mt-*` models exhibit strong formal/religious JW300 domain bias (e.g., translating *"Daalụ nke ukwuu"* — *"Thank you very much"* — as *"Set a good example"*). Fine-tuning both directions in **v2** ([`finetune_opus_mt_igbo_v2_full_int8.ipynb`](./research/scripts/finetune_opus_mt_igbo_v2_full_int8.ipynb): `MAFAND-MT` news + `OPUS-100` + expanded conversational Igbo + 15% uncased-ASR augmentation, 4 epochs, strict deduplication against all held-out test sets; full JSON in [`research/benchmarks/benchmark_results_v2.json`](./research/benchmarks/benchmark_results_v2.json)) delivered large gains across **all 6 direction × dataset benchmarks**, including zero-shot out-of-domain **FLEURS**:

#### Base vs. Fine-Tuned v2 (PyTorch Beam 4, $n = 300$ per test set)

| Direction | Held-Out Test Set | Base BLEU | v2 FT BLEU | ΔBLEU | Base chrF++ | v2 FT chrF++ | ΔchrF++ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ig → en`** | **MAFAND-MT** *(News)* | 7.01 | **11.97** | **+4.96 (+70.8%)** | 29.70 | **35.62** | **+5.92** |
| **`ig → en`** | **FLEURS** *(Out-of-Domain)* | 9.28 | **10.87** | **+1.59** | 31.50 | **32.97** | **+1.47** |
| **`ig → en`** | **OPUS-100** | 59.50 | **61.51** | **+2.01** | 68.24 | 68.12 | −0.12 |
| **`en → ig`** | **MAFAND-MT** *(News)* | 5.99 | **12.40** | **+6.41 (+107.0%)** | 33.26 | **39.36** | **+6.10** |
| **`en → ig`** | **FLEURS** *(Out-of-Domain)* | 7.64 | **12.18** | **+4.54 (+59.4%)** | 31.48 | **34.74** | **+3.26** |
| **`en → ig`** | **OPUS-100** | 57.80 | **62.30** | **+4.50** | 69.25 | **70.92** | **+1.67** |

#### Deployed ONNX Quantization Verification (`FT FP32` vs. `FT Selective-INT8` vs. `FT Full-INT8`, Greedy)

| Direction | Dataset | FT FP32 (`499.8 MB`) | FT Sel-INT8 (`374.5 MB`) | **FT Full-INT8 (`126.6 MB`, Deployed)** | Full-INT8 Speed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`ig → en`** | `mafand_test` | `11.87 / 34.60` | `11.65 / 34.80` | **`11.07 / 34.45`** | `37.8 tok/s` (**1.43×**) |
| **`ig → en`** | `opus100_test` | `60.62 / 66.99` | `60.58 / 66.96` | **`61.84 / 67.88`** | `51.9 tok/s` (**1.75×**) |
| **`ig → en`** | `fleurs_test` | `10.06 / 31.90` | `9.96 / 31.96` | **`9.63 / 31.96`** | `30.2 tok/s` (**1.27×**) |
| **`en → ig`** | `mafand_test` | `12.40 / 38.39` | `12.38 / 38.19` | **`12.06 / 38.29`** | `35.0 tok/s` (**1.33×**) |
| **`en → ig`** | `opus100_test` | `60.40 / 69.45` | `62.68 / 69.75` | **`61.68 / 69.41`** | `46.9 tok/s` (**1.59×**) |
| **`en → ig`** | `fleurs_test` | `11.01 / 33.35` | `11.07 / 33.43` | **`11.27 / 33.62`** | `30.1 tok/s` (**1.28×**) |

> **Deployed Mobile Footprint:** Guided by Table 2's non-significance result and the v2 verification gate above, EchoLang deploys **v2 `Full-INT8`** (`46 MB` encoder + `80 MB` decoder = **`126.6 MB`** per direction), reducing total on-device model assets from **`~929 MB` → `~434 MB` (−53.3% / −495 MB saved)** while keeping **13/13** qualitative test sentences identical to `Selective-INT8` (see [`research/ONNX_QUANTIZATION_SWITCH_GUIDE.md`](./research/ONNX_QUANTIZATION_SWITCH_GUIDE.md)).

#### Qualitative Before vs. After (On-Device v2 `Full-INT8` ONNX — Identical to `Sel-INT8` on 13/13 Probes)

| Direction | Input Text | Base Model Output | v2 Fine-Tuned `Full-INT8` Output |
| :--- | :--- | :--- | :--- |
| `IG → EN` | *Ndeewo, Kedụ ka ị mere?* | *"Have you done?"* | **"Hello, how are you?"** |
| `IG → EN` | *Nwanne m nwoke, Kedụ ka ị mere n'ụbọchị nke taa?* | *"My brother, and if so, what did you do on this day?"* | **"My brother, how are you doing today?"** |
| `IG → EN` | *Aha m bụ George.* | *"George, who was a young man, was a good worker."* *(Greedy)* | **"My name is George."** |
| `IG → EN` | *Daalụ nke ukwuu.* | *"Set a good example."* | **"Thank you very much."** |
| `IG → EN` | *Biko nye m mmiri ka m ṅụọ.* | *"Please give me water to drink."* | **"Please give me water to drink."** |
| `IG → EN` | *Ndị Niger Delta ga-amalitekwa nsogbu ha n'abalị iri nke ọnwa Septemba.* | *"The audience will also start their problems on the moon's evening of the Uura."* *(raw uncased)* | **"The Niger Delta will also start their crisis on September 10 of the month."** *(+ `source.spm` Truecaser)* |
| `EN → IG` | *Thank you very much.* | — | **"I meela nke ukwuu."** |
| `EN → IG` | *My name is George.* | — | **"Aha m bụ George."** |
| `EN → IG` | *Please give me water to drink.* | — | **"Biko nye m mmiri ka m ṅụọ."** |
| `EN → IG` | *Good morning, how is your family doing?* | — | **"N'ụtụtụ ọma, olee otú ezinụlọ gị si eme?"** |

### 5. On-Device Cross-Platform Systems Profiling — Table 4 (Phase B2, `--release` Build)

Collected on physical iOS and Android hardware using EchoLang's in-app systems benchmark runner ([`lib/mobile_benchmark_screen.dart`](./lib/mobile_benchmark_screen.dart), 4 passes × 5 Igbo clips = 20 measured utterances + 1 discarded warm-up run; full JSONs in [`mobile_ios_iphone_xs_release.json`](./research/benchmarks/mobile_ios_iphone_xs_release.json) and [`mobile_android_galaxy_a55_release.json`](./research/benchmarks/mobile_android_galaxy_a55_release.json)):

| Metric | Physical iOS (`--release`) | Physical Android (`--release`) |
| :--- | :---: | :---: |
| **Device / SoC / Cores / OS** | **iPhone XS** (Apple A12 Bionic, 6 cores, 4 GB RAM, iOS 18.7.2) | **Samsung Galaxy A55 5G** (`SM-A556E`, Exynos 1480, 8 cores) |
| **Bundled Models (`Whisper Q5_1` + `ig→en` + `en→ig` `Full-INT8`)** | **`434.51 MB`** (`181.28 + 126.64 + 126.59 MB`) | **`434.51 MB`** (`181.28 + 126.64 + 126.59 MB`) |
| **ONNX Cold-Start Load (`ig→en` / `en→ig`)** | **`442 ms`** / **`895 ms`** | `1,663 ms` / `1,966 ms` |
| **Whisper `Q5_1` STT Latency (Mean ± SD, p95)** | `25,542 ± 2,389 ms` (p95: `29,825 ms`) | **`22,238 ± 2,485 ms`** (p95: **`26,680 ms`**) |
| **Whisper `Q5_1` Real-Time Factor (RTF)** | `3.992 ± 0.606` (+24.1% thermal drift Pass 1→4) | **`3.501 ± 0.744`** (+4.0% thermal drift Pass 1→4) |
| **`source.spm` Truecaser Bridge Latency** | **`77.4 ± 14.1 µs`** (`0.08 ms`) | **`136.4 ± 163.6 µs`** (p50 `88 µs`) |
| **NMT `ig→en` Greedy (`Beam ×1`)** | **`326.7 ± 119.9 ms`** (p95 `498.6 ms`) · **`37.1 ± 6.5 tok/s`** | `769.1 ± 288.9 ms` (p95 `1,185.0 ms`) · `15.2 ± 2.3 tok/s` |
| **NMT `ig→en` Beam Search (`Beam ×3`, Ablation 3)** | **`1,099.5 ± 336.2 ms`** (p95 `1,602.5 ms`) · **`10.7 ± 1.8 tok/s`** | `2,532.3 ± 760.3 ms` (p95 `3,621.9 ms`) · `4.6 ± 0.7 tok/s` |
| **End-to-End Cascaded (`Beam ×1` / `Beam ×3`)** | `25,868 ± 2,458 ms` / `26,641 ± 2,576 ms` | **`23,007 ± 2,472 ms` / `24,770 ± 2,310 ms`** |
| **NMT `en→ig` Greedy (`Beam ×1`)** | **`215.0 ± 101.7 ms`** (p95 `335.3 ms`) · **`45.0 ± 6.9 tok/s`** | **`546.3 ± 287.6 ms`** (p95 `842.5 ms`) · `18.3 ± 4.0 tok/s` |
| **Process Memory (Start → End → Peak RSS)** | `144.2` → `288.1` → **`613.2 MB`** (zero OOM on 4 GB RAM) | `590.2` → `363.9` → **`793.3 MB`** (clean GC/session release) |

**Key Cross-Platform Findings (Physical iPhone XS vs. Samsung Galaxy A55 5G):**
- **Hardware Asymmetry Across Pipeline Stages (RQ4):** The 8-core Galaxy A55 5G runs multi-threaded CPU `Whisper-Small` **12.9% faster** (`22.24s`, `RTF 3.50`, thermally steady at `+4.0%` Pass 1→4) than the 6-core 2018 iPhone XS (`25.54s`, `RTF 3.99`, `+24.1%` thermal throttling). Conversely, Apple's A12 Bionic outperforms Exynos 1480 by **2.4× on autoregressive `Full-INT8` MarianMT decoding** (`327 ms / 37.1 tok/s` vs. `769 ms / 15.2 tok/s`) and **2.2–3.8× on ONNX cold load** (`442 ms` vs. `1,663 ms`).
- **Sub-Second Bidirectional NMT on Both Platforms:** Greedy `Full-INT8` translation runs under 1 second on both iOS (`0.22–0.33s`) and Android (`0.55–0.77s`), with `source.spm` truecasing taking `< 0.14 ms`.
- **100% Cross-Platform Semantic Determinism:** All 20 Igbo speech transcripts and 6 `en → ig` outputs were **character-for-character identical** across iOS (SwiftPM) and Android (JNI).
- **Bottleneck & Simulator Gap:** CPU `Whisper-Small` accounts for **96.7–98.7%** of E2E latency on both physical phones, while Apple Silicon Simulator (`mobile_ios_simulator_debug.json`, `RTF = 0.496`) ran **7–8× faster** than physical devices — proving why physical-hardware Release profiling is essential.

---

## Datasets Used

| Dataset | Role | Details |
| :--- | :--- | :--- |
| **Mozilla Common Voice Igbo** (`v17.0` & `Delta Segment 22.0`) | Dissertation ASR Exploration | 48 hours recorded, 23 hours validated, 2,021 voices (CC-0). |
| **Google FLEURS (`ig_ng` & `en_us`)** | Reproducible ASR & Cascaded S2T Test Benchmark | Aligned spoken Igbo audio + gold Igbo transcripts + gold English translations (`google/fleurs`). |
| **Masakhane MAFAND-MT (`en-ibo`)** | News-Domain NMT Evaluation & Fine-Tuning | African news translation benchmark (`masakhane-io/lafand-mt`). |
| **Helsinki OPUS-100 (`en-ig`)** | General-Domain NMT Training & Held-Out Evaluation | Parquet parallel Igbo–English corpus (`Helsinki-NLP/opus-100`). |
| **Conversational Igbo Phrasebook + Uncased ASR Augmentation** | Fine-Tuning Domain Adaptation | Everyday greetings, diacritic-rich utterances, and 15% lowercase ASR-style augmentation to mitigate JW300 bias. |

---

## Research Progress & Data Collection Log

This tracker is updated as each experimental phase generates new empirical data:

| Phase | Milestone | Status | Recorded Data / Artefacts |
| :--- | :--- | :---: | :--- |
| **Phase A** | Engineering alignment, 100% iOS SwiftPM migration, `NCAIR1/Igbo-ASR` (`Q5_1`) integration, verified direct ONNX export, `source.spm` truecaser, bidirectional `ig ⇄ en` T4 fine-tuning (v1 + v2 `Full-INT8`), path-scoped ONNX cache & branding | **Completed** | [`benchmark_results.json`](./research/benchmarks/benchmark_results.json) (v1), [`benchmark_results_v2.json`](./research/benchmarks/benchmark_results_v2.json) (v2 `Full-INT8` verified across MAFAND-MT, FLEURS & OPUS-100), [`ONNX_QUANTIZATION_SWITCH_GUIDE.md`](./research/ONNX_QUANTIZATION_SWITCH_GUIDE.md), [`research_pointer.md`](./research/research_pointer.md) |
| **Phase B1** | Camera-ready Colab benchmarks: **Table 1** (7 ASR GGML checkpoints on FLEURS `ig_ng` — Diacritic & Non-Diacritic WER/CER + 95% CIs + RTF), **Table 2** (NMT FP32/Sel-INT8/Full-INT8 + Truecaser + Fine-Tuned ablations + paired bootstrap p-values across FLEURS/MAFAND-MT/OPUS-100), **Table 3** (Cascaded S2T + `qualitative_error_cases.csv`) | **Completed** | [`paper_tables.md`](./research/benchmarks/out/paper_tables.md), [`paper_tables.tex`](./research/benchmarks/out/paper_tables.tex), [`all_benchmark_results.json`](./research/benchmarks/out/all_benchmark_results.json), [`qualitative_error_cases.csv`](./research/benchmarks/out/qualitative_error_cases.csv), [`figures/`](./research/benchmarks/figures/) |
| **Phase B2** | On-device physical iPhone & Android Release-mode profiling (cold-start load time, STT RTF, NMT tok/s, Beam ×1 vs. ×3, peak RSS/RAM, thermal throttling) | **Completed** | [`mobile_ios_iphone_xs_release.json`](./research/benchmarks/mobile_ios_iphone_xs_release.json) (iPhone XS Release ✅), [`mobile_android_galaxy_a55_release.json`](./research/benchmarks/mobile_android_galaxy_a55_release.json) (Galaxy A55 5G Release ✅), [`MOBILE_PROFILING_PROTOCOL.md`](./research/MOBILE_PROFILING_PROTOCOL.md) |
| **Phase C** | Native Igbo speaker usability study (N = 10–15 across dialects, SUS scores, per-dialect WER) & final peer-reviewed manuscript | **Planned** | [`research/PUBLICATION_ALIGNMENT_ROADMAP.md`](./research/PUBLICATION_ALIGNMENT_ROADMAP.md) |

---

## Repository Structure

```text
echolang/
├── lib/
│   ├── main.dart                                # Bidirectional Igbo ⇄ English UI, audio capture/chimes, Whisper STT orchestration
│   └── igbo_translation_service.dart            # Pure-Dart SentencePiece Unigram Viterbi tokenizer, source.spm truecaser, ONNX MarianMT engine
├── assets/
│   ├── branding/echolang_app_icon.png           # Master EchoLang launcher icon
│   ├── igbo_audio/                              # Bundled Igbo test clips (1.mp3 – 5.mp3)
│   └── models/                                  # Gitignored on-device weights (generated via research/scripts/)
├── research/
│   ├── research.docx                            # Submitted MSc dissertation (York St John University)
│   ├── PUBLICATION_ALIGNMENT_ROADMAP.md         # Dissertation-to-publication audit & checklist
│   ├── ONNX_QUANTIZATION_SWITCH_GUIDE.md        # Full-INT8 verification gate & 10-second rollback guide
│   ├── research_pointer.md                      # Living log of empirical & engineering findings
│   ├── benchmarks/                              # Phase A & B1 camera-ready outputs (Tables 1–3, JSON, CSV, 300-DPI figures)
│   │   ├── benchmark_results.json               # Phase A v1 fine-tuning quantitative results (OPUS-100)
│   │   ├── benchmark_results_v2.json            # Phase A v2 fine-tuning & Full-INT8 verification (MAFAND-MT, FLEURS, OPUS-100)
│   │   ├── out/                                 # paper_tables.md, paper_tables.tex, all_benchmark_results.json, qualitative_error_cases.csv
│   │   └── figures/                             # fig1_asr_pareto, fig2_nmt_ablations, fig3_cascaded_s2t (PNG + SVG)
│   └── scripts/
│       ├── convert_and_quantize_models.ipynb    # Convert NCAIR1/Igbo-ASR → GGML & base MarianMT → ONNX
│       ├── finetune_opus_mt_igbo.ipynb          # v1 T4 GPU fine-tuning (preserved Phase A baseline)
│       ├── finetune_opus_mt_igbo_v2_full_int8.ipynb # v2 MAFAND-MT + conversational fine-tuning & Full-INT8 verification
│       ├── benchmark_paper_tables.ipynb         # Reproducible Tables 1–3, bootstrap stats & 300-DPI figures
│       └── README.md                            # Notebook instructions
├── ios/                                         # 100% SwiftPM iOS project (iOS 16.0+)
└── android/                                     # Android Gradle project (adaptive icons + API 31+ splash)
```

---

## Getting Started

### Prerequisites
- **Flutter SDK** (Dart `^3.5.1`)
- **Xcode 16+** (iOS `16.0+`, Swift Package Manager enabled) and/or **Android Studio / SDK**
- **Model Weights:** Large binary model files (`*.bin`, `*.onnx`) are excluded from Git. Generate and package them cleanly on Google Colab using [`research/scripts/README.md`](./research/scripts/README.md):
  1. Run [`research/scripts/convert_and_quantize_models.ipynb`](./research/scripts/convert_and_quantize_models.ipynb) to generate `whisper_igbo_ggml.bin` (`NCAIR1/Igbo-ASR` `Q5_1`).
  2. Run [`research/scripts/finetune_opus_mt_igbo.ipynb`](./research/scripts/finetune_opus_mt_igbo.ipynb) to generate the fine-tuned `onnx_model_ig_en/` and `onnx_model_en_ig/` folders.
  3. Place the extracted files under `assets/models/`:
     ```text
     assets/models/
     ├── whisper_igbo_ggml.bin
     ├── onnx_model_ig_en/{encoder_model.onnx,decoder_model.onnx,source.spm,vocab.json,tokenizer_config.json,generation_config.json}
     └── onnx_model_en_ig/{encoder_model.onnx,decoder_model.onnx,source.spm,vocab.json,tokenizer_config.json,generation_config.json}
     ```

### Build & Run
```bash
flutter pub get
flutter run --release   # Recommended for accurate on-device inference latency
```

---

## Citation & Acknowledgements

If you use EchoLang, its pure-Dart SentencePiece/MarianMT ONNX pipeline, or its reproducible evaluation notebooks in your research, please cite:

```bibtex
@mastersthesis{ikwegbu2026echolang,
  author  = {Ikwegbu, George Chinedu},
  title   = {End-to-End Speech Recognition for Low-Resource Languages: A Cross-Platform Mobile ASR System for Igbo},
  school  = {York St John University, London Campus},
  year    = {2026},
  month   = {January},
  type    = {MSc Computer Science Dissertation}
}
```

### Acknowledgements
- **Dr Sneha Verma** (Department of Computer Science, York St John University — London Campus) for dissertation supervision.
- **Awarri Technologies & NCAIR/NITDA** for releasing [`NCAIR1/Igbo-ASR`](https://huggingface.co/NCAIR1/Igbo-ASR).
- **University of Helsinki Language Technology Research Group (Helsinki-NLP)** for [`opus-mt-ig-en`](https://huggingface.co/Helsinki-NLP/opus-mt-ig-en) and [`opus-mt-en-ig`](https://huggingface.co/Helsinki-NLP/opus-mt-en-ig).
- **Mozilla Common Voice**, **Google FLEURS**, **Masakhane (MAFAND-MT)**, **IgboAPI**, and the wider Igbo language community.
