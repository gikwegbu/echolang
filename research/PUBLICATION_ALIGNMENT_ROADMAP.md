# EchoLang — Research & App Publication Alignment Roadmap

This document maps the submitted dissertation (*End-to-End Automatic Speech Recognition for Igbo on Cross-Platform Mobile Devices*) against the actual **EchoLang** codebase and models, identifies every gap peer reviewers will flag, and lays out a concrete, achievable plan to align the app and manuscript for publication.

---

## 1. Root Cause of Current Igbo Transcription Inaccuracy

### The Finding
- The currently bundled Whisper model (`assets/models/whisper_igbo_ggml.bin`, 151 MB FP32, `whisper-tiny` architecture) comes from **`benjaminogbonna/whisper-tiny-igbo`**.
- According to its Hugging Face evaluation card (also cited in Chapter 3), that checkpoint finished at **Validation Loss = `5.9958`** and **WER = `100.0%`** (validation loss rose from `4.62` at step 50 to `5.99` at step 300 while WER remained between `97.1%` and `108.6%`).
- **Implication:** The Flutter audio/Whisper pipeline is working properly; the poor Igbo transcription quality is caused by the unconverged `whisper-tiny-igbo` weights.

### The Obtainable Upgrade (`NCAIR1/Igbo-ASR`)
- **`NCAIR1/Igbo-ASR`** (Awarri Technologies + NCAIR/NITDA, already reviewed in Chapter 3) is a fine-tuned **Whisper-Small (244M params)** trained on 120+ hours across Nigeria's 6 geopolitical zones.
- Published benchmarks on **FLEURS Igbo**: **~36.9% WER / ~15.1% CER** (~32.2% WER ignoring diacritics).
- **Why it fits on mobile despite earlier size concerns:**
  - `optimizer.pt` is only for resuming training and is **never** needed for inference or GGML conversion.
  - Converting `NCAIR1/Igbo-ASR` (`whisper-small`) to GGML and quantizing via `whisper.cpp/quantize` yields:
    - **`Q5_1` ≈ 190 MB**
    - **`Q4_0` ≈ 150 MB** (virtually the **same disk size** as the current unquantized FP32 `whisper-tiny-igbo` at 151 MB, while cutting WER from **100% → ~37%**).

---

## 2. Dissertation vs. Codebase Alignment Audit

These are the exact discrepancies peer reviewers will catch if submitted as-is:

| # | Area | Dissertation Claim | Current Reality in Codebase / Paper | Required Alignment Action |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Model size vs. params** | Abstract: *"Whisper-Tiny-Igbo model (39MB)"* | `whisper-tiny` has **39M parameters**, not 39 MB; `whisper_igbo_ggml.bin` is **151 MB (FP32)**. | Separate parameter counts (`39M` / `244M`) from quantized file sizes (MB). If upgrading to `NCAIR1/Igbo-ASR`, report exact `FP16`/`Q8_0`/`Q5_1`/`Q4_0` sizes. |
| 2 | **Unsupported headline metrics** | Abstract claims *"65% WER reduction"*, *"latency < 2s"*, *"~150MB memory"*, and *"qualitative user testing"*. | Chapter 3 reports `WER: 100.0%` for the deployed model; Chapter 4 currently lacks empirical WER/CER, BLEU, latency, RAM, battery, and user-study tables. | Run reproducible experiments (Phase B below) and populate Chapter 4 with real tables/plots. Comparing baseline Whisper / `whisper-tiny-igbo` (~100% WER) to quantized `NCAIR1/Igbo-ASR` (~37% WER) delivers a **real, verifiable ~63% WER reduction**. |
| 3 | **Memory & bundle bloat** | Abstract claims *"~150MB memory footprint"*. | Current loaded FP32 models total **~651 MB** (`whisper_igbo_ggml.bin` 151 MB + `encoder_model.onnx` 183 MB + `decoder_model.onnx` 317 MB), plus `pubspec.yaml` currently bundles **~1.1 GB** of unused `.onnx` / `.onnx.data` files in `assets/models/`. | 1) Purge unused files from `assets/models/`.<br>2) Dynamically **INT8-quantize** `opus-mt-ig-en` (~500 MB FP32 → **~125 MB INT8**).<br>3) Measure actual peak RAM via Xcode Instruments & Android Profiler and report measured figures honestly. |
| 4 | **Scope & tense drift (Ch. 1 vs Ch. 3)** | Ch. 1 uses future tense (*"I will..."*), promises LibriSpeech transfer learning, T5-small WER error correction, TTS synthetic augmentation, and *"core STT only (no extra features)"*. | Ch. 3 evaluates pre-trained Whisper checkpoints and integrates **Igbo → English ONNX translation** (`opus-mt-ig-en`), without LibriSpeech/T5/TTS training. | Rewrite entire manuscript in **past tense** matching what was actually engineered and benchmarked. Frame EchoLang as an **offline Igbo E2E ASR + NMT cross-platform mobile pipeline**; move T5/TTS augmentation to *Future Work*. |
| 5 | **Flutter technical accuracy** | Ch. 3 mentions writing custom Kotlin/Swift `MethodChannel` scripts; Ch. 5 states Flutter *"decompiles code"* to native OS platforms. | Flutter compiles **AOT directly to native ARM64 machine code**. EchoLang runs on **100% SwiftPM / native FFI plugins** (`whisper_ggml` + `flutter_onnxruntime`, zero CocoaPods). | Update architecture section to accurately describe AOT native compilation, Dart FFI / SwiftPM / JNI bindings, pure-Dart SentencePiece Unigram tokenization (`source.spm`), and MarianMT `bad_words_ids` (`<pad>`) logit masking. |
| 6 | **Citations, formulas & terminology** | - Tables 2.4.1–2.4.3 cite *"Adelani et all. (2002)"* (should be **Adelani et al., 2022**, and Tables 2.4.2–2.4.3 originate from **Emezue et al., 2024**).<br>- Mel scale formula missing division: `1 + f700` → `1 + f/700`.<br>- Uses *"low-level language"* instead of *"low-resource language"* (in CS, "low-level" refers to assembly/C).<br>- Typos (*"whale"*, *"implimented"*, *"applicaiton"*, *"langage"*, *"promissing"*, *"optimizer.p[t]"*). | Editorial and bibliographic errors that hurt reviewer credibility. | Fix terminology (`low-resource language`), Mel formula, citation attributions, and run a full proofreading & citation verification pass. |
| 7 | **`.docx`-specific inconsistencies (`research/research.docx`)** | - `Figure 31` (p. 57) is titled *"Igbo Text to English Translation Attempt"*.<br>- Chapter 3 code snippet shows `_runIgEnTranslation(...)` uncommented, while **Appendix A** has it commented out.<br>- `Figure 26`, Chapter 3 (`Step 4`), and **Appendices A & B** document the old stack (`onnx_translation`, `onnxruntime: ^1.4.1`, `whisper_ggml: ^1.7.0`).<br>- `Figures 32–33` show DevTools screenshots without tabulated metrics or confirmation of Release/Profile mode. | The document still reflects an earlier incomplete prototype rather than the working SwiftPM + `flutter_onnxruntime` app. | Update Chapter 3 architecture walkthrough and figures (`Figures 25–33`) to match the upgraded app; replace raw code/Colab screenshots (`Figures 12–16`, `24`, `26`, Appendices A & B) with clean architecture diagrams, tables, and a link to the public GitHub repository. |

---

## 3. Current App Capabilities & Status (Baseline on `dev_george`)

### Already Working
- **100% Swift Package Manager on iOS** (CocoaPods deintegrated, Apple Silicon iOS 26+ `arm64` simulator supported, iOS deployment target `16.0`).
- **Offline Whisper STT** via `whisper_ggml ^2.14.1` (`whisper.cpp` v1.9.5 + Apple Accelerate).
- **Offline MarianMT Igbo → English NMT** via `flutter_onnxruntime ^1.10.0` (`lib/igbo_translation_service.dart`):
  - Pure-Dart SentencePiece Unigram Viterbi tokenizer parsing `source.spm` + `vocab.json`.
  - Enforces `bad_words_ids` (`56126` / `<pad>`) from `generation_config.json`, fixing `onnx_translation`'s `<pad> <pad> <pad>` collapse.
- **Two-way UI scaffold** (`lib/main.dart`):
  - `Igbo ⇄ English` direction toggle.
  - Editable `TextField` supporting both typed input and speech transcription.
  - Audio asset playback/transcription (`Audio 1`–`Audio 5`) + live voice recording (`.m4a` normalized via FFmpeg).

### Not Yet Implemented / Needs Upgrade
- Replace `whisper_igbo_ggml.bin` (`benjaminogbonna/whisper-tiny-igbo`, 100% WER) with quantized **`NCAIR1/Igbo-ASR`**.
- Quantize `opus-mt-ig-en` ONNX models from FP32 (500 MB) to **INT8 (~125 MB)** and remove unused assets (~600+ MB).
- Add **Unicode NFC normalization** + optional **beam search (`num_beams = 3` or `4`)** in `IgboTranslationService`.
- *(Optional)* Enable live **English → Igbo** direction by exporting INT8-quantized `Helsinki-NLP/opus-mt-en-ig` (~125 MB) + on-device English STT (`SFSpeechRecognizer` or `ggml-tiny.en-q5_1.bin` ~31 MB), loading only one ONNX direction in RAM at a time.

---

## 4. Actionable Roadmap to Publication

### Phase A — Engineering & Model Optimization (EchoLang App)
- [x] **Convert & quantize `NCAIR1/Igbo-ASR` (`whisper-small`)** using [`research/scripts/convert_and_quantize_models.ipynb`](./scripts/convert_and_quantize_models.ipynb) in Google Colab:
  - Bundled `Q5_1` (`181 MB`) into `assets/models/whisper_igbo_ggml.bin` — live Igbo speech recognition now working accurately.
- [x] **INT8-quantize `Helsinki-NLP/opus-mt-ig-en`** (`encoder_model.onnx` + `decoder_model.onnx`) via Colab:
  - Full INT8 shrank ONNX footprint from ~500 MB → **99 MB** (`46 MB` encoder + `53 MB` decoder).
  - Updated Colab notebook to also export **Selective INT8** (preserving shared embeddings & `/lm_head/MatMul` in FP32) for higher translation accuracy + FP32/Selective-INT8/Full-INT8 ablation.
- [x] **Clean up `assets/models/`, `pubspec.yaml`, and `.gitignore`**:
  - Removed ~589 MB of unused duplicate files and replaced broad asset directory globs with explicit file entries.
  - Added `*.jks`, `*.keystore`, `*.bin`, `*.onnx.data`, and `android/key.properties` to `.gitignore`.
- [x] **Refine `IgboTranslationService`**:
  - Added Unicode NFC normalization for Igbo diacritics (`ị, ọ, ụ, ṅ` and tone marks) + smart punctuation before SentencePiece tokenization.
  - Added a zero-dependency **`source.spm`-guided Igbo truecaser** (~7,980+ TitleCase-only source words + sentence starts) to eliminate uncased-ASR → cased-NMT subword fragmentation.
  - Added configurable greedy (`numBeams = 1`) and beam search (`numBeams = 3`) decoding with `Beam ×3` UI toggle and encoder/decoder latency + tok/s logging.
- [x] **Decide scope for `English → Igbo` toggle**:
  - Wired bidirectional ONNX model switching (`assets/models/onnx_model_ig_en` ⇄ `assets/models/onnx_model_en_ig`) in `lib/main.dart` and `lib/igbo_translation_service.dart` (loading only one ONNX direction in RAM at a time).
  - Created free-T4 Colab fine-tuning notebook [`research/scripts/finetune_opus_mt_igbo.ipynb`](./scripts/finetune_opus_mt_igbo.ipynb) to fine-tune both `opus-mt-ig-en` and `opus-mt-en-ig` on conversational + multi-dialectal Igbo with automatic Base vs. Fine-Tuned BLEU/chrF++ benchmarking and verified ONNX export.

### Phase B — Reproducible Quantitative & Mobile Benchmarks (Populates Chapter 4)
- [x] **Experiment 1 — ASR Accuracy & Quantization Study** (completed on **FLEURS `ig_ng` test**, $n=150$; full outputs in [`research/benchmarks/out/paper_tables.md`](./benchmarks/out/paper_tables.md) & [`fig1_asr_pareto.png`](./benchmarks/figures/fig1_asr_pareto.png)):
  - Compared all 7 checkpoints (`whisper-tiny`, `whisper-tiny-igbo` FP32 `146.81%` WER, `whisper-small` `127.77%` WER, and `NCAIR1/Igbo-ASR` `FP16` `49.16%` / `Q8_0` `47.92%` / `Q5_1` `48.70%` / `Q4_0` `49.32%` WER).
  - Confirmed **−66.8% relative WER reduction** vs. `whisper-tiny-igbo`, flat quantization accuracy across **−70.2% size reduction**, and a **6.15-point diacritic gap** (`48.70% → 42.55%` No-Dia WER for `Q5_1`).
- [x] **Experiment 2 — Translation & Cascaded Error Propagation Study** (completed across **FLEURS**, **MAFAND-MT**, and **OPUS-100**, $n=300$ each + aligned **FLEURS `ig_ng → en_us`** S2T, $n=150$; outputs in [`research/benchmarks/out/`](./benchmarks/out/)):
  - Proved statistically significant `source.spm` Truecaser gains (`+5.80 BLEU`, `p=0.0033` on OPUS-100; `+1.09 BLEU`, `p=0.0133` on MAFAND-MT) and showed `Full-INT8` (`126.6 MB`) matches `FP32` (`499.8 MB`) with no significant BLEU loss (`p > 0.14` across all 3 datasets).
  - Quantified end-to-end cascaded S2T (`0.19 → 4.29 BLEU`, `9.15 → 24.83 chrF++` vs. Oracle `8.48 / 29.39`) and exported 150-utterance [`qualitative_error_cases.csv`](./benchmarks/out/qualitative_error_cases.csv).
- [x] **Experiment 3 — On-Device Cross-Platform Systems Benchmark** (completed on physical **iPhone XS** `--release` & **Samsung Galaxy A55 5G** `--release`, 20 measured utterances + 1 discarded warm-up each; runner in [`lib/mobile_benchmark_screen.dart`](../lib/mobile_benchmark_screen.dart), JSONs in [`mobile_ios_iphone_xs_release.json`](./benchmarks/mobile_ios_iphone_xs_release.json) & [`mobile_android_galaxy_a55_release.json`](./benchmarks/mobile_android_galaxy_a55_release.json)):
  - **iPhone XS (`A12 Bionic`, 4 GB RAM, iOS 18.7.2):** `Whisper Q5_1` `25.54s` (`RTF 3.99`, +24.1% thermal drift), `ig→en` `327 ms` (`37.1 tok/s`) / `Beam ×3` `1,100 ms`, `en→ig` `215 ms` (`45.0 tok/s`), `Peak RSS 613.2 MB`.
  - **Samsung Galaxy A55 5G (`Exynos 1480`, 8 cores, Android):** `Whisper Q5_1` `22.24s` (`RTF 3.50`, +4.0% thermal drift, **12.9% faster**), `ig→en` `769 ms` (`15.2 tok/s`) / `Beam ×3` `2,532 ms`, `en→ig` `546 ms` (`18.3 tok/s`), `Peak RSS 793.3 MB` → `363.9 MB` end.
  - Confirmed **100% cross-platform semantic determinism** (all 20 Igbo transcripts & 6 `en→ig` probes identical across iOS & Android) and clear hardware asymmetry (Android leads multi-threaded Whisper; Apple leads autoregressive NMT by 2.4×). *(Optional: capture exact ARM64 APK/IPA install size & 40-utterance offline battery Δ%.)*

### Phase C — Qualitative User Evaluation & Manuscript Conversion (Dissertation → Peer-Reviewed Paper)
- [ ] **Focused Native-Speaker Study** ($N = 10\text{–}15$ speakers across 2–3 dialect groups, e.g., Central/Owerri, Anambra/Onitsha, Enugu):
  - Collect standardized **SUS (System Usability Scale)** scores (report mean, SD, and range).
  - Record per-dialect WER and categorize recurring errors (diacritic omissions, tonal minimal pairs, dialectal vocabulary).
  - Document participant demographics, consent, anonymization of audio recordings, and ethics approval/exemption transparently.
- [ ] **Convert Dissertation (`research/research.docx`) into a Publication-Grade Paper (8–12 pages, IEEE / ACM / ACL template):**
  - **Strip dissertation-only artifacts:** Remove student ID (`240143233`), Gantt chart (`Figure 2`), raw Colab screenshots (`Figures 12–16`, `24`), raw directory/pubspec screenshots (`Figure 26`), `Figure 31` (*"Translation Attempt"*), and full `main.dart` / `pubspec.yaml` dumps (Appendices A & B).
  - **Replace private Colab links** (`colab.research.google.com/drive/...`) with clean, version-controlled scripts inside the public GitHub repository (or anonymized repository link for double-blind review).
  - **Refresh figures & diagrams:** Replace low-res screenshots with crisp vector architecture diagrams (Audio Capture → Preprocessing → Quantized Whisper GGML → Pure-Dart SentencePiece + Quantized MarianMT ONNX), WER-vs.-Size Pareto charts, and Latency/RAM bar charts.
  - **Align all text to the final system:** Update Chapter 3/Methodology and Results to reflect quantized `NCAIR1/Igbo-ASR`, INT8 `opus-mt-ig-en`, `flutter_onnxruntime`, SwiftPM migration, and pure-Dart SentencePiece + `bad_words_ids` masking.
  - **Fix all editorial & citation issues:** Correct `Adelani et al. (2022)` vs. `Emezue et al. (2024)` table attributions, fix the Mel formula (`1 + f/700`), replace `"low-level language"` with `"low-resource language"`, switch Ch. 1–3 to consistent past tense, and run a full citation verification check.

---

## 5. Peer-Review Readiness Checklist (Before Submission)

Reviewers at reputable peer-reviewed conferences and journals routinely reject papers on the following points — verify every box before submitting:

- [ ] **Zero unsubstantiated claims:** Every number in the Abstract and Conclusion (WER reduction, CER, BLEU, latency, RAM, battery, SUS) maps directly to a table/figure in the Results section.
- [ ] **Reproducible evaluation protocol:** Exact dataset versions and splits documented (e.g., FLEURS `ig_ng` test split, Common Voice Igbo test split with clip counts and total duration), standard scoring libraries (`jiwer` for WER/CER, `sacrebleu` for BLEU/chrF++), and text normalization rules clearly defined (both diacritic-preserved and diacritic-stripped).
- [ ] **Statistical rigor:** Report **mean ± standard deviation** (and p95 for latency) across repeated runs, plus bootstrap confidence intervals or paired significance tests (e.g., `sacrebleu --paired-bs`) when comparing model variants (FP16 vs. Q5_1/Q4_0, FP32 vs. INT8).
- [ ] **Valid mobile profiling methodology:** All mobile latency, RTF, RAM, and battery benchmarks collected on **physical Android and iOS devices in Release (or Profile) mode — never Debug mode or simulator-only**, with exact device models, SoCs, RAM, OS versions, and warm-up runs discarded.
- [ ] **Error & failure analysis section:** Include a concrete qualitative table of real Igbo examples showing (1) Ground Truth Igbo, (2) Whisper ASR Output, (3) Gold→EN Translation, and (4) Cascaded ASR→EN Translation, highlighting exact diacritic, tonal, and dialectal failure modes.
- [ ] **Threat-to-validity & limitations section:** Explicitly discuss dataset domain bias (e.g., OPUS-MT religious corpus bias), dialect imbalance, small user-study sample size, and offline model trade-offs vs. cloud/hybrid systems.
- [ ] **Ethics, licensing & reproducibility statement:** Include dataset/model licenses (CC-0 Common Voice, NCAIR1/Igbo-ASR license, Helsinki-NLP CC-BY-4.0), human-subjects consent/anonymization statement, and open-source artifact availability (anonymized during double-blind review if required by the venue).
- [ ] **Double-blind compliance (if required):** Remove author names, GitHub username, student ID, personal acknowledgements, and identifying bundle IDs (`app.netlify.gikwegbu.echolang`) from the review copy.

---

## 6. Target Peer-Reviewed Publication Venues

Prioritize reputable, indexed, genuinely peer-reviewed venues (avoid predatory or pay-to-publish outlets):

- **ACL Anthology Workshops:** *AfricaNLP Workshop* (co-located with ICLR / ACL / EACL), *Workshop on Technologies for Machine Translation of Low-Resource Languages (LoResMT)* — strong fit for Igbo ASR/MT + open-source systems.
- **Speech & Language Conferences (CORE A/B, IEEE/ISCA/ELRA indexed):** *Interspeech* (Short Paper or Show & Tell Demo), *LREC-COLING*, *IEEE ASRU / SLT*.
- **Mobile & Applied Systems Venues (ACM/IEEE indexed):** *ACM MobileHCI*, *IEEE PerCom Workshops*, *IEEE Access* (Q1/Q2 open-access, fast peer review), *ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP)*, *Computer Speech & Language* (Elsevier).
- **Preprint + Artifact Release:** Upload an **arXiv** preprint once ready (respecting the target venue's anonymity/preprint policy) alongside a clean, reproducible public GitHub release of `EchoLang` and its evaluation scripts.
