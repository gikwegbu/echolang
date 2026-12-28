# EchoLang — Research Pointers & Empirical Findings Log

A living log of concrete technical findings, failure modes, token-level evidence, and mobile engineering insights discovered while upgrading and testing **EchoLang**. Every entry here maps directly to a section of the publication manuscript.

---

## 1. Model Selection & Quantization Trade-Offs *(Methodology & Results — RQ1, RQ3)*

### 1.1 Quantized Larger Models Strictly Dominate Unquantized Tiny Models on Mobile
- **Baseline failure (`benjaminogbonna/whisper-tiny-igbo`):** 39M parameters, **151 MB** in unquantized FP32 (`ftype=0`), Validation Loss `5.9958`, **WER `100.0%`**. In live mobile testing, it consistently produced garbled English/Igbo or single punctuation characters (e.g., `"."`).
- **Upgraded model (`NCAIR1/Igbo-ASR`):** 244M parameters (Whisper-Small), trained on 120+ hours across Nigeria's 6 geopolitical zones (~36.9% FLEURS WER). Initially bypassed during the dissertation due to unquantized checkpoint size and `optimizer.pt` confusion.
- **Key insight:** Stripping training-only files (`optimizer.pt`, `scheduler.pt`) and quantizing with `whisper.cpp` to **`Q5_1` (181 MB)** or **`Q4_0` (~150 MB)** yields virtually the **same mobile footprint** as unquantized FP32 Whisper-Tiny while transforming live Igbo speech recognition from unusable to accurate.
- **Paper angle:** Report a **WER-vs.-Size Pareto comparison** across `whisper-tiny` (zero-shot), `whisper-tiny-igbo` (FP32), `whisper-small` (zero-shot), and `NCAIR1/Igbo-ASR` (`FP16`, `Q8_0`, `Q5_1`, `Q4_0`).

### 1.2 Dynamic INT8 Quantization Sensitivity of MarianMT's Shared Embeddings & `lm_head`
- Applying full `onnxruntime.quantization.quantize_dynamic` (`QuantType.QUInt8`, `per_channel=True`) to `Helsinki-NLP/opus-mt-ig-en` compressed the translation pipeline by **80.2%**:
  - `encoder_model.onnx`: `183 MB` → **`46 MB`** (−74.9%)
  - `decoder_model.onnx`: `317 MB` → **`53 MB`** (−83.3%)
  - **Total NMT size:** `500 MB` → **`99 MB`**
- **Graph-level X-ray finding:** Inspecting the quantized ONNX graph revealed that `quantize_dynamic` quantized `model.shared.weight` (the shared `56,127 × 512` token embedding & `/lm_head/MatMul` projection table) via `DequantizeLinear` nodes feeding both `/model/decoder/shared/Gather` and `/lm_head/MatMul`. Quantizing this shared 56k-vocab matrix to 8-bit introduces logit noise that can suppress `</s>` (EOS) probability — producing trailing hallucinations (e.g., `", after the end of the month"` after `"on September 10"`) and lexical drift.
- **Selective INT8 mitigation (`research/scripts/convert_and_quantize_models.ipynb`):** Quantizing only internal Transformer `MatMul` layers (`op_types_to_quantize=["MatMul"]`) while excluding `lm_head` and `embed`/`shared` nodes (`nodes_to_exclude`) keeps all 96 Transformer attention/FFN `MatMul`s in INT8 while preserving the shared embeddings and 56k-way logits projection in FP32.
- **Paper ablation to run:** Compare **FP32** vs. **Selective INT8 (preserve `lm_head`/embeddings)** vs. **Full INT8** on BLEU, chrF++, size (MB), and tokens/sec.

---

## 2. Cascaded ASR → NMT Error Analysis *(Results & Discussion — Major Paper Contribution)*

### 2.1 Uncased-ASR → Cased-NMT Subword Fragmentation & `source.spm`-Guided Truecasing
- **Mechanism:** `NCAIR1/Igbo-ASR` outputs **all-lowercase** transcripts, whereas `Helsinki-NLP/opus-mt-ig-en`'s SentencePiece Unigram tokenizer (`source.spm`, `nmt_nfkc` normalizer) is **case-sensitive** and stores proper nouns, months, and even common Igbo question words **only in TitleCase** inside `source.spm`!
- **Vocabulary inspection finding:** Directly analyzing `source.spm` revealed **~7,980+ TitleCase-only source tokens** (including `▁Niger`, `▁Delta`, `▁Septemba`, `▁Ọktoba`, `▁Disemba`, `▁Naịjirịa`, `▁Lagos`, `▁Abuja`, `▁Enugu`, `▁Anambra`, `▁Owerri`, `▁Chukwu`, AND even `▁Kedu` / `▁Kedụ` — note also that `▁delta` existed in shared `vocab.json` as an English target word, NOT in Igbo `source.spm`, proving the truecaser must be derived from `source.spm` rather than `vocab.json`!).
- **Engineering solution (`lib/igbo_translation_service.dart`):** Implemented a zero-dependency, **vocabulary-guided truecaser** built dynamically from `source.spm` at load time — capitalizing sentence starts and restoring TitleCase for any lowercase word whose `▁Word` form exists exclusively in TitleCase inside `source.spm` (<1 ms overhead, language-agnostic for any low-resource MarianMT pair).
- **Token-level evidence (recorded live utterance):**
  - **Uncased ASR output:**
    `ndị niger delta ga-amalitekwa nsogbu ha n'abalị nri nke ọnwa septemba`
    - SentencePiece tokens: `['▁ndị', '▁n', 'ige', 'r', '▁del', 'ta', ..., '▁se', 'pte', 'mba']`
    - Proper nouns and month names fragment into 2–3 subwords (`n+ige+r`, `del+ta`, `se+pte+mba`).
    - **Resulting NMT output:** *"The audience will also start their problems on the moon's evening of the Uura."*
  - **Properly cased + `iri` corrected:**
    `Ndị Niger Delta ga-amalitekwa nsogbu ha n'abalị iri nke ọnwa Septemba.`
    - SentencePiece tokens: `['▁Ndị', '▁Niger', '▁Delta', ..., '▁Septemba']`
    - Every proper noun and month maps to a **single whole-word token** (`▁Niger=13390`, `▁Delta=14126`, `▁Septemba=8531`).
    - **Resulting NMT output:** *"The Niger will also start their problems on September 10, after the end of the month."*
- **Paper takeaway:** In low-resource cascaded STT → NMT pipelines, a **casing mismatch between uncased ASR and cased NMT causes severe subword fragmentation and proper-noun hallucination**. Introducing a lightweight **Igbo truecasing bridge** between ASR and NMT is a low-cost, high-impact mitigation worth benchmarking quantitatively (BLEU/chrF++ with vs. without truecasing).

### 2.2 Single-Character ASR Slips & Idiom Collapse in Igbo
Even small, phonetically close ASR errors break Igbo idioms and morphosyntax before translation:

| # | Spoken/Intended Igbo | Live ASR Output (`NCAIR1/Igbo-ASR` Q5_1) | Observed English Output (INT8 `opus-mt-ig-en`) | Failure Mode Category |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `Ndị Niger Delta ga-amalitekwa nsogbu ha n'abalị iri nke ọnwa Septemba.` | `ndị niger delta ga-amalitekwa nsogbu ha n'abalị nri nke ọnwa septemba` | *"The audience will also start their problems on the moon's evening of the Uura."* | **Casing fragmentation** (`niger`, `delta`, `septemba`) + **1-char homophone slip** (`iri` "ten" → `nri` "food") breaks Igbo date idiom (`abalị iri nke ọnwa` = "10th of the month", literal "10th night of the moon"). |
| 2 | *(News sentence with subject noun after `kpọbatara`)* | `a kpọbatara dị dị mgbe onye otu ha bụ merụọ ahụ.` | *"A called was once injured."* | **ASR stutter / dropped noun** (`dị dị`, missing noun after `bụ`) causes syntactic collapse in NMT. |
| 3 | `Nwanne m nwoke, kedụ ka ị mere n'ụbọchị nke taa?` | `nwanne m nwoke kedu ka emere n'ụbọchị nke taa?` | *"My brother had just made a copy of the day?"* | **Pronoun-verb fusion** (`ị mere` "you are doing" → `emere` "was made/done") + missing subdot (`kedu` vs `kedụ`) + missing comma breaks conversational greeting idiom. |
| 3b | `Nwanne m nwoke, kedụ ka ị mere n'ụbọchị nke taa?` *(gold cased text)* | *(Gold input — no ASR error)* | *"My brother, and you are the next day?"* | **NMT domain bias + INT8 `lm_head` drift:** `opus-mt-ig-en` (OPUS/JW300 formal prose) struggles on everyday conversational greetings even with clean Igbo input. |

### 2.3 Domain Bias of `Helsinki-NLP/opus-mt-ig-en`
- In the exact examples above, `opus-mt-ig-en` handled **news-style Igbo** (*"Ndị Niger Delta... Septemba"*) significantly better than **conversational greetings** (*"Nwanne m nwoke, kedụ ka ị mere n'ụbọchị nke taa?"*).
- This empirically corroborates the literature gap in Chapter 2 (Emezue et al., 2024; Adelani et al., 2022) regarding formal/religious OPUS/JW300 training bias and motivates fine-tuning `opus-mt-ig-en` on **IgboAPI + MAFAND-MT** (or benchmarking against `NLLB-200-distilled-600M`).

### 2.4 Diacritic Encoding Normalization (Unicode NFD vs. NFC)
- Mobile keyboards and ASR outputs can produce **NFD decomposed** Igbo diacritics (e.g., `i` + combining dot below `U+0323`) instead of **NFC precomposed** code points (`ị` = `U+1ECB`, `ọ` = `U+1ECD`, `ụ` = `U+1EE5`, `ṅ` = `U+1E45`).
- Because `vocab.json` stores NFC precomposed characters, NFD sequences fail exact lookup and collapse to `<unk>` (`id=1`). Adding explicit Unicode NFC normalization before SentencePiece segmentation prevents silent `<unk>` injection.

---

## 3. On-Device Cross-Platform Systems Engineering Insights *(Methodology & Discussion — RQ4, RQ5)*

### 3.1 MarianMT `<pad>` Decoder Collapse on Mobile (`bad_words_ids` Enforcement)
- **Bug encountered:** Community Flutter ONNX translation wrappers (`onnx_translation: 0.1.2`) execute naive greedy `argmax` over decoder logits without reading `bad_words_ids: [[56126]]` from `generation_config.json`.
- **Root cause:** MarianMT uses `<pad>` (`56126`) as both `pad_token_id` and `decoder_start_token_id`, and ignores `<pad>` in training cross-entropy loss. Consequently, `<pad>` frequently holds the highest unmasked raw logit at step 0, causing total decoder collapse (`"<pad> <pad> <pad>..."` × 40).
- **Mitigation implemented (`lib/igbo_translation_service.dart`):** Replaced `onnx_translation` with a custom `flutter_onnxruntime` inference engine featuring:
  1. Pure-Dart **SentencePiece Unigram Viterbi tokenizer** parsing `source.spm` protobuf directly (eliminating native C++ SentencePiece FFI packaging headaches across iOS/Android).
  2. Strict `bad_words_ids` masking (`-∞`) during greedy and beam-search decoding, plus degenerate repetition guards and explicit per-step native `OrtValue.dispose()` memory hygiene.

### 3.2 Native Packaging & Ecosystem Challenges on Modern iOS (CocoaPods → SwiftPM, iOS 26+ Apple Silicon)
- **Concrete RQ5 engineering barriers encountered & mitigated:**
  1. **Apple Silicon iOS 26+ Simulator `arm64` enforcement:** Legacy `whisper_ggml 1.7.0` pulled `ffmpeg_kit_flutter_new_min 2.1.0`, which lacked `arm64` simulator XCFramework slices (blocking builds on Apple Silicon iOS 26+ simulators). Upgrading to `whisper_ggml ^2.14.1` resolved `arm64` simulator support and upgraded `whisper.cpp` to `v1.9.5` with Apple Accelerate.
  2. **Hybrid CocoaPods + SwiftPM duplicate symbol conflict:** Mixing CocoaPods-only `onnxruntime: 1.4.1` with SwiftPM `flutter_onnxruntime: 1.10.0` caused `20 duplicate symbols` for `OnnxRuntimeBindings`. Removing `onnxruntime`/`onnx_translation` achieved **100% Swift Package Manager compliance** on iOS and allowed full CocoaPods deintegration.
  3. **SwiftPM deployment target parsing gotcha:** `FlutterGeneratedPluginSwiftPackage/Package.swift` silently fell back to `.iOS("13.0")` when `IPHONEOS_DEPLOYMENT_TARGET` was written as integer `16` instead of `major.minor` `16.0`, failing Xcode Target Integrity checks for plugins requiring iOS `15.6+` / `16.0+`.
  4. **`flutter_onnxruntime` `createSessionFromAsset` basename cache collision (multi-model mobile bug):** `flutter_onnxruntime 1.10.0` extracts bundled ONNX assets to `<tmp>/<assetKey.split('/').last>` and skips extraction whenever that filename already exists. When an app bundles multiple encoder–decoder models sharing standard Hugging Face filenames (`onnx_model_ig_en/encoder_model.onnx` and `onnx_model_en_ig/encoder_model.onnx`), switching to `English → Igbo` silently reloaded the cached `Igbo → English` session (echoing English input back instead of translating to Igbo), and swapping quantized weights left stale models in cache. **Mitigation (`lib/igbo_translation_service.dart`):** Replaced `createSessionFromAsset` with a path-scoped atomic extractor (`<tmp>/echolang_onnx/<full_asset_path>`) paired with a fast head/mid/tail FNV-1a `.sig` fingerprint and `createSession(filePath)`.
  5. **Android Release-only R8/JNI class stripping crash:** In Android `--release` builds, R8 minified and stripped `ai.onnxruntime.TensorInfo` because ONNX Runtime's C++ JNI bridge (`convertOrtValueToONNXValue`) resolves it reflectively via `FindClass`, causing an immediate native crash (`ClassNotFoundException: ai.onnxruntime.TensorInfo` / `JNI DETECTED ERROR: java_class == null`) that never occurs in Debug mode. **Mitigation:** Added explicit `-keep class ai.onnxruntime.** { *; }` rules in `android/app/proguard-rules.pro`.

### 3.3 Cross-Platform Audio Capture Pitfalls
- **iOS Simulator AAC-LC sample rate rejection:** Configuring `record` (`AVAudioRecorder`) with `AudioEncoder.aacLc` at `16000 Hz / 64 kbps` silently wrote corrupt 28-byte empty `.m4a` headers on iOS Simulator.
- **iOS WAV `FLLR` chunk incompatibility:** Recording raw `.wav` via `AVAudioRecorder` writes Apple `FLLR` padding chunks that can break direct-WAV bypass paths in `whisper_ggml 2.14.1`.
- **Reliable mitigation:** Record using standard `44.1 kHz / 128 kbps` AAC-LC to unique timestamped `.m4a` files and normalize via `ffmpeg_kit_flutter_new_min` to canonical `16 kHz` mono 16-bit PCM WAV; stop active playback before opening the microphone to avoid `AVAudioSession` contention.

### 3.4 Mobile Asset Bundle Hygiene
- Unscoped Flutter asset globs (`- assets/models/`) silently bundled **~589 MB** of unused/duplicate artifacts (`decoder_with_past_model.onnx` 305 MB, `opus-mt-ig-en.onnx.data` 280 MB, duplicate config folders) into release builds.
- Switching to explicit asset paths in `pubspec.yaml` + model quantization reduced total bundled model footprint from **~1.2 GB → ~280 MB** (**~77% total size reduction**).

### 3.5 `optimum` Single-Token Dummy Export Corruption vs. Verified Direct `torch.onnx.export`
- **Bug caught via PyTorch-vs.-ONNX sanity check (Cell 6):** Comparing `MarianMTModel.generate()` directly against `optimum`'s exported `decoder_model.onnx` revealed a severe silent failure on `decoder_sequence_length > 1`!
  - Example (`"Biko nye m mmiri ka m ṅụọ."`):
    - **PyTorch Greedy & Beam6:** `"Please give me water to drink."` (100% accurate!)
    - **Optimum ONNX FP32:** `"Please enye me ụtọ narị òkè."` (Step 0 `"Please"` was right; Step 1+ collapsed because `optimum`'s `text2text-generation-with-past` exporter traced `decoder_model.onnx` with a 1-token dummy sequence, corrupting causal attention / positional indexing for multi-token autoregressive calls!).
- **Greedy vs. Beam Search evidence (also caught in Cell 6):**
  - `"Aha m bụ George."` → **PyTorch Greedy:** *"George, who was a young man, was a good worker."* vs. **PyTorch Beam6:** ***"My name was George."*** — proving beam search is critical for `opus-mt-ig-en` on short Igbo sentences!
- **Mitigation (`research/scripts/convert_and_quantize_models.ipynb`):** Replaced `optimum`'s wrapper with a direct PyTorch `torch.onnx.export(..., opset_version=14, dynamo=False)` using **multi-token dummy tensors (`enc_len=7, dec_len=5`)** and an automatic numerical assertion (`max_abs_diff(pt_logits, ort_logits) < 1e-3`) before quantizing.
- **Verified 6/6 Exact Parity (PyTorch Greedy == ONNX FP32):**
  - `"Biko nye m mmiri ka m ṅụọ."` → **All 5 variants (PyTorch Beam6/Greedy, ONNX FP32/Sel-INT8/Full-INT8):** `"Please give me water to drink."`
  - `"Ndị Niger Delta ga-amalitekwa nsogbu ha n'abalị iri nke ọnwa Septemba."` → PyTorch Greedy & ONNX FP32 exact match; **Selective INT8** cleanly avoided the trailing `"after the end of the month"` hallucination (`"The Niger will also start their problem on September 10,."`).
  - `"Aha m bụ George."` → **Selective INT8** matched FP32 identically while **Full INT8** drifted into JW300 magazine boilerplate (`"George, mentioned earlier, was a young man who was very happy with his family."`), whereas **PyTorch Beam6** recovered `"My name was George."`.
  - **JW300 domain bias proof (even in PyTorch Beam6):** `"Daalụ nke ukwuu."` (*"Thank you very much."*) → `"Set a good example."`; `"Ndeewo, Kedụ ka ị mere?"` (*"Hello, how are you?"*) → `"Have you done?"`. Confirms that conversational Igbo errors stem from `opus-mt-ig-en`'s JW300 training corpus, not from the Flutter/ONNX inference pipeline — strongly motivating domain/dialect fine-tuning on conversational Igbo + IgboAPI + MAFAND-MT.

---

## 4. Fine-Tuning Results Log (`Helsinki-NLP/opus-mt-ig-en` & `opus-mt-en-ig`) *(Results — Chapter 4)*

### 4.1 First T4 GPU Fine-Tuning Run (`research/scripts/finetune_opus_mt_igbo.ipynb`, 3 epochs, LR=`3e-5`, FP16, ~2.2 min total)
- **Training set size:** ~2,905 unique pairs (+15% uncased Igbo ASR aug = 3,360 for `ig→en`), strictly deduplicated against held-out `opus100_test`.
- **Quantitative Held-Out Results (`sacrebleu`, `opus100_test`, Beam 4):**
  - **`ig → en`:** Base `BLEU 59.55 / chrF++ 68.06` → Fine-Tuned **`BLEU 63.37 / chrF++ 68.85`** (**`+3.82 BLEU`**, **`+0.79 chrF++`**)
  - **`en → ig`:** Base `BLEU 58.14 / chrF++ 69.43` → Fine-Tuned **`BLEU 61.51 / chrF++ 70.94`** (**`+3.37 BLEU`**, **`+1.51 chrF++`**)
- **Qualitative Before vs. After (`ONNX Selective-INT8` greedy):**
  - `"Nwanne m nwoke, Kedụ ka ị mere n'ụbọchị nke taa?"` → Base: *"My brother, and if so, what did you do on this day?"* → Fine-Tuned: ***"My brother, how are you doing today?"***
  - `"Aha m bụ George."` → Base Greedy: *"George, who was a young man, was a good worker."* → Fine-Tuned: ***"My name is George."***
  - `"Daalụ nke ukwuu."` → Base: *"Set a good example."* → Fine-Tuned: ***"Thank you very much."***
  - `"Biko nye m mmiri ka m ṅụọ."` → Fine-Tuned: ***"Please give me water to drink."***
  - `en → ig`: `"Thank you very much."` → ***"Ana m ekele gị nke ukwuu."***; `"My name is George."` → ***"Aha m bụ George."***; `"Please give me water to drink."` → ***"Biko nye m mmiri ka m ṅụọ."***
- **Remaining edge observations to note / refine in v2:**
  - `Ndeewo` still occasionally maps to JW300 sidebar text (`"TRY THIS"`) in greedy decoding because `Ndeewo` is rare in pretrained JW300 weights and only ~156 gradient steps ran.
  - Lowercase `"ndị niger delta ... septemba"` without truecasing still loses proper nouns (`"The audience ... Imo State"`), further validating the need for EchoLang's `source.spm`-guided truecaser in front of ONNX.
  - Verify whether `masakhane/mafand` and `openlanguagedata/flores_plus` loaded in Cell 2 so the final publication evaluation includes news (`MAFAND`) and multi-domain (`FLORES+`) test tables alongside `OPUS-100`.

### 4.2 Second T4 GPU Fine-Tuning Run & `Full-INT8` Verification (`finetune_opus_mt_igbo_v2_full_int8.ipynb`, 4 epochs, MAFAND-MT GitHub TSV + OPUS-100 + 6× conversational phrasebook; `research/benchmarks/benchmark_results_v2.json`)
- **Massive Multi-Domain Gains (`PyTorch Beam 4`, $n = 300$ per held-out test set):**
  - **`ig → en`:** MAFAND-MT News `7.01 → 11.97` (**`+4.96 BLEU / +5.92 chrF++`**), FLEURS out-of-domain `9.28 → 10.87` (**`+1.59 BLEU / +1.47 chrF++`**), OPUS-100 `59.50 → 61.51` (`+2.01 BLEU`).
  - **`en → ig`:** MAFAND-MT News `5.99 → 12.40` (**`+6.41 BLEU / +6.10 chrF++` — more than doubled!**), FLEURS out-of-domain `7.64 → 12.18` (**`+4.54 BLEU / +3.26 chrF++`** with zero FLEURS training data), OPUS-100 `57.80 → 62.30` (**`+4.50 BLEU / +1.67 chrF++`**).
- **`FT Full-INT8` (`126.6 MB`: `46 MB` encoder + `80 MB` decoder) Passed Verification Gate & Deployed:**
  - **Qualitative:** Matched `FT FP32` and `FT Sel-INT8` on **7/7 `ig → en`** probes (fixing `"Ndeewo, Kedụ ka ị mere?"` → `"Hello, how are you?"` and `"Ndị Niger Delta ..."` → `"The Niger Delta will also start their crisis on September 10 of the month."`) and matched `FT Sel-INT8` on **6/6 `en → ig`** probes (`"I meela nke ukwuu."`, `"Aha m bụ George."`, `"Biko nye m mmiri ka m ṅụọ."`, `"N'ụtụtụ ọma, olee otú ezinụlọ gị si eme?"`).
  - **Quantitative ONNX Greedy (`n = 300`):** Across all 6 direction × dataset pairs, `chrF++` stays within `±0.35` of `FP32`/`Sel-INT8` — and `FT Full-INT8` beats both on **OPUS-100 `ig → en`** (`61.84 BLEU / 67.88 chrF++`, `51.9 tok/s`, **1.75×** vs FP32) and **FLEURS `en → ig`** (`11.27 BLEU / 33.62 chrF++`, `30.1 tok/s`, **1.28×**).
  - **Total EchoLang on-device model weight reduced by −53.3% (−495 MB):** `929 MB` → **`434 MB`** (`181 MB` Whisper `Q5_1` + `126.6 MB` `ig→en` + `126.6 MB` `en→ig`).
  - **Pretrained Target-Vocab OOV Observation (`en → ig`):** All three precisions (`FP32`, `Sel-INT8`, `Full-INT8`) produced `, kepu` instead of `Ndeewo, kedụ` on `"Hello, how are you?"`, whereas `"olee otú ezinụlọ gị si eme?"` and `"I meela nke ukwuu."` generated cleanly — illustrating frozen SentencePiece vocabulary coverage limits inherited from JW300 pretraining (a valuable qualitative limitation for Chapter 4/5).

---

## 5. Phase B1 Reproducible Benchmark Findings *(Camera-Ready Tables 1–3, `research/benchmarks/`)*

Evaluated on Tesla T4 GPU (`whisper.cpp` CUDA + `onnxruntime 1.32.0` + `sacrebleu 2.6.0`, seed `42`, `n = 150` FLEURS `ig_ng`/`en_us` speech clips, `n = 300` NMT pairs per dataset, `1,000`-iteration bootstrap). Full tables and LaTeX saved in [`research/benchmarks/out/paper_tables.md`](./benchmarks/out/paper_tables.md) and [`paper_tables.tex`](./benchmarks/out/paper_tables.tex).

### 5.1 Table 1 — ASR Quantization Pareto Frontier (FLEURS `ig_ng` test)
- **Quantization is virtually lossless across 3.35× compression:**
  - `NCAIR1/Igbo-ASR` `FP16` (`465.0 MB`): `49.16%` WER `[44.9, 54.2]` / `19.32%` CER (`42.98%` No-Dia WER)
  - `NCAIR1/Igbo-ASR` `Q8_0` (`252.2 MB`, −45.8%): **`47.92%`** WER `[44.6, 51.0]` / **`18.30%`** CER (`41.87%` No-Dia WER) — lowest overall error (slight regularization of repetition tails)
  - `NCAIR1/Igbo-ASR` `Q5_1` (`181.3 MB`, −61.0%, deployed): **`48.70%`** WER `[45.2, 52.0]` / `18.82%` CER (`42.55%` No-Dia WER)
  - `NCAIR1/Igbo-ASR` `Q4_0` (`138.7 MB`, −70.2%): `49.32%` WER `[46.0, 52.7]` / `19.42%` CER (`43.66%` No-Dia WER) — **5.9 MB smaller than unquantized `whisper-tiny-igbo` (`144.6 MB`)**!
- **Verified Relative Error Reductions (vs. Baselines):**
  - vs. `Whisper-Tiny-Igbo (Ogbonna, FP32)` (`144.6 MB`, `146.81%` WER / `133.88%` CER): **−66.8% relative WER**, **−85.9% relative CER**, and **5.0× faster** (`7.556s → 1.520s/clip`)!
  - vs. `Whisper-Small (Zero-Shot, FP16)` (`465.0 MB`, `127.77%` WER / `83.75%` CER): **−61.9% relative WER**.
  - vs. `Whisper-Tiny (Zero-Shot, FP16)` (`74.1 MB`, `104.22%` WER / `66.65%` CER): **−53.3% relative WER**.
- **FLEURS Reference Annotation Inconsistency Finding:** Inspection of `qualitative_error_cases.csv` (`fleurs_id=1790`, `1975`, `1690`, `1874`) revealed that several FLEURS `ig_ng` gold transcripts omit Igbo subdots (`Oru ya...`, `Onu ogugu ndi mmadu...`), whereas `NCAIR1/Igbo-ASR` emits properly diacritized Igbo (`ọrụ ya...`, `ọnụ... ndị mmadụ...`). Thus standard diacritic-preserved WER penalizes valid diacritic restoration — providing a strong methodological justification for always reporting both diacritic-preserved and diacritic-stripped WER/CER.

### 5.2 Table 2 — NMT Quantization, Truecasing & Domain-Shift Ablations (`n = 300` per dataset)
- **Statistically Significant `source.spm`-Guided Truecaser Recovery:**
  - **OPUS-100:** Lowercasing drops BLEU by **−8.97** (`59.93 → 50.96`); Truecaser recovers **`+5.80 BLEU` (`+7.36 chrF++`)**, **`p = 0.0033` ($p < 0.01$)**.
  - **MAFAND-MT News:** Lowercasing drops BLEU by **−2.07** (`6.89 → 4.82`); Truecaser recovers **`+1.09 BLEU` (`+1.32 chrF++`)**, **`p = 0.0133` ($p < 0.05$)**.
  - **FLEURS:** Fine-tuned `Sel-INT8` reaches **`9.03 BLEU`** (`+0.67` over Base `8.36`, `p = 0.0532`), and even `Fine-Tuned Sel-INT8 (Uncased + Truecaser)` (`8.55 BLEU`) outperforms Base `FP32` Cased (`8.44 BLEU`).
- **Hypothesis vs. Empirical Ablation — Full-INT8 (`126.6 MB`) Matches FP32 (`499.8 MB`):**
  - After fixing `optimum`'s single-token tracing bug via direct `torch.onnx.export`, **Full-INT8 (`126.6 MB`, −74.7% size, 30.8–51.1 tok/s)** is **statistically indistinguishable** from FP32 and Selective-INT8 (`374.4 MB`) on corpus BLEU/chrF++ across all three benchmarks (`p = 0.7973` FLEURS, `p = 0.4585` MAFAND-MT, `p = 0.1429` OPUS-100). This supports switching EchoLang production bundles to Full-INT8 (saving ~248 MB per direction / ~500 MB bidirectional while accelerating decoding 1.3–1.7×).
- **Quantitative Proof of JW300 Domain Shift:** Base/FT `opus-mt-ig-en` scores `~60.0 BLEU` on JW300-heavy `OPUS-100` vs. `8.4–9.0 BLEU` on `FLEURS` and `6.9–7.4 BLEU` on `MAFAND-MT` news — proving why single-corpus evaluation overstates real-world generalization.
- *(Figure polish note for final manuscript: split `fig2_nmt_ablations` into a 2-panel subplot — Panel A: FLEURS & MAFAND-MT [0–12 BLEU], Panel B: OPUS-100 [45–65 BLEU] — so the legend never overlaps bars and out-of-domain differences are visually magnified.)*

### 5.3 Table 3 — End-to-End Cascaded S2T & Qualitative Failure Taxonomy (`FLEURS ig_ng → en_us`)
- **22.6× End-to-End BLEU Improvement:** `Whisper-Tiny-Igbo → NMT` (`0.19 BLEU / 9.15 chrF++`) vs. `NCAIR1 Q5_1 + Truecaser → NMT` (**`4.29 BLEU / 24.83 chrF++`**, recovering 84.5% of Oracle `29.39 chrF++`; Truecaser adds `+0.26 BLEU / +1.12 chrF++` over raw ASR `4.03 / 23.71`).
- **Concrete Qualitative Failure Taxonomy (from `qualitative_error_cases.csv`):**
  1. **Near-homophone / vowel-shift semantic collapse:** `fleurs_id=1918` (`Ebe Nketa` "Heritage Site" → `ebe nkịta` "dog place" → *"world's dogy dogs"*); `fleurs_id=1975` (`Ọnụ ọgụgụ` "population" → `ọnụ ọgwụgwọ` "medical treatment" → *"city's medical center ... health-care effort"*).
  2. **Code-switched numerals & OOV foreign entities:** `fleurs_id=1724` (`400 A.D. / 1100 A.D.` → `fourhunderedị / one thousand one edi`); `fleurs_id=1918/1790` (`Sundarbans / UNESCO / philatelist` → `sọndabans / yunesịkụ / krilat listụ`).
  3. **Whisper repetition tails:** `fleurs_id=1790` (`...nani.nna nna nna...`), `fleurs_id=1822` (`...nna m nna m...`).

---

## 6. Phase B2 Physical Mobile Profiling Findings *(Table 4 — RQ3, RQ4, RQ5)*

### 6.1 Physical iPhone XS (`Apple A12 Bionic`, 6 cores, 4 GB RAM, `iOS 18.7.2`, `--release`, 20 utterances + 1 warm-up; [`mobile_ios_iphone_xs_release.json`](./benchmarks/mobile_ios_iphone_xs_release.json))
- **Feasibility on Resource-Constrained Legacy Hardware (2018 4 GB iPhone):** EchoLang runs the complete offline `434.51 MB` bidirectional pipeline (`Whisper-Small Q5_1` + `ig→en` & `en→ig` `Full-INT8`) with **`144.2 MB` start → `613.2 MB` peak RSS** and zero iOS Jetsam OOM kills, validating single-direction ONNX session disposal + Full-INT8 compression.
- **Sub-Second On-Device NMT (`Full-INT8`):**
  - `ig → en` Greedy (`Beam ×1`): **`326.7 ± 119.9 ms`** (`37.1 tok/s`, cold load `442 ms`)
  - `ig → en` Beam Search (`Beam ×3`, Ablation 3): **`1,099.5 ± 336.2 ms`** (`10.7 tok/s` — 3.4× NMT time, adding only **+3.0%** to total end-to-end latency while visibly improving fluency on Clip 1 & Clip 2)
  - `en → ig` Greedy (`Beam ×1`): **`215.0 ± 101.7 ms`** (`45.0 tok/s`, cold load `895 ms`)
  - `source.spm` Truecaser bridge: **`77.4 ± 14.1 µs`** (`0.08 ms`, negligible overhead)
- **Bottleneck Decomposition & Sustained Thermal Throttling:**
  - **98.7%** of end-to-end latency (`25.54s / 25.87s`, `RTF = 3.992 ± 0.606`) is CPU-only `Whisper-Small` (`244M`, `Q5_1`), whereas NMT takes only **1.3%** (`0.33s`).
  - Back-to-back inference across 4 passes caused monotonic **+24.1% thermal throttling** on A12 Bionic (`Pass 1: 23.05s` → `Pass 2: 24.20s` → `Pass 3: 26.32s` → `Pass 4: 28.60s`).
  - **8.0× Simulator vs. Physical Device Gap:** Apple Silicon Simulator (`mobile_ios_simulator_debug.json`, `RTF = 0.496`) ran 8× faster than physical iPhone XS (`RTF = 3.992`), providing concrete evidence against simulator-only latency reporting in mobile AI literature.

### 6.2 Physical Samsung Galaxy A55 5G (`SM-A556E`, `Exynos 1480`, 8 cores, Android `--release`, 20 utterances + 1 warm-up; [`mobile_android_galaxy_a55_release.json`](./benchmarks/mobile_android_galaxy_a55_release.json))
- **Faster Multi-Threaded Whisper & Steady Thermals:** `22,238 ± 2,485 ms` (`RTF = 3.501 ± 0.744`) — **12.9% faster** than iPhone XS (`25.54s`) with only **+4.0% thermal drift** (`Pass 1: 22.51s` → `Pass 4: 23.41s`, vs. `+24.1%` on 2018 iPhone XS).
- **Sub-Second Bidirectional NMT (`Full-INT8`) & Clean Memory Release:**
  - `ig → en` Greedy (`Beam ×1`): **`769.1 ± 288.9 ms`** (`15.2 tok/s`, cold load `1,663 ms`)
  - `ig → en` Beam Search (`Beam ×3`): **`2,532.3 ± 760.3 ms`** (`4.6 tok/s`, +7.7% E2E latency)
  - `en → ig` Greedy (`Beam ×1`): **`546.3 ± 287.6 ms`** (`18.3 tok/s`, cold load `1,966 ms`)
  - `source.spm` Truecaser: **`136.4 ± 163.6 µs`** (p50 `88 µs`)
  - Process RSS: `590.2 MB` start → `793.3 MB` peak → **`363.9 MB` end** (confirming clean session disposal / zero leak).
- **Cross-Platform Asymmetry & Determinism (RQ4 Headline Finding):**
  - 8-core Android leads on multi-threaded Whisper compute (**−12.9% STT**, **−11.1% E2E**), while Apple's A12 leads by **2.4× on autoregressive ONNX NMT** (`327 ms` vs. `769 ms`) and **2.2–3.8× on ONNX cold load** (`442 ms` vs. `1,663 ms`).
  - **100% character-for-character deterministic parity** across all 20 Igbo utterances and 6 `en→ig` probes between iOS (SwiftPM) and Android (JNI).

---

## 7. Ablation & Experiment Tracker *(Phase B)*

- [x] **Ablation 1 (ASR Quantization):** `whisper-tiny` vs. `whisper-tiny-igbo` vs. `whisper-small` vs. `NCAIR1/Igbo-ASR` (`FP16`, `Q8_0`, `Q5_1`, `Q4_0`) on FLEURS `ig_ng` test — WER & CER (with and without diacritics) + 95% bootstrap CIs + RTF.
- [x] **Ablation 2 (NMT Quantization):** `opus-mt-ig-en` `FP32` vs. `Selective-INT8 (preserve lm_head)` vs. `Full-INT8` — BLEU, chrF++, size (MB), tokens/sec, paired bootstrap p-values.
- [x] **Ablation 3 (Decoding Strategy):** Greedy (`Beam ×1`: `326.7 ms` / `37.1 tok/s`) vs. Beam Search (`Beam ×3`: `1,099.5 ms` / `10.7 tok/s`, +3.0% E2E latency with clear qualitative fluency gains on Clip 1 & Clip 2) benchmarked on physical iPhone XS `--release`.
- [x] **Ablation 4 (Truecasing Bridge):** Raw uncased ASR/text → NMT vs. `source.spm`-Truecased → NMT — statistically significant on OPUS-100 (`p=0.0033`) and MAFAND-MT (`p=0.0133`) plus `+1.12 chrF++` in cascaded FLEURS S2T.
- [x] **Ablation 5 (Domain Fine-Tuning):** Base `opus-mt-ig-en` vs. fine-tuned `opus-mt-ig-en` evaluated across FLEURS (`+0.67 BLEU`, `p=0.0532`), MAFAND-MT, and OPUS-100 (`+3.82 BLEU` Beam 4).
