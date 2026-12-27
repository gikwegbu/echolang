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

---

## 5. Planned Ablations & Experiments to Validate These Pointers *(Phase B)*

- [ ] **Ablation 1 (ASR Quantization):** `whisper-tiny` vs. `whisper-tiny-igbo` vs. `whisper-small` vs. `NCAIR1/Igbo-ASR` (`FP16`, `Q8_0`, `Q5_1`, `Q4_0`) on FLEURS `ig_ng` & Common Voice Igbo test — WER & CER (with and without diacritics).
- [ ] **Ablation 2 (NMT Quantization):** `opus-mt-ig-en` `FP32` vs. `FP16` vs. `INT8 (preserve lm_head)` vs. `INT8 (full)` — BLEU, chrF++, size (MB), tokens/sec.
- [ ] **Ablation 3 (Decoding Strategy):** Greedy (`num_beams=1`) vs. Beam Search (`num_beams=3`, `num_beams=6`) — BLEU/chrF++ vs. mobile latency.
- [ ] **Ablation 4 (Truecasing Bridge):** Raw uncased ASR → NMT vs. Truecased ASR → NMT — quantifying BLEU/chrF++ recovery from fixing subword fragmentation.
- [ ] **Ablation 5 (Domain Fine-Tuning — Optional High-Impact Extension):** Base `opus-mt-ig-en` vs. `opus-mt-ig-en` fine-tuned on IgboAPI + MAFAND-MT conversational/dialectal Igbo.
