# EchoLang Model Conversion & Quantization Scripts

Reproducible scripts for generating the on-device Whisper GGML and MarianMT ONNX models bundled in EchoLang (`assets/models/`).

## Notebooks

1. **[`convert_and_quantize_models.ipynb`](./convert_and_quantize_models.ipynb)** — Converts & quantizes `NCAIR1/Igbo-ASR` (`Whisper-Small` → GGML `FP16`/`Q8_0`/`Q5_1`/`Q4_0`) and base `Helsinki-NLP/opus-mt-ig-en` / `en-ig` (verified direct PyTorch → ONNX + Selective INT8 / Full INT8).
2. **[`finetune_opus_mt_igbo.ipynb`](./finetune_opus_mt_igbo.ipynb)** *(v1 — preserved Phase A baseline)* — Free Colab **T4 GPU** (~15–20 min) fine-tuning of `Helsinki-NLP/opus-mt-ig-en` & `opus-mt-en-ig`, producing the initial Phase A `Selective-INT8` models (`benchmark_results.json`).
3. **[`finetune_opus_mt_igbo_v2_full_int8.ipynb`](./finetune_opus_mt_igbo_v2_full_int8.ipynb)** *(v2 — Full-INT8 + Verification Gate)* — Adds verified direct GitHub TSV loading for `MAFAND-MT` (`train`/`dev`/`test`), expanded conversational Igbo phrasebook (`EPOCHS = 4`), side-by-side **FT FP32 vs. FT Selective-INT8 vs. FT Full-INT8** qualitative + quantitative (`BLEU`, `chrF++`, `tok/s`, paired bootstrap `p-value`) verification, and dual-zip export (`echolang_finetuned_full_int8.zip` + `echolang_finetuned_selective_int8.zip`). See [`../ONNX_QUANTIZATION_SWITCH_GUIDE.md`](../ONNX_QUANTIZATION_SWITCH_GUIDE.md) for switching & 10-second rollback instructions.
4. **[`benchmark_paper_tables.ipynb`](./benchmark_paper_tables.ipynb)** — Reproducible camera-ready evaluation notebook generating **Tables 1–3** (ASR quantization WER/CER with & without diacritics + 95% bootstrap CIs + RTF; NMT quantization, truecasing & fine-tuning ablations + paired bootstrap p-values; End-to-End Cascaded Speech-to-Translation on aligned FLEURS `ig_ng → en_us` + `qualitative_error_cases.csv`), 300-DPI PNG/PDF vector figures, and ready-to-paste `paper_tables.md` / `paper_tables.tex` packaged as `echolang_paper_tables_and_figures.zip`.
   - Tip: Upload `echolang_finetuned_onnx_models.zip` (from notebook #2) to Colab and set `FINETUNED_ONNX_ZIP` in Cell 1 to include your fine-tuned Selective-INT8 model alongside the base models in Tables 2 and 3. Set `MAX_ASR_SAMPLES = 0` and `MAX_NMT_SAMPLES = 0` for the full official test splits.

## Quick Start (Google Colab — Recommended)

1. Upload [`convert_and_quantize_models.ipynb`](./convert_and_quantize_models.ipynb) to [Google Colab](https://colab.research.google.com/).
2. Choose `WHISPER_QUANT_FOR_APP` in Cell 1:
   - **`q5_1`** (~190 MB) — recommended balance of accuracy and size.
   - **`q4_0`** (~150 MB) — smallest footprint (matches the old unquantized FP32 `whisper-tiny-igbo` size while upgrading to `NCAIR1/Igbo-ASR` Whisper-Small).
   - **`q8_0`** (~260 MB) — near-lossless reference for benchmarking.
3. Click **Runtime → Run all**.
4. Extract the downloaded `echolang_quantized_models.zip` directly into `assets/models/` (replacing `whisper_igbo_ggml.bin` and `onnx_model_ig_en/`).

## Expected Asset Layout After Extraction

```text
assets/models/
├── whisper_igbo_ggml.bin                 # NCAIR1/Igbo-ASR (Whisper-Small Q5_1 ~190 MB or Q4_0 ~150 MB)
└── onnx_model_ig_en/
    ├── encoder_model.onnx                # Helsinki-NLP/opus-mt-ig-en INT8 (~46 MB)
    ├── decoder_model.onnx                # Helsinki-NLP/opus-mt-ig-en INT8 (~80 MB)
    ├── source.spm
    ├── vocab.json
    ├── tokenizer_config.json
    └── generation_config.json
```

Total on-device model footprint drops from **~1.2 GB** (unquantized FP32 + unused duplicates) to **~275–315 MB** while upgrading Igbo ASR from `benjaminogbonna/whisper-tiny-igbo` (100% WER) to `NCAIR1/Igbo-ASR` (~36.9% FLEURS WER).
