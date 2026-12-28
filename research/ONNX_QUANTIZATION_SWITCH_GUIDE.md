# EchoLang — ONNX Quantization Switch & Verification Guide (`Selective-INT8` ⇄ `Full-INT8`)

This guide explains **why** switching EchoLang's MarianMT ONNX models from `Selective-INT8` to `Full-INT8` is scientifically supported by Phase B1, how the **before** and **after** fine-tuning notebooks differ, how to **verify** `Fine-Tuned Full-INT8` before deploying it, and how to **switch now or roll back in 10 seconds** with zero Flutter code changes.

---

## 1. Empirical Rationale (From Phase B1 Table 2)

During Phase A, we hypothesized that quantizing MarianMT's shared `56,127 × 512` token embedding and `lm_head` projection matrix to 8-bit would degrade translation accuracy, so we initially deployed **`Selective-INT8`** (`374.4 MB` per direction).

Phase B1's paired bootstrap ablation ($n = 1{,}000$, `300` test pairs per dataset; see [`research/benchmarks/out/paper_tables.md`](./benchmarks/out/paper_tables.md)) tested that hypothesis directly:

| Dataset | FP32 (`499.8 MB`) | Selective-INT8 (`374.4 MB`) | Full-INT8 (`126.6 MB`) | p-value (`Sel` vs. `Full`) | Speed (`FP32` → `Sel` → `Full`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FLEURS** | `8.44 BLEU / 29.86 chrF++` | `8.36 / 30.21` | **`8.42 / 30.10`** | `0.7973` (n.s.) | `23.9 → 26.7 → 30.8 tok/s` |
| **MAFAND-MT** | `7.37 BLEU / 28.30 chrF++` | `6.89 / 29.02` | **`7.11 / 28.79`** | `0.4585` (n.s.) | `28.0 → 31.4 → 39.1 tok/s` |
| **OPUS-100** | `60.42 BLEU / 67.31 chrF++` | `59.93 / 66.98` | **`60.46 / 67.33`** | `0.1429` (n.s.) | `29.9 → 37.5 → 51.1 tok/s` |

### Mobile Impact on EchoLang
- **Total on-device model weight drops by −53% (−494 MB):**
  - Current (`Selective-INT8`): `181 MB` (Whisper `Q5_1`) + `374 MB` (`ig→en`) + `374 MB` (`en→ig`) = **`~929 MB`**
  - Upgraded (`Full-INT8`): `181 MB` (Whisper `Q5_1`) + `127 MB` (`ig→en`) + `127 MB` (`en→ig`) = **`~435 MB`**
- **Faster decoding & lower peak RAM:** **1.3–1.7× faster CPU tokens/sec** and substantially lower RAM footprint for **Phase B2** physical iOS & Android profiling.
- **Zero Flutter/Dart/iOS/Android code changes:** Both variants share identical filenames (`encoder_model.onnx`, `decoder_model.onnx`), tensor signatures, and tokenizer files (`source.spm`, `vocab.json`, `generation_config.json`).

---

## 2. Before vs. After Notebooks (Both Preserved)

The original v1 notebook is **kept completely untouched** so you can always reproduce or revert to your Phase A baseline:

| Role | Notebook Path | What It Does |
| :--- | :--- | :--- |
| **Before (v1 — Untouched)** | [`research/scripts/finetune_opus_mt_igbo.ipynb`](./scripts/finetune_opus_mt_igbo.ipynb) | Original Phase A script (`EPOCHS = 3`, `ONNX_QUANT_FOR_APP = "int8_selective"`, HF `masakhane/mafand` loader, single output zip `echolang_finetuned_onnx_models.zip`). |
| **After (v2 — Full-INT8 + Verification)** | [`research/scripts/finetune_opus_mt_igbo_v2_full_int8.ipynb`](./scripts/finetune_opus_mt_igbo_v2_full_int8.ipynb) | 1. Fixes `MAFAND-MT` (`train`/`dev`/`test`) via verified direct GitHub TSV.<br>2. Expands conversational Igbo phrasebook (`Ndeewo`, `kedụ`, greetings) + `EPOCHS = 4`.<br>3. Defaults to `ONNX_QUANT_FOR_APP = "int8_full"` and adds a **side-by-side Verification Gate (Cell 6)** comparing **`FT FP32` vs. `FT Selective-INT8` vs. `FT Full-INT8`** on both **13 conversational/news probes** and **held-out BLEU/chrF++/tok-s + paired bootstrap `p-value`** across `MAFAND-MT`, `OPUS-100`, and `FLEURS`.<br>4. Packages **two separate zips** (`echolang_finetuned_full_int8.zip` & `echolang_finetuned_selective_int8.zip`) from the exact same checkpoint. |

### Exact Technical Difference Between `Selective-INT8` and `Full-INT8` in Cell 5
Both quantize from the **exact same verified FP32 ONNX graph** (never re-quantizing an already-quantized file):

```python
# Selective-INT8 (~374 MB): keeps lm_head and shared embeddings in FP32
quantize_dynamic(
    model_input=src, model_output=dst_sel,
    op_types_to_quantize=["MatMul"],
    nodes_to_exclude=find_lm_head_and_embed_nodes(src),
    weight_type=QuantType.QUInt8, per_channel=True, reduce_range=False,
)

# Full-INT8 (~127 MB): quantizes all linear/embedding weights dynamically
quantize_dynamic(
    model_input=src, model_output=dst_full,
    weight_type=QuantType.QUInt8, per_channel=True, reduce_range=False,
)
```

---

## 3. Step-by-Step: Verify & Switch to `Full-INT8` Now

### Step 1 — Back Up Your Current Working `Selective-INT8` Models First
Run this once from the project root so you always have a 1-command local rollback copy (stored outside `assets/` so Flutter never bundles it):

```bash
mkdir -p ~/echolang_model_backups/v1_selective_int8
cp -R assets/models/onnx_model_ig_en assets/models/onnx_model_en_ig ~/echolang_model_backups/v1_selective_int8/
ls -lh ~/echolang_model_backups/v1_selective_int8/onnx_model_ig_en/
```

### Step 2 — Run Verification on Colab T4 GPU
1. Upload [`research/scripts/finetune_opus_mt_igbo_v2_full_int8.ipynb`](./scripts/finetune_opus_mt_igbo_v2_full_int8.ipynb) to Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Keep `ONNX_QUANT_FOR_APP = "int8_full"` and `PACKAGE_BOTH_ZIPS = True` in Cell 1, then click **Runtime → Run all** (~15–20 min).

### Step 3 — Check the Verification Gate (Cell 6 Output) Before Switching
Inspect Cell 6's printed tables and confirm **all three pass criteria**:
- [ ] **Qualitative `ig → en` & `en → ig` probes:** `Full-INT8` matches `FP32` / `Selective-INT8` cleanly on everyday Igbo sentences (`"Ndeewo, Kedụ ka ị mere?"`, `"Aha m bụ George."`, `"Daalụ nke ukwuu."`, `"Biko nye m mmiri ka m ṅụọ."`, `"Nwanne m nwoke..."`) with **no JW300 drift** or trailing hallucinations.
- [ ] **Quantitative parity:** Paired bootstrap `p-value > 0.05` (or `ΔBLEU >= -0.5`) between `FT Full-INT8` and `FT Selective-INT8` across `MAFAND-MT`, `OPUS-100`, and `FLEURS`.
- [ ] **Size & speedup confirmed:** Combined `encoder_model.onnx + decoder_model.onnx` ≈ `~127 MB` per direction (vs. `~374 MB` for `Selective-INT8`) with faster `tok/s`.

### Step 4 — Install `Full-INT8` into EchoLang (`assets/models/`)
Save both downloaded zips in `~/echolang_model_backups/`, then extract `echolang_finetuned_full_int8.zip` into `assets/models/`:

```bash
# Save both Colab zips for instant future switching
mv ~/Downloads/echolang_finetuned_full_int8.zip ~/echolang_model_backups/
mv ~/Downloads/echolang_finetuned_selective_int8.zip ~/echolang_model_backups/

# Swap assets/models/ to Full-INT8 (zero Dart/iOS/Android edits needed)
rm -rf assets/models/onnx_model_ig_en assets/models/onnx_model_en_ig
unzip -o ~/echolang_model_backups/echolang_finetuned_full_int8.zip "onnx_model_*" -d assets/models/

# Save the v2 benchmark JSON into research/benchmarks/
unzip -o ~/echolang_model_backups/echolang_finetuned_full_int8.zip benchmark_results_v2.json -d research/benchmarks/

# Verify new smaller sizes (~46–50 MB encoder + ~75–80 MB decoder)
ls -lh assets/models/onnx_model_ig_en/ assets/models/onnx_model_en_ig/
```

Then rebuild and test on your device:
```bash
flutter clean && flutter pub get && flutter run --release
```

---

## 4. How to Switch Back to `Selective-INT8` Anytime (10-Second Rollback)

Because the Flutter code (`lib/igbo_translation_service.dart`), `pubspec.yaml`, and native iOS/Android layers are **100% identical** between `Full-INT8` and `Selective-INT8`, rolling back is just replacing the two folders:

- **Rollback to v2 `Selective-INT8`:**
  ```bash
  rm -rf assets/models/onnx_model_ig_en assets/models/onnx_model_en_ig
  unzip -o ~/echolang_model_backups/echolang_finetuned_selective_int8.zip "onnx_model_*" -d assets/models/
  flutter run --release
  ```
- **Rollback to original v1 `Selective-INT8`:**
  ```bash
  rm -rf assets/models/onnx_model_ig_en assets/models/onnx_model_en_ig
  cp -R ~/echolang_model_backups/v1_selective_int8/onnx_model_ig_en assets/models/
  cp -R ~/echolang_model_backups/v1_selective_int8/onnx_model_en_ig assets/models/
  flutter run --release
  ```

---

## 5. Paper & Documentation Checklist After Switching

Once `Fine-Tuned Full-INT8` passes Step 3 and is installed in EchoLang:
1. [x] **Verified & Installed (`2026-12-28`):** `echolang_finetuned_full_int8.zip` extracted to `assets/models/` (`46 MB` encoder + `80 MB` decoder = `126.6 MB` per direction; total app models **`~434 MB`**) and `benchmark_results_v2.json` archived in `research/benchmarks/`.
2. [x] **Updated [`README.md`](../README.md) & [`research/research_pointer.md`](./research_pointer.md):** Logged all 6 `Base → v2 FT` gains (`+4.96` / `+6.41 BLEU` on MAFAND-MT; `+1.59` / `+4.54 BLEU` on out-of-domain FLEURS) and the 13/13 qualitative + 6/6 quantitative `FT Full-INT8` verification gate.
3. [ ] **Optional 3-minute Table 3 refresh:** Re-run Cell 6 of [`benchmark_paper_tables.ipynb`](./scripts/benchmark_paper_tables.ipynb) with `FINETUNED_ONNX_ZIP = "/content/echolang_finetuned_full_int8.zip"` so Table 3 also reflects v2 `Full-INT8`.
4. [ ] **Proceed to Phase B2:** Run physical iPhone & Android Release-mode profiling with the leaner **~434 MB Full-INT8** build for **Table 4** of the manuscript.
