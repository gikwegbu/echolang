# EchoLang — Camera-Ready Benchmark Tables

## Environment
```json
{
  "python": "3.13.18",
  "platform": "Linux-6.6.159+-x86_64-with-glibc2.39",
  "cpu_count": 2,
  "gpu": "Tesla T4",
  "torch": "2.14.1+cu130",
  "onnxruntime": "1.32.0",
  "sacrebleu": "2.6.0",
  "seed": 42,
  "max_asr_samples": 150,
  "max_nmt_samples": 300
}
```

## Table 1: Igbo ASR Accuracy & Quantization (FLEURS `ig_ng` test)

| Model                             |   Size (MB) |   WER (%) | WER 95% CI     |   CER (%) |   WER No-Dia (%) |   CER No-Dia (%) |   Mean Lat (s) |   p95 Lat (s) |   RTF |
|:----------------------------------|------------:|----------:|:---------------|----------:|-----------------:|-----------------:|---------------:|--------------:|------:|
| Whisper-Tiny (Zero-Shot, FP16)    |        74.1 |    104.22 | [100.9, 109.7] |     66.65 |           103.11 |            62.76 |          2.488 |         7.532 | 0.138 |
| Whisper-Tiny-Igbo (Ogbonna, FP32) |       144.6 |    146.81 | [125.9, 169.2] |    133.88 |           146.31 |           129.47 |          7.556 |        11.875 | 0.42  |
| Whisper-Small (Zero-Shot, FP16)   |       465   |    127.77 | [116.3, 140.1] |     83.75 |           125.83 |            79.78 |          6.673 |        13.292 | 0.371 |
| NCAIR1/Igbo-ASR (Small, FP16)     |       465   |     49.16 | [44.9, 54.2]   |     19.32 |            42.98 |            16.04 |          1.716 |         2.768 | 0.095 |
| NCAIR1/Igbo-ASR (Small, Q8_0)     |       252.2 |     47.92 | [44.6, 51.0]   |     18.3  |            41.87 |            15.06 |          1.576 |         2.545 | 0.088 |
| NCAIR1/Igbo-ASR (Small, Q5_1)     |       181.3 |     48.7  | [45.2, 52.0]   |     18.82 |            42.55 |            15.45 |          1.52  |         2.382 | 0.084 |
| NCAIR1/Igbo-ASR (Small, Q4_0)     |       138.7 |     49.32 | [46.0, 52.7]   |     19.42 |            43.66 |            16.07 |          1.464 |         2.267 | 0.081 |

## Table 2: MarianMT Igbo → English Quantization, Truecasing & Fine-Tuning Ablations

| Dataset   | Variant                                              |   Size (MB) |   BLEU |   chrF++ |   Speed (tok/s) |
|:----------|:-----------------------------------------------------|------------:|-------:|---------:|----------------:|
| FLEURS    | Base ONNX FP32 (Cased)                               |       499.8 |   8.44 |    29.86 |            23.9 |
| FLEURS    | Base ONNX Selective-INT8 (Cased)                     |       374.4 |   8.36 |    30.21 |            26.7 |
| FLEURS    | Base ONNX Full-INT8 (Cased)                          |       126.6 |   8.42 |    30.1  |            30.8 |
| FLEURS    | Base ONNX Selective-INT8 (Uncased)                   |       374.4 |   7.42 |    29.04 |            26.3 |
| FLEURS    | Base ONNX Selective-INT8 (Uncased + Truecaser)       |       374.4 |   7.8  |    29.56 |            26.9 |
| FLEURS    | Fine-Tuned ONNX Selective-INT8 (Cased)               |       374.5 |   9.03 |    30.29 |            26.4 |
| FLEURS    | Fine-Tuned ONNX Selective-INT8 (Uncased + Truecaser) |       374.5 |   8.55 |    29.5  |            27.1 |
| MAFAND-MT | Base ONNX FP32 (Cased)                               |       499.8 |   7.37 |    28.3  |            28   |
| MAFAND-MT | Base ONNX Selective-INT8 (Cased)                     |       374.4 |   6.89 |    29.02 |            31.4 |
| MAFAND-MT | Base ONNX Full-INT8 (Cased)                          |       126.6 |   7.11 |    28.79 |            39.1 |
| MAFAND-MT | Base ONNX Selective-INT8 (Uncased)                   |       374.4 |   4.82 |    25.65 |            28.1 |
| MAFAND-MT | Base ONNX Selective-INT8 (Uncased + Truecaser)       |       374.4 |   5.91 |    26.97 |            31   |
| MAFAND-MT | Fine-Tuned ONNX Selective-INT8 (Cased)               |       374.5 |   6.95 |    28.37 |            31.2 |
| MAFAND-MT | Fine-Tuned ONNX Selective-INT8 (Uncased + Truecaser) |       374.5 |   6.16 |    26.83 |            30   |
| OPUS-100  | Base ONNX FP32 (Cased)                               |       499.8 |  60.42 |    67.31 |            29.9 |
| OPUS-100  | Base ONNX Selective-INT8 (Cased)                     |       374.4 |  59.93 |    66.98 |            37.5 |
| OPUS-100  | Base ONNX Full-INT8 (Cased)                          |       126.6 |  60.46 |    67.33 |            51.1 |
| OPUS-100  | Base ONNX Selective-INT8 (Uncased)                   |       374.4 |  50.96 |    56.79 |            37.2 |
| OPUS-100  | Base ONNX Selective-INT8 (Uncased + Truecaser)       |       374.4 |  56.76 |    64.15 |            36.6 |
| OPUS-100  | Fine-Tuned ONNX Selective-INT8 (Cased)               |       374.5 |  60.09 |    66.61 |            34.9 |
| OPUS-100  | Fine-Tuned ONNX Selective-INT8 (Uncased + Truecaser) |       374.5 |  55.3  |    62.25 |            33.9 |

## Table 3: End-to-End Cascaded Speech-to-Translation (FLEURS `ig_ng` → `en_us`)

| Pipeline                                                 |   BLEU |   chrF++ |
|:---------------------------------------------------------|-------:|---------:|
| Oracle (Gold Igbo -> Fine-Tuned Sel-INT8)                |   8.48 |    29.39 |
| Cascaded: NCAIR1 Q5_1 (Raw) -> Fine-Tuned Sel-INT8       |   4.03 |    23.71 |
| Cascaded: NCAIR1 Q5_1 + Truecaser -> Fine-Tuned Sel-INT8 |   4.29 |    24.83 |
| Baseline: Whisper-Tiny-Igbo -> Fine-Tuned Sel-INT8       |   0.19 |     9.15 |

## Paired Bootstrap Significance Tests

| Dataset    | Comparison                               |   ΔBLEU |   ΔchrF++ |   p-value (BLEU) |
|:-----------|:-----------------------------------------|--------:|----------:|-----------------:|
| FLEURS     | Truecaser vs Uncased (Base Sel-INT8)     |    0.38 |      0.52 |           0.3455 |
| FLEURS     | Selective-INT8 vs Full-INT8 (Base Cased) |   -0.06 |      0.11 |           0.7973 |
| FLEURS     | Fine-Tuned vs Base (Sel-INT8 Cased)      |    0.67 |      0.08 |           0.0532 |
| MAFAND-MT  | Truecaser vs Uncased (Base Sel-INT8)     |    1.09 |      1.32 |           0.0133 |
| MAFAND-MT  | Selective-INT8 vs Full-INT8 (Base Cased) |   -0.22 |      0.23 |           0.4585 |
| MAFAND-MT  | Fine-Tuned vs Base (Sel-INT8 Cased)      |    0.06 |     -0.65 |           0.9003 |
| OPUS-100   | Truecaser vs Uncased (Base Sel-INT8)     |    5.8  |      7.36 |           0.0033 |
| OPUS-100   | Selective-INT8 vs Full-INT8 (Base Cased) |   -0.53 |     -0.35 |           0.1429 |
| OPUS-100   | Fine-Tuned vs Base (Sel-INT8 Cased)      |    0.17 |     -0.37 |           0.9402 |
| FLEURS-S2T | Cascaded + Truecaser vs Cascaded Raw     |    0.26 |      1.12 |           0.5914 |
