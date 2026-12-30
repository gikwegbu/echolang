# EchoLang Tier 2 Peer-Review Benchmark Tables (IEEE_ACCESS)
- **whisper.cpp commit:** `n/a`
- **sacreBLEU BLEU signature:** `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- **sacreBLEU chrF++ signature:** `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`

## Table 1: Full FLEURS ig_ng ASR Quantization & Meta MMS Baseline
| Model                       |   Size (MB) |   WER (%) | WER 95% CI   |   CER (%) |   No-Dia WER (%) |   No-Dia CER (%) | Rep Tails   | Subdots Restored   |   Mean Lat (s) |   RTF (GPU) |
|:----------------------------|------------:|----------:|:-------------|----------:|-----------------:|-----------------:|:------------|:-------------------|---------------:|------------:|
| NCAIR1/Igbo-ASR (FP16)      |      465.01 |     45.43 | [44.2, 46.7] |     17.06 |            40.31 |            14.23 | 3/969       | 100/100            |          1.902 |      0.1064 |
| NCAIR1/Igbo-ASR (Q8_0)      |      252.21 |     45.47 | [44.2, 46.7] |     17.06 |            40.41 |            14.23 | 2/969       | 100/100            |          1.468 |      0.0821 |
| NCAIR1/Igbo-ASR (Q5_1)      |      181.28 |     45.54 | [44.4, 46.7] |     17.1  |            40.44 |            14.25 | 4/969       | 100/100            |          1.327 |      0.0742 |
| NCAIR1/Igbo-ASR (Q4_0)      |      138.72 |     46.85 | [45.7, 48.0] |     17.86 |            41.72 |            14.89 | 4/969       | 100/100            |          1.208 |      0.0676 |
| Meta MMS-1B-All (ibo, FP16) |     3850    |     43.68 | [42.6, 44.8] |     12.89 |            38.14 |            10.18 | 0/969       | 100/100            |          0.175 |      0.0098 |

### ASR Paired Bootstrap Tests
| Comparison                 |   delta_wer_pct | ci95             |   p_value |
|:---------------------------|----------------:|:-----------------|----------:|
| NCAIR1 Q8_0 vs FP16        |           0.043 | [-0.202, 0.265]  |     0.764 |
| NCAIR1 Q5_1 vs FP16        |           0.109 | [-0.283, 0.504]  |     0.694 |
| NCAIR1 Q4_0 vs FP16        |           1.426 | [0.835, 1.975]   |     0     |
| Meta MMS-1B vs NCAIR1 Q5_1 |          -1.859 | [-2.794, -0.955] |     0     |

## NLLB-200-distilled-600M Baseline
| direction   | dataset   |   bleu |   chrf++ |
|:------------|:----------|-------:|---------:|
| ig_en       | FLEURS    |  27.64 |    49.33 |
| ig_en       | MAFAND-MT |  17.75 |    42.26 |
| ig_en       | OPUS-100  |  28.89 |    41.04 |
| en_ig       | FLEURS    |  15.83 |    40.36 |
| en_ig       | MAFAND-MT |  16.9  |    44.24 |
| en_ig       | OPUS-100  |  24.03 |    33.61 |

## Intrinsic Casing P/R/F1
| Dataset   | Method                |   precision |   recall |    f1 |   tp |   fp |   fn |
|:----------|:----------------------|------------:|---------:|------:|-----:|-----:|-----:|
| FLEURS    | Sentence-Initial Only |       99.14 |    35.27 | 52.03 |  346 |    3 |  635 |
| FLEURS    | source.spm Truecaser  |       93.31 |    59.73 | 72.84 |  586 |   42 |  395 |
| MAFAND-MT | Sentence-Initial Only |       99.8  |    35.93 | 52.84 | 1479 |    3 | 2637 |
| MAFAND-MT | source.spm Truecaser  |       96.89 |    57.58 | 72.23 | 2370 |   76 | 1746 |
| OPUS-100  | Sentence-Initial Only |       98.92 |    63.16 | 77.1  | 1471 |   16 |  858 |
| OPUS-100  | source.spm Truecaser  |       90.79 |    67.75 | 77.6  | 1578 |  160 |  751 |

## Truecaser Re-Test on Deployed v2 Full-INT8
| Dataset   | Input Casing          |   BLEU |   chrF++ |
|:----------|:----------------------|-------:|---------:|
| FLEURS    | Uncased               |   8.32 |    30.58 |
| FLEURS    | Sent-Initial Baseline |   8.51 |    30.4  |
| FLEURS    | source.spm Truecaser  |   8.95 |    31.19 |
| FLEURS    | Gold Cased            |   9.35 |    32    |
| MAFAND-MT | Uncased               |   8.56 |    30.68 |
| MAFAND-MT | Sent-Initial Baseline |   8.84 |    31.03 |
| MAFAND-MT | source.spm Truecaser  |   9.66 |    32.24 |
| MAFAND-MT | Gold Cased            |  10.82 |    33.53 |
| OPUS-100  | Uncased               |  50.87 |    58.48 |
| OPUS-100  | Sent-Initial Baseline |  57.57 |    65.09 |
| OPUS-100  | source.spm Truecaser  |  56.62 |    64.74 |
| OPUS-100  | Gold Cased            |  62.71 |    69    |

## Shipped v2 Full-INT8 Cascade (Full FLEURS)
| Pipeline                                          |   N |   BLEU |   chrF++ |
|:--------------------------------------------------|----:|-------:|---------:|
| Oracle (Gold Igbo -> v2 Full-INT8)                | 969 |   9.37 |    31.95 |
| Shipped Cascade: Q5_1 Raw -> v2 Full-INT8         | 969 |   4.64 |    25.98 |
| Shipped Cascade: Q5_1 + Sent-Init -> v2 Full-INT8 | 969 |   4.59 |    25.85 |
| Shipped Cascade: Q5_1 + Truecaser -> v2 Full-INT8 | 969 |   4.83 |    26.26 |