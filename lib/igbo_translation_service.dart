import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:path_provider/path_provider.dart';

/// Structured telemetry returned by [IgboTranslationService.translateWithMetrics].
class TranslationResult {
  final String text;
  final String truecasedInput;
  final int inputTokens;
  final int outputTokens;
  final int unkCount;
  final int numBeams;
  final int truecaseUs;
  final int encoderMs;
  final int decoderMs;
  final int totalMs;
  final double tokensPerSec;

  const TranslationResult({
    required this.text,
    required this.truecasedInput,
    required this.inputTokens,
    required this.outputTokens,
    required this.unkCount,
    required this.numBeams,
    required this.truecaseUs,
    required this.encoderMs,
    required this.decoderMs,
    required this.totalMs,
    required this.tokensPerSec,
  });

  Map<String, dynamic> toJson() => {
        'text': text,
        'truecased_input': truecasedInput,
        'input_tokens': inputTokens,
        'output_tokens': outputTokens,
        'unk_count': unkCount,
        'num_beams': numBeams,
        'truecase_us': truecaseUs,
        'encoder_ms': encoderMs,
        'decoder_ms': decoderMs,
        'total_ms': totalMs,
        'tokens_per_sec': double.parse(tokensPerSec.toStringAsFixed(2)),
      };
}

/// Offline Igbo ⇄ English MarianMT translator powered by `flutter_onnxruntime`
/// with a pure-Dart SentencePiece Unigram tokenizer (`source.spm` + `vocab.json`),
/// Igbo Unicode NFC diacritic normalization, `bad_words_ids` masking, and
/// configurable greedy or beam-search decoding.
class IgboTranslationService {
  final OnnxRuntime _ort = OnnxRuntime();

  OrtSession? _encoderSession;
  OrtSession? _decoderSession;
  _SentencePieceUnigramTokenizer? _tokenizer;
  String? _loadedModelBasePath;
  int _lastInitMs = 0;
  int _lastModelBytes = 0;

  int _decoderStartTokenId = 56126;
  int _eosTokenId = 0;
  int _padTokenId = 56126;
  int _unkTokenId = 1;
  int _vocabSize = 56127;
  final Set<int> _badWordIds = <int>{56126};

  bool get isReady =>
      _encoderSession != null && _decoderSession != null && _tokenizer != null;

  String? get loadedModelBasePath => _loadedModelBasePath;
  int get lastInitMs => _lastInitMs;
  int get lastModelBytes => _lastModelBytes;

  /// Loads tokenizer metadata, SentencePiece model, and ONNX encoder/decoder
  /// sessions from Flutter assets under [modelBasePath].
  ///
  /// Safely closes any previously loaded direction first so only one ONNX
  /// model pair resides in memory at a time. Set [forceReload] to true when
  /// measuring cold-start ONNX session load latency in benchmarks.
  Future<void> init({
    String modelBasePath = 'assets/models/onnx_model_ig_en',
    bool forceReload = false,
  }) async {
    final base = modelBasePath.endsWith('/')
        ? modelBasePath.substring(0, modelBasePath.length - 1)
        : modelBasePath;

    if (!forceReload && isReady && _loadedModelBasePath == base) {
      return;
    }

    // Release any previously loaded model sessions before loading the new one.
    await dispose();

    // 1. Load generation_config.json & tokenizer_config.json.
    final genConfigStr =
        await rootBundle.loadString('$base/generation_config.json');
    final genConfig = jsonDecode(genConfigStr) as Map<String, dynamic>;

    String sourceLang = 'ig';
    try {
      final tokConfigStr =
          await rootBundle.loadString('$base/tokenizer_config.json');
      final tokConfig = jsonDecode(tokConfigStr) as Map<String, dynamic>;
      sourceLang = (tokConfig['source_lang'] as String?) ?? 'ig';
    } catch (_) {}

    _decoderStartTokenId =
        (genConfig['decoder_start_token_id'] as num?)?.toInt() ?? 56126;
    _eosTokenId = (genConfig['eos_token_id'] as num?)?.toInt() ?? 0;
    _padTokenId = (genConfig['pad_token_id'] as num?)?.toInt() ?? 56126;

    _badWordIds
      ..clear()
      ..add(_padTokenId);
    final rawBadWords = genConfig['bad_words_ids'];
    if (rawBadWords is List) {
      for (final entry in rawBadWords) {
        if (entry is List && entry.length == 1 && entry.first is num) {
          _badWordIds.add((entry.first as num).toInt());
        }
      }
    }

    // 2. Load vocab.json and SentencePiece source.spm.
    final vocabStr = await rootBundle.loadString('$base/vocab.json');
    final rawVocab = jsonDecode(vocabStr) as Map<String, dynamic>;
    final vocab = <String, int>{};
    final idToPiece = <int, String>{};
    rawVocab.forEach((piece, idVal) {
      final id = (idVal as num).toInt();
      vocab[piece] = id;
      idToPiece[id] = piece;
    });
    _vocabSize = vocab.length;
    _unkTokenId = vocab['<unk>'] ?? 1;

    final spmData = await rootBundle.load('$base/source.spm');
    final spmBytes = spmData.buffer
        .asUint8List(spmData.offsetInBytes, spmData.lengthInBytes);

    _tokenizer = _SentencePieceUnigramTokenizer.fromSpmBytes(
      spmBytes: spmBytes,
      vocab: vocab,
      idToPiece: idToPiece,
      unkTokenId: _unkTokenId,
      eosTokenId: _eosTokenId,
      padTokenId: _padTokenId,
      sourceLang: sourceLang,
    );

    // 3. Extract ONNX models into a path-scoped cache (avoiding
    // flutter_onnxruntime's createSessionFromAsset basename collision when two
    // directions both use `encoder_model.onnx` / `decoder_model.onnx`) and
    // verify asset signature so model swaps/quantization upgrades never load
    // stale cached bytes.
    final sw = Stopwatch()..start();
    final encFilePath = await _extractAssetScoped('$base/encoder_model.onnx');
    final decFilePath = await _extractAssetScoped('$base/decoder_model.onnx');
    _encoderSession = await _ort.createSession(encFilePath);
    _decoderSession = await _ort.createSession(decFilePath);
    _loadedModelBasePath = base;
    sw.stop();
    _lastInitMs = sw.elapsedMilliseconds;
    _lastModelBytes =
        File(encFilePath).lengthSync() + File(decFilePath).lengthSync();

    debugPrint(
      '✅ IgboTranslationService initialized ($base, src=$sourceLang) in '
      '${_lastInitMs}ms (${(_lastModelBytes / 1048576).toStringAsFixed(1)} MB, '
      'vocab=$_vocabSize, start=$_decoderStartTokenId, eos=$_eosTokenId, '
      'badWords=$_badWordIds)',
    );
  }

  /// Extracts [assetKey] into `<tmp>/echolang_onnx/<sanitized_asset_path>` so
  /// distinct model directories never collide on basename, and automatically
  /// refreshes the cached file whenever the bundled asset bytes change.
  Future<String> _extractAssetScoped(String assetKey) async {
    final tmpDir = await getTemporaryDirectory();
    final relPath = assetKey.replaceAll(RegExp(r'^/+'), '');
    final destFile = File('${tmpDir.path}/echolang_onnx/$relPath');
    final sigFile = File('${destFile.path}.sig');

    final data = await rootBundle.load(assetKey);
    final bytes =
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    final sig = _computeQuickSignature(bytes);

    final alreadyValid = destFile.existsSync() &&
        destFile.lengthSync() == bytes.length &&
        sigFile.existsSync() &&
        sigFile.readAsStringSync() == sig;

    if (!alreadyValid) {
      await destFile.parent.create(recursive: true);
      final tmpFile = File('${destFile.path}.tmp');
      await tmpFile.writeAsBytes(bytes, flush: true);
      if (destFile.existsSync()) {
        await destFile.delete();
      }
      await tmpFile.rename(destFile.path);
      await sigFile.writeAsString(sig, flush: true);
      debugPrint(
        '📦 Extracted ONNX asset $assetKey -> ${destFile.path} '
        '(${(bytes.length / 1048576).toStringAsFixed(1)} MB)',
      );
    }

    return destFile.path;
  }

  /// Fast deterministic fingerprint (length + FNV-1a over head/mid/tail slices)
  /// to detect updated/re-quantized ONNX weights without hashing 250 MB.
  String _computeQuickSignature(Uint8List bytes) {
    final len = bytes.length;
    int hash = 0x811c9dc5;
    void mixSlice(int start, int count) {
      final end = (start + count < len) ? start + count : len;
      for (int i = start; i < end; i++) {
        hash ^= bytes[i];
        hash = (hash * 0x01000193) & 0xffffffff;
      }
    }

    mixSlice(0, 4096);
    if (len > 8192) {
      mixSlice(len ~/ 2, 4096);
      mixSlice(len - 4096, 4096);
    }
    return '$len:${hash.toRadixString(16)}';
  }

  /// Translates [sourceText] using greedy decoding ([numBeams] == 1) or beam
  /// search ([numBeams] > 1) and returns only the translated text.
  Future<String> translate(
    String sourceText, {
    int maxNewTokens = 128,
    int numBeams = 1,
    double lengthPenalty = 1.0,
    void Function(String partial)? onPartialResult,
  }) async {
    final result = await translateWithMetrics(
      sourceText,
      maxNewTokens: maxNewTokens,
      numBeams: numBeams,
      lengthPenalty: lengthPenalty,
      onPartialResult: onPartialResult,
    );
    return result.text;
  }

  /// Translates [sourceText] and returns full timing & token telemetry for
  /// systems benchmarking (Phase B2).
  Future<TranslationResult> translateWithMetrics(
    String sourceText, {
    int maxNewTokens = 128,
    int numBeams = 1,
    double lengthPenalty = 1.0,
    void Function(String partial)? onPartialResult,
  }) async {
    final encoder = _encoderSession;
    final decoder = _decoderSession;
    final tokenizer = _tokenizer;
    if (encoder == null || decoder == null || tokenizer == null) {
      throw StateError('IgboTranslationService is not initialized.');
    }

    final tcSw = Stopwatch()..start();
    final normalizedInput = _normalizeIgboNfc(sourceText);
    final truecasedInput = tokenizer.truecase(normalizedInput);
    tcSw.stop();
    final inputIds = tokenizer.encode(truecasedInput);
    if (inputIds.isEmpty) {
      return TranslationResult(
        text: '',
        truecasedInput: truecasedInput,
        inputTokens: 0,
        outputTokens: 0,
        unkCount: 0,
        numBeams: numBeams,
        truecaseUs: tcSw.elapsedMicroseconds,
        encoderMs: 0,
        decoderMs: 0,
        totalMs: 0,
        tokensPerSec: 0.0,
      );
    }

    final unkCount = inputIds.where((id) => id == _unkTokenId).length;
    if (truecasedInput != normalizedInput) {
      debugPrint('Truecased input: "$normalizedInput" -> "$truecasedInput"');
    }
    debugPrint(
      'ONNX input token IDs (${inputIds.length}, unk=$unkCount): $inputIds',
    );

    final totalSw = Stopwatch()..start();
    final seqLen = inputIds.length;
    final attentionMask = List<int>.filled(seqLen, 1);

    final inputIdsTensor = await OrtValue.fromList(
      Int64List.fromList(inputIds),
      [1, seqLen],
    );
    final attentionMaskTensor = await OrtValue.fromList(
      Int64List.fromList(attentionMask),
      [1, seqLen],
    );

    Map<String, OrtValue?>? encoderOutputs;
    try {
      final encSw = Stopwatch()..start();
      encoderOutputs = await encoder.run({
        'input_ids': inputIdsTensor,
        'attention_mask': attentionMaskTensor,
      });
      encSw.stop();

      final encoderHiddenStates = encoderOutputs['last_hidden_state'];
      if (encoderHiddenStates == null) {
        throw StateError('Encoder output "last_hidden_state" was null.');
      }

      final decSw = Stopwatch()..start();
      final List<int> outputTokenIds;
      if (numBeams <= 1) {
        outputTokenIds = await _decodeGreedy(
          decoder: decoder,
          attentionMaskTensor: attentionMaskTensor,
          encoderHiddenStates: encoderHiddenStates,
          maxNewTokens: maxNewTokens,
          tokenizer: tokenizer,
          onPartialResult: onPartialResult,
        );
      } else {
        outputTokenIds = await _decodeBeamSearch(
          decoder: decoder,
          attentionMaskTensor: attentionMaskTensor,
          encoderHiddenStates: encoderHiddenStates,
          maxNewTokens: maxNewTokens,
          numBeams: numBeams,
          lengthPenalty: lengthPenalty,
          tokenizer: tokenizer,
          onPartialResult: onPartialResult,
        );
      }
      decSw.stop();
      totalSw.stop();

      final tps = decSw.elapsedMilliseconds > 0
          ? (outputTokenIds.length * 1000.0 / decSw.elapsedMilliseconds)
          : 0.0;
      debugPrint(
        'ONNX output (${outputTokenIds.length} tokens, beams=$numBeams): '
        'enc=${encSw.elapsedMilliseconds}ms, dec=${decSw.elapsedMilliseconds}ms '
        '(${tps.toStringAsFixed(1)} tok/s), total=${totalSw.elapsedMilliseconds}ms',
      );
      return TranslationResult(
        text: tokenizer.decode(outputTokenIds),
        truecasedInput: truecasedInput,
        inputTokens: inputIds.length,
        outputTokens: outputTokenIds.length,
        unkCount: unkCount,
        numBeams: numBeams,
        truecaseUs: tcSw.elapsedMicroseconds,
        encoderMs: encSw.elapsedMilliseconds,
        decoderMs: decSw.elapsedMilliseconds,
        totalMs: totalSw.elapsedMilliseconds,
        tokensPerSec: tps,
      );
    } finally {
      await inputIdsTensor.dispose();
      await attentionMaskTensor.dispose();
      if (encoderOutputs != null) {
        for (final tensor in encoderOutputs.values) {
          await tensor?.dispose();
        }
      }
    }
  }

  Future<List<int>> _decodeGreedy({
    required OrtSession decoder,
    required OrtValue attentionMaskTensor,
    required OrtValue encoderHiddenStates,
    required int maxNewTokens,
    required _SentencePieceUnigramTokenizer tokenizer,
    void Function(String partial)? onPartialResult,
  }) async {
    final generatedIds = <int>[_decoderStartTokenId];
    int repeatCount = 0;

    for (int step = 0; step < maxNewTokens; step++) {
      final stepLogits = await _runDecoderStep(
        decoder: decoder,
        attentionMaskTensor: attentionMaskTensor,
        encoderHiddenStates: encoderHiddenStates,
        decoderIds: generatedIds,
      );

      int bestTokenId = _eosTokenId;
      double bestScore = double.negativeInfinity;
      for (int i = 0; i < _vocabSize; i++) {
        if (_badWordIds.contains(i)) continue;
        final score = stepLogits[i];
        if (score > bestScore) {
          bestScore = score;
          bestTokenId = i;
        }
      }

      if (bestTokenId == _eosTokenId) {
        break;
      }

      if (generatedIds.length > 1 && generatedIds.last == bestTokenId) {
        repeatCount++;
        if (repeatCount >= 4) {
          debugPrint('Stopping early due to token repetition.');
          break;
        }
      } else {
        repeatCount = 0;
      }

      generatedIds.add(bestTokenId);
      if (onPartialResult != null) {
        final partial = tokenizer.decode(generatedIds.sublist(1));
        if (partial.isNotEmpty) {
          onPartialResult(partial);
        }
      }
    }

    return generatedIds.sublist(1);
  }

  Future<List<int>> _decodeBeamSearch({
    required OrtSession decoder,
    required OrtValue attentionMaskTensor,
    required OrtValue encoderHiddenStates,
    required int maxNewTokens,
    required int numBeams,
    required double lengthPenalty,
    required _SentencePieceUnigramTokenizer tokenizer,
    void Function(String partial)? onPartialResult,
  }) async {
    var activeBeams = <_Beam>[
      _Beam(tokens: <int>[_decoderStartTokenId], logProb: 0.0),
    ];
    final completedBeams = <_Beam>[];

    for (int step = 0; step < maxNewTokens; step++) {
      if (activeBeams.isEmpty) break;
      final candidates = <_Beam>[];

      for (final beam in activeBeams) {
        final stepLogits = await _runDecoderStep(
          decoder: decoder,
          attentionMaskTensor: attentionMaskTensor,
          encoderHiddenStates: encoderHiddenStates,
          decoderIds: beam.tokens,
        );

        // Compute log-softmax over allowed vocabulary tokens.
        double maxLogit = double.negativeInfinity;
        for (int i = 0; i < _vocabSize; i++) {
          if (_badWordIds.contains(i)) continue;
          final v = stepLogits[i];
          if (v > maxLogit) maxLogit = v;
        }
        double sumExp = 0.0;
        for (int i = 0; i < _vocabSize; i++) {
          if (_badWordIds.contains(i)) continue;
          sumExp += math.exp(stepLogits[i] - maxLogit);
        }
        final logZ = maxLogit + math.log(sumExp);

        // Track top-K tokens for this beam.
        final topIds = List<int>.filled(numBeams, _eosTokenId);
        final topLogProbs =
            List<double>.filled(numBeams, double.negativeInfinity);

        for (int i = 0; i < _vocabSize; i++) {
          if (_badWordIds.contains(i)) continue;
          final lp = stepLogits[i] - logZ;
          if (lp > topLogProbs[numBeams - 1]) {
            int pos = numBeams - 1;
            while (pos > 0 && lp > topLogProbs[pos - 1]) {
              topLogProbs[pos] = topLogProbs[pos - 1];
              topIds[pos] = topIds[pos - 1];
              pos--;
            }
            topLogProbs[pos] = lp;
            topIds[pos] = i;
          }
        }

        for (int k = 0; k < numBeams; k++) {
          final tokId = topIds[k];
          final nextLogProb = beam.logProb + topLogProbs[k];
          if (tokId == _eosTokenId) {
            completedBeams.add(_Beam(tokens: beam.tokens, logProb: nextLogProb));
          } else {
            // Penalize degenerate 4x identical token repeats.
            final len = beam.tokens.length;
            if (len >= 4 &&
                beam.tokens[len - 1] == tokId &&
                beam.tokens[len - 2] == tokId &&
                beam.tokens[len - 3] == tokId) {
              continue;
            }
            candidates.add(
              _Beam(tokens: [...beam.tokens, tokId], logProb: nextLogProb),
            );
          }
        }
      }

      candidates.sort(
        (a, b) => b
            .normalizedScore(lengthPenalty)
            .compareTo(a.normalizedScore(lengthPenalty)),
      );
      activeBeams = candidates.take(numBeams).toList();

      if (onPartialResult != null && activeBeams.isNotEmpty) {
        final partial = tokenizer.decode(activeBeams.first.tokens.sublist(1));
        if (partial.isNotEmpty) {
          onPartialResult(partial);
        }
      }

      if (completedBeams.length >= numBeams) {
        completedBeams.sort(
          (a, b) => b
              .normalizedScore(lengthPenalty)
              .compareTo(a.normalizedScore(lengthPenalty)),
        );
        final bestCompleted = completedBeams.first.normalizedScore(lengthPenalty);
        final bestActive = activeBeams.isNotEmpty
            ? activeBeams.first.normalizedScore(lengthPenalty)
            : double.negativeInfinity;
        if (bestCompleted >= bestActive) {
          break;
        }
      }
    }

    final pool = completedBeams.isNotEmpty ? completedBeams : activeBeams;
    if (pool.isEmpty) return const [];
    pool.sort(
      (a, b) => b
          .normalizedScore(lengthPenalty)
          .compareTo(a.normalizedScore(lengthPenalty)),
    );
    return pool.first.tokens.sublist(1);
  }

  /// Runs a single decoder pass and returns the Float64 logits for the final
  /// timestep, disposing all native intermediate `OrtValue`s cleanly.
  Future<Float64List> _runDecoderStep({
    required OrtSession decoder,
    required OrtValue attentionMaskTensor,
    required OrtValue encoderHiddenStates,
    required List<int> decoderIds,
  }) async {
    final decoderInputIdsTensor = await OrtValue.fromList(
      Int64List.fromList(decoderIds),
      [1, decoderIds.length],
    );

    Map<String, OrtValue?>? decoderOutputs;
    try {
      decoderOutputs = await decoder.run({
        'encoder_attention_mask': attentionMaskTensor,
        'input_ids': decoderInputIdsTensor,
        'encoder_hidden_states': encoderHiddenStates,
      });

      final logitsTensor = decoderOutputs['logits'];
      if (logitsTensor == null) {
        throw StateError('Decoder output "logits" was null.');
      }

      final flatLogits = await logitsTensor.asFlattenedList();
      final lastStepOffset = (decoderIds.length - 1) * _vocabSize;
      if (lastStepOffset + _vocabSize > flatLogits.length) {
        throw StateError(
          'Unexpected logits length: ${flatLogits.length} '
          '(expected at least ${lastStepOffset + _vocabSize})',
        );
      }

      final out = Float64List(_vocabSize);
      for (int i = 0; i < _vocabSize; i++) {
        out[i] = (flatLogits[lastStepOffset + i] as num).toDouble();
      }
      return out;
    } finally {
      await decoderInputIdsTensor.dispose();
      if (decoderOutputs != null) {
        for (final tensor in decoderOutputs.values) {
          await tensor?.dispose();
        }
      }
    }
  }

  Future<void> dispose() async {
    await _encoderSession?.close();
    await _decoderSession?.close();
    _encoderSession = null;
    _decoderSession = null;
    _tokenizer = null;
    _loadedModelBasePath = null;
  }
}

class _Beam {
  final List<int> tokens;
  final double logProb;

  const _Beam({required this.tokens, required this.logProb});

  double normalizedScore(double lengthPenalty) {
    final genLen = math.max(1, tokens.length - 1);
    final penalty = math.pow((5.0 + genLen) / 6.0, lengthPenalty).toDouble();
    return logProb / penalty;
  }
}

/// Normalizes decomposed Unicode (NFD) Igbo diacritics and smart punctuation
/// into NFC precomposed characters so SentencePiece `vocab.json` lookups do not
/// fall back to `<unk>`.
String _normalizeIgboNfc(String input) {
  var s = input
      .replaceAll('\u2018', "'")
      .replaceAll('\u2019', "'")
      .replaceAll('\u201C', '"')
      .replaceAll('\u201D', '"')
      .replaceAll('\u2013', '-')
      .replaceAll('\u2014', '-');

  // Compose base letters + combining dot below (U+0323) / dot above (U+0307)
  // / acute (U+0301) / grave (U+0300) / macron (U+0304) / tilde (U+0303).
  const replacements = <String, String>{
    'i\u0323': '\u1ECB', // ị
    'I\u0323': '\u1ECA', // Ị
    'o\u0323': '\u1ECD', // ọ
    'O\u0323': '\u1ECC', // Ọ
    'u\u0323': '\u1EE5', // ụ
    'U\u0323': '\u1EE4', // Ụ
    'n\u0307': '\u1E45', // ṅ
    'N\u0307': '\u1E44', // Ṅ
    'n\u0303': '\u00F1', // ñ
    'N\u0303': '\u00D1', // Ñ
    'a\u0301': '\u00E1', // á
    'A\u0301': '\u00C1', // Á
    'a\u0300': '\u00E0', // à
    'A\u0300': '\u00C0', // À
    'a\u0304': '\u0101', // ā
    'A\u0304': '\u0100', // Ā
    'e\u0301': '\u00E9', // é
    'E\u0301': '\u00C9', // É
    'e\u0300': '\u00E8', // è
    'E\u0300': '\u00C8', // È
    'e\u0304': '\u0113', // ē
    'E\u0304': '\u0112', // Ē
    'i\u0301': '\u00ED', // í
    'I\u0301': '\u00CD', // Í
    'i\u0300': '\u00EC', // ì
    'I\u0300': '\u00CC', // Ì
    'i\u0304': '\u012B', // ī
    'I\u0304': '\u012A', // Ī
    'o\u0301': '\u00F3', // ó
    'O\u0301': '\u00D3', // Ó
    'o\u0300': '\u00F2', // ò
    'O\u0300': '\u00D2', // Ò
    'o\u0304': '\u014D', // ō
    'O\u0304': '\u014C', // Ō
    'u\u0301': '\u00FA', // ú
    'U\u0301': '\u00DA', // Ú
    'u\u0300': '\u00F9', // ù
    'U\u0300': '\u00D9', // Ù
    'u\u0304': '\u016B', // ū
    'U\u0304': '\u016A', // Ū
  };

  replacements.forEach((nfd, nfc) {
    if (s.contains(nfd)) {
      s = s.replaceAll(nfd, nfc);
    }
  });
  return s;
}

/// Pure-Dart SentencePiece Unigram tokenizer reading `source.spm` protobuf
/// piece scores and mapping segmented pieces to MarianMT `vocab.json` IDs.
class _SentencePieceUnigramTokenizer {
  static const String _spSpace = '\u2581'; // '▁'

  final Map<String, double> _pieceScores;
  final Map<String, int> _vocab;
  final Map<int, String> _idToPiece;
  final Map<String, String> _titleOnlyMap;
  final int _maxPieceLength;
  final int _unkTokenId;
  final int _eosTokenId;
  final int _padTokenId;

  _SentencePieceUnigramTokenizer._({
    required Map<String, double> pieceScores,
    required Map<String, int> vocab,
    required Map<int, String> idToPiece,
    required Map<String, String> titleOnlyMap,
    required int maxPieceLength,
    required int unkTokenId,
    required int eosTokenId,
    required int padTokenId,
  })  : _pieceScores = pieceScores,
        _vocab = vocab,
        _idToPiece = idToPiece,
        _titleOnlyMap = titleOnlyMap,
        _maxPieceLength = maxPieceLength,
        _unkTokenId = unkTokenId,
        _eosTokenId = eosTokenId,
        _padTokenId = padTokenId;

  factory _SentencePieceUnigramTokenizer.fromSpmBytes({
    required Uint8List spmBytes,
    required Map<String, int> vocab,
    required Map<int, String> idToPiece,
    required int unkTokenId,
    required int eosTokenId,
    required int padTokenId,
    String sourceLang = 'ig',
  }) {
    final pieceScores = <String, double>{};
    int maxLen = 1;

    for (final field in _iterProtoFields(spmBytes, 0, spmBytes.length)) {
      // ModelProto.pieces = field 1 (length-delimited submessage)
      if (field.fieldNumber == 1 && field.wireType == 2) {
        String? piece;
        double score = 0.0;
        int type = 1; // NORMAL

        for (final sub
            in _iterProtoFields(spmBytes, field.dataStart, field.dataEnd)) {
          if (sub.fieldNumber == 1 && sub.wireType == 2) {
            piece = utf8.decode(
              spmBytes.sublist(sub.dataStart, sub.dataEnd),
              allowMalformed: true,
            );
          } else if (sub.fieldNumber == 2 && sub.wireType == 5) {
            final bd = ByteData.sublistView(
              spmBytes,
              sub.dataStart,
              sub.dataEnd,
            );
            score = bd.getFloat32(0, Endian.little);
          } else if (sub.fieldNumber == 3 && sub.wireType == 0) {
            type = sub.varintValue;
          }
        }

        // Keep NORMAL (1), USER_DEFINED (4), UNUSED (5) pieces present in vocab.
        if (piece != null &&
            piece.isNotEmpty &&
            type != 2 &&
            type != 3 &&
            vocab.containsKey(piece)) {
          pieceScores[piece] = score;
          if (piece.length > maxLen) {
            maxLen = piece.length;
          }
        }
      }
    }

    // Build vocabulary-guided truecasing map directly from `source.spm`:
    // any word >= 3 chars that exists in `source.spm` ONLY in TitleCase
    // (e.g. `▁Niger`, `▁Delta`, `▁Septemba`, `▁Kedu`, `▁Kedụ`, `▁Naịjirịa`)
    // and NOT in lowercase is mapped `lowercase -> TitleCase`.
    final titleOnlyMap = <String, String>{};
    for (final piece in pieceScores.keys) {
      if (!piece.startsWith(_spSpace) || piece.length < 4) continue;
      final word = piece.substring(1);
      final first = word[0];
      final rest = word.substring(1);
      if (first == first.toUpperCase() &&
          first != first.toLowerCase() &&
          rest == rest.toLowerCase()) {
        final lower = word.toLowerCase();
        if (!pieceScores.containsKey('$_spSpace$lower')) {
          titleOnlyMap[lower] = word;
        }
      }
    }
    // Always preserve canonical proper-noun casing for Igbo language/identity.
    titleOnlyMap['igbo'] = 'Igbo';
    if (sourceLang == 'en') {
      titleOnlyMap['i'] = 'I';
    }

    debugPrint(
      'SentencePiece truecaser indexed ${titleOnlyMap.length} TitleCase-only source words.',
    );

    return _SentencePieceUnigramTokenizer._(
      pieceScores: pieceScores,
      vocab: vocab,
      idToPiece: idToPiece,
      titleOnlyMap: titleOnlyMap,
      maxPieceLength: maxLen,
      unkTokenId: unkTokenId,
      eosTokenId: eosTokenId,
      padTokenId: padTokenId,
    );
  }

  /// Restores sentence-initial capitalization and `source.spm`-guided TitleCase
  /// for uncased ASR outputs (e.g. `ndị niger delta ... septemba` ->
  /// `Ndị Niger Delta ... Septemba`) so SentencePiece avoids subword
  /// fragmentation of proper nouns, months, and cased Igbo tokens.
  String truecase(String text) {
    final trimmed = text.trim();
    if (trimmed.isEmpty) return trimmed;

    final wordPattern = RegExp(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+");
    bool atSentenceStart = true;
    final buffer = StringBuffer();
    int cursor = 0;

    for (final match in wordPattern.allMatches(trimmed)) {
      if (match.start > cursor) {
        final gap = trimmed.substring(cursor, match.start);
        buffer.write(gap);
        if (RegExp(r'[.!?]').hasMatch(gap)) {
          atSentenceStart = true;
        }
      }

      final word = match.group(0)!;
      final isAllLower = word == word.toLowerCase();
      String outWord = word;

      if (isAllLower) {
        final mapped = _titleOnlyMap[word];
        if (mapped != null) {
          outWord = mapped;
        } else if (atSentenceStart) {
          outWord = '${word[0].toUpperCase()}${word.substring(1)}';
        }
      }

      buffer.write(outWord);
      atSentenceStart = false;
      cursor = match.end;
    }

    if (cursor < trimmed.length) {
      buffer.write(trimmed.substring(cursor));
    }

    return buffer.toString();
  }

  /// Encodes text into MarianMT token IDs (SentencePiece Unigram Viterbi + `</s>`).
  List<int> encode(String text) {
    final normalized = text.trim().replaceAll(RegExp(r'\s+'), ' ');
    if (normalized.isEmpty) return const [];

    final prefixed = '$_spSpace${normalized.replaceAll(' ', _spSpace)}';
    final n = prefixed.length;

    // Viterbi DP over UTF-16 code units (handling surrogate pairs safely).
    final bestScore = List<double>.filled(n + 1, double.negativeInfinity);
    final backPtr = List<int>.filled(n + 1, -1);
    final isUnkStep = List<bool>.filled(n + 1, false);
    bestScore[0] = 0.0;

    // Unknown single-char penalty lower than real SentencePiece log-probs.
    const double unkPenalty = -100.0;

    for (int i = 0; i < n; i++) {
      if (bestScore[i] == double.negativeInfinity) continue;

      final maxEnd = (i + _maxPieceLength < n) ? i + _maxPieceLength : n;
      bool matchedAny = false;

      for (int end = i + 1; end <= maxEnd; end++) {
        final sub = prefixed.substring(i, end);
        final score = _pieceScores[sub];
        if (score != null) {
          matchedAny = true;
          final candidate = bestScore[i] + score;
          if (candidate > bestScore[end]) {
            bestScore[end] = candidate;
            backPtr[end] = i;
            isUnkStep[end] = false;
          }
        }
      }

      if (!matchedAny) {
        // Advance by one Unicode scalar value (handle surrogate pair if present).
        final unit = prefixed.codeUnitAt(i);
        final step = (unit >= 0xD800 && unit <= 0xDBFF && i + 1 < n) ? 2 : 1;
        final end = i + step;
        final candidate = bestScore[i] + unkPenalty;
        if (candidate > bestScore[end]) {
          bestScore[end] = candidate;
          backPtr[end] = i;
          isUnkStep[end] = true;
        }
      }
    }

    // Backtrack segments.
    final pieces = <String>[];
    final pieceIsUnk = <bool>[];
    int pos = n;
    while (pos > 0) {
      final prev = backPtr[pos];
      if (prev < 0) break;
      pieces.add(prefixed.substring(prev, pos));
      pieceIsUnk.add(isUnkStep[pos]);
      pos = prev;
    }

    final ids = <int>[];
    for (int idx = pieces.length - 1; idx >= 0; idx--) {
      if (pieceIsUnk[idx]) {
        // Collapse consecutive <unk> characters into a single <unk> token.
        if (ids.isEmpty || ids.last != _unkTokenId) {
          ids.add(_unkTokenId);
        }
      } else {
        ids.add(_vocab[pieces[idx]] ?? _unkTokenId);
      }
    }

    ids.add(_eosTokenId);
    return ids;
  }

  /// Decodes generated token IDs back into clean English text.
  String decode(List<int> tokenIds) {
    final buffer = StringBuffer();
    for (final id in tokenIds) {
      if (id == _eosTokenId || id == _padTokenId) continue;
      final piece = _idToPiece[id];
      if (piece == null || piece == '</s>' || piece == '<s>' || piece == '<pad>') {
        continue;
      }
      buffer.write(piece);
    }
    return buffer
        .toString()
        .replaceAll(_spSpace, ' ')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();
  }
}

class _ProtoField {
  final int fieldNumber;
  final int wireType;
  final int varintValue;
  final int dataStart;
  final int dataEnd;

  const _ProtoField({
    required this.fieldNumber,
    required this.wireType,
    this.varintValue = 0,
    this.dataStart = 0,
    this.dataEnd = 0,
  });
}

Iterable<_ProtoField> _iterProtoFields(
  Uint8List buf,
  int start,
  int end,
) sync* {
  int i = start;
  while (i < end) {
    final (tag, nextI) = _readVarint(buf, i);
    i = nextI;
    final fieldNumber = tag >> 3;
    final wireType = tag & 0x07;

    if (wireType == 0) {
      final (val, afterVal) = _readVarint(buf, i);
      i = afterVal;
      yield _ProtoField(
        fieldNumber: fieldNumber,
        wireType: wireType,
        varintValue: val,
      );
    } else if (wireType == 1) {
      yield _ProtoField(
        fieldNumber: fieldNumber,
        wireType: wireType,
        dataStart: i,
        dataEnd: i + 8,
      );
      i += 8;
    } else if (wireType == 2) {
      final (len, afterLen) = _readVarint(buf, i);
      i = afterLen;
      yield _ProtoField(
        fieldNumber: fieldNumber,
        wireType: wireType,
        dataStart: i,
        dataEnd: i + len,
      );
      i += len;
    } else if (wireType == 5) {
      yield _ProtoField(
        fieldNumber: fieldNumber,
        wireType: wireType,
        dataStart: i,
        dataEnd: i + 4,
      );
      i += 4;
    } else {
      break;
    }
  }
}

(int, int) _readVarint(Uint8List buf, int offset) {
  int result = 0;
  int shift = 0;
  int i = offset;
  while (i < buf.length) {
    final b = buf[i++];
    result |= (b & 0x7f) << shift;
    if ((b & 0x80) == 0) {
      return (result, i);
    }
    shift += 7;
  }
  return (result, i);
}
