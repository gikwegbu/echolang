import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

/// Offline Igbo → English MarianMT translator powered by `flutter_onnxruntime`
/// with a pure-Dart SentencePiece Unigram tokenizer (`source.spm` + `vocab.json`).
class IgboTranslationService {
  final OnnxRuntime _ort = OnnxRuntime();

  OrtSession? _encoderSession;
  OrtSession? _decoderSession;
  _SentencePieceUnigramTokenizer? _tokenizer;

  int _decoderStartTokenId = 56126;
  int _eosTokenId = 0;
  int _padTokenId = 56126;
  int _unkTokenId = 1;
  int _vocabSize = 56127;
  final Set<int> _badWordIds = <int>{56126};

  bool get isReady =>
      _encoderSession != null && _decoderSession != null && _tokenizer != null;

  /// Loads tokenizer metadata, SentencePiece model, and ONNX encoder/decoder
  /// sessions from Flutter assets under [modelBasePath].
  Future<void> init({
    String modelBasePath = 'assets/models/onnx_model_ig_en',
  }) async {
    final base = modelBasePath.endsWith('/')
        ? modelBasePath.substring(0, modelBasePath.length - 1)
        : modelBasePath;

    // 1. Load generation_config.json for special token IDs & bad_words_ids.
    final genConfigStr =
        await rootBundle.loadString('$base/generation_config.json');
    final genConfig = jsonDecode(genConfigStr) as Map<String, dynamic>;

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
    );

    // 3. Create ONNX encoder & decoder sessions from assets.
    _encoderSession =
        await _ort.createSessionFromAsset('$base/encoder_model.onnx');
    _decoderSession =
        await _ort.createSessionFromAsset('$base/decoder_model.onnx');

    debugPrint(
      '✅ IgboTranslationService initialized '
      '(vocab=$_vocabSize, start=$_decoderStartTokenId, '
      'eos=$_eosTokenId, badWords=$_badWordIds)',
    );
  }

  /// Translates [igboText] into English using greedy decoding with
  /// `bad_words_ids` masking (preventing MarianMT `<pad>` collapse).
  Future<String> translate(
    String igboText, {
    int maxNewTokens = 128,
  }) async {
    final encoder = _encoderSession;
    final decoder = _decoderSession;
    final tokenizer = _tokenizer;
    if (encoder == null || decoder == null || tokenizer == null) {
      throw StateError('IgboTranslationService is not initialized.');
    }

    final inputIds = tokenizer.encode(igboText);
    if (inputIds.isEmpty) return '';

    debugPrint('ONNX input token IDs (${inputIds.length}): $inputIds');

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
      encoderOutputs = await encoder.run({
        'input_ids': inputIdsTensor,
        'attention_mask': attentionMaskTensor,
      });

      final encoderHiddenStates = encoderOutputs['last_hidden_state'];
      if (encoderHiddenStates == null) {
        throw StateError('Encoder output "last_hidden_state" was null.');
      }

      final generatedIds = <int>[_decoderStartTokenId];
      int repeatCount = 0;

      for (int step = 0; step < maxNewTokens; step++) {
        final decoderInputIdsTensor = await OrtValue.fromList(
          Int64List.fromList(generatedIds),
          [1, generatedIds.length],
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
          final lastStepOffset = (generatedIds.length - 1) * _vocabSize;
          if (lastStepOffset + _vocabSize > flatLogits.length) {
            throw StateError(
              'Unexpected logits length: ${flatLogits.length} '
              '(expected at least ${lastStepOffset + _vocabSize})',
            );
          }

          // Argmax over the last decoder timestep while masking bad_words_ids.
          int bestTokenId = _eosTokenId;
          double bestScore = double.negativeInfinity;
          for (int i = 0; i < _vocabSize; i++) {
            if (_badWordIds.contains(i)) continue;
            final score = (flatLogits[lastStepOffset + i] as num).toDouble();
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
        } finally {
          await decoderInputIdsTensor.dispose();
          if (decoderOutputs != null) {
            for (final tensor in decoderOutputs.values) {
              await tensor?.dispose();
            }
          }
        }
      }

      // Skip initial decoder_start_token_id when decoding to text.
      final outputTokenIds = generatedIds.sublist(1);
      debugPrint('ONNX output token IDs (${outputTokenIds.length}): $outputTokenIds');
      return tokenizer.decode(outputTokenIds);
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

  Future<void> dispose() async {
    await _encoderSession?.close();
    await _decoderSession?.close();
    _encoderSession = null;
    _decoderSession = null;
  }
}

/// Pure-Dart SentencePiece Unigram tokenizer reading `source.spm` protobuf
/// piece scores and mapping segmented pieces to MarianMT `vocab.json` IDs.
class _SentencePieceUnigramTokenizer {
  static const String _spSpace = '\u2581'; // '▁'

  final Map<String, double> _pieceScores;
  final Map<String, int> _vocab;
  final Map<int, String> _idToPiece;
  final int _maxPieceLength;
  final int _unkTokenId;
  final int _eosTokenId;
  final int _padTokenId;

  _SentencePieceUnigramTokenizer._({
    required Map<String, double> pieceScores,
    required Map<String, int> vocab,
    required Map<int, String> idToPiece,
    required int maxPieceLength,
    required int unkTokenId,
    required int eosTokenId,
    required int padTokenId,
  })  : _pieceScores = pieceScores,
        _vocab = vocab,
        _idToPiece = idToPiece,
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

    return _SentencePieceUnigramTokenizer._(
      pieceScores: pieceScores,
      vocab: vocab,
      idToPiece: idToPiece,
      maxPieceLength: maxLen,
      unkTokenId: unkTokenId,
      eosTokenId: eosTokenId,
      padTokenId: padTokenId,
    );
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
