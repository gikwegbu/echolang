import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:just_audio/just_audio.dart';
import 'package:path_provider/path_provider.dart';
import 'package:whisper_ggml/whisper_ggml.dart';

import 'igbo_translation_service.dart';

/// Phase B2 on-device cross-platform mobile systems benchmark runner.
///
/// Designed for Release/Profile builds on physical iOS and Android devices to
/// populate Table 4 (cold-start model load, STT latency & RTF, NMT Greedy vs.
/// Beam ×3 latency & tok/s, End-to-End cascaded latency, and RSS memory).
class MobileBenchmarkScreen extends StatefulWidget {
  final WhisperController whisperController;
  final WhisperModel whisperModel;
  final String whisperAssetPath;
  final IgboTranslationService translationService;
  final String whisperLang;

  const MobileBenchmarkScreen({
    super.key,
    required this.whisperController,
    required this.whisperModel,
    required this.whisperAssetPath,
    required this.translationService,
    required this.whisperLang,
  });

  @override
  State<MobileBenchmarkScreen> createState() => _MobileBenchmarkScreenState();
}

class _MobileBenchmarkScreenState extends State<MobileBenchmarkScreen> {
  static const List<int> _audioClipIds = [1, 2, 3, 4, 5];
  static const List<String> _enProbes = [
    'Hello, how are you?',
    'Thank you very much.',
    'My name is George.',
    'Please give me water to drink.',
    'My brother, how are you doing today?',
    'Good morning, how is your family doing?',
  ];

  final TextEditingController _deviceLabelController = TextEditingController(
    text: '${Platform.operatingSystem.toUpperCase()} Physical Device',
  );

  int _passes = 4; // 4 passes × 5 clips = 20 measured utterances (+ 1 discarded warm-up)
  bool _includeBeam3 = true;
  bool _includeEnIg = true;

  bool _isRunning = false;
  bool _cancelRequested = false;
  double _progress = 0.0;
  String _currentStep = 'Ready to run on-device benchmark';
  final List<String> _logs = [];

  Map<String, dynamic>? _report;
  String? _savedJsonPath;

  String get _buildMode {
    if (kReleaseMode) return 'release';
    if (kProfileMode) return 'profile';
    return 'debug';
  }

  @override
  void dispose() {
    _deviceLabelController.dispose();
    super.dispose();
  }

  void _log(String msg) {
    debugPrint('[PhaseB2] $msg');
    if (!mounted) return;
    setState(() {
      _logs.add(msg);
    });
  }

  double _bytesToMb(int bytes) =>
      double.parse((bytes / (1024 * 1024)).toStringAsFixed(2));

  Map<String, double> _summarize(List<double> values) {
    if (values.isEmpty) {
      return {'mean': 0, 'sd': 0, 'p50': 0, 'p95': 0, 'min': 0, 'max': 0};
    }
    final sorted = List<double>.from(values)..sort();
    final n = sorted.length;
    final mean = sorted.reduce((a, b) => a + b) / n;
    final variance = n > 1
        ? sorted.map((v) => math.pow(v - mean, 2)).reduce((a, b) => a + b) /
            (n - 1)
        : 0.0;
    final sd = math.sqrt(variance);
    double pct(double p) {
      final pos = (p / 100.0) * (n - 1);
      final lo = pos.floor();
      final hi = pos.ceil();
      if (lo == hi) return sorted[lo];
      return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
    }

    double r(double v) => double.parse(v.toStringAsFixed(3));
    return {
      'mean': r(mean),
      'sd': r(sd),
      'p50': r(pct(50)),
      'p95': r(pct(95)),
      'min': r(sorted.first),
      'max': r(sorted.last),
    };
  }

  Future<Map<int, ({String path, double durationSec})>>
      _prepareAudioClips() async {
    final tmpDir = await getTemporaryDirectory();
    final probePlayer = AudioPlayer();
    final clips = <int, ({String path, double durationSec})>{};
    try {
      for (final id in _audioClipIds) {
        final asset = await rootBundle.load('assets/igbo_audio/$id.mp3');
        final filePath = '${tmpDir.path}/bench_clip_$id.mp3';
        await File(filePath).writeAsBytes(
          asset.buffer.asUint8List(asset.offsetInBytes, asset.lengthInBytes),
          flush: true,
        );
        final dur = await probePlayer.setFilePath(filePath);
        final durSec = (dur?.inMilliseconds ?? 3000) / 1000.0;
        clips[id] = (path: filePath, durationSec: durSec);
      }
    } finally {
      await probePlayer.dispose();
    }
    return clips;
  }

  String _cleanTranscript(String raw) =>
      raw.trim().replaceFirst(RegExp(r'^[\s.,;:!?-]+'), '').trim();

  Future<void> _runBenchmark() async {
    if (_isRunning) return;
    FocusScope.of(context).unfocus();

    setState(() {
      _isRunning = true;
      _cancelRequested = false;
      _progress = 0.0;
      _currentStep = 'Preparing audio clips & baseline telemetry...';
      _logs.clear();
      _report = null;
      _savedJsonPath = null;
    });

    final startRssBytes = ProcessInfo.currentRss;
    final baselineMaxRssBytes = ProcessInfo.maxRss;

    final totalAudioSteps = _passes * _audioClipIds.length;
    final totalEnSteps = _includeEnIg ? _enProbes.length : 0;
    final totalSteps = 3 + totalAudioSteps + totalEnSteps;
    int completedSteps = 0;

    void advance(String label) {
      completedSteps++;
      if (!mounted) return;
      setState(() {
        _currentStep = label;
        _progress = (completedSteps / totalSteps).clamp(0.0, 1.0);
      });
    }

    try {
      _log(
        'Starting Phase B2 benchmark | mode=$_buildMode | '
        'os=${Platform.operatingSystem} (${Platform.operatingSystemVersion}) | '
        'cores=${Platform.numberOfProcessors} | '
        'startRSS=${_bytesToMb(startRssBytes)} MB',
      );

      // 1. Prepare audio clips & measure exact durations
      final clips = await _prepareAudioClips();
      for (final entry in clips.entries) {
        _log(
          'Clip ${entry.key}.mp3 ready (${entry.value.durationSec.toStringAsFixed(2)}s)',
        );
      }
      advance('Measuring cold-start Whisper + ONNX ig→en load...');

      // 2. Measure Whisper model presence & cold-start ONNX ig->en session load
      final whisperPath =
          await widget.whisperController.getPath(widget.whisperModel);
      final whisperFile = File(whisperPath);
      final whisperSw = Stopwatch()..start();
      if (!whisperFile.existsSync()) {
        final bytes = await rootBundle.load(widget.whisperAssetPath);
        await whisperFile.writeAsBytes(
          bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes),
          flush: true,
        );
      }
      whisperSw.stop();
      final whisperSizeBytes = whisperFile.lengthSync();

      await widget.translationService.init(
        modelBasePath: 'assets/models/onnx_model_ig_en',
        forceReload: true,
      );
      final igEnInitMs = widget.translationService.lastInitMs;
      final igEnModelBytes = widget.translationService.lastModelBytes;
      _log(
        'Cold load: Whisper=${_bytesToMb(whisperSizeBytes)} MB (${whisperSw.elapsedMilliseconds}ms check), '
        'ONNX ig→en=${_bytesToMb(igEnModelBytes)} MB (${igEnInitMs}ms)',
      );
      advance('Running discarded warm-up utterance...');

      // 3. Discarded warm-up run (standard mobile profiling rigor)
      final warmupClip = clips[_audioClipIds.first]!;
      final warmupStt = await widget.whisperController.transcribe(
        model: widget.whisperModel,
        audioPath: warmupClip.path,
        lang: widget.whisperLang,
      );
      final warmupTxt = _cleanTranscript(warmupStt?.transcription.text ?? '');
      if (warmupTxt.isNotEmpty) {
        await widget.translationService.translateWithMetrics(
          warmupTxt,
          numBeams: 1,
        );
      }
      _log('Warm-up discarded cleanly (transcript="$warmupTxt").');
      advance('Running measured Igbo Speech → English passes...');

      // 4. Measured passes over bundled Igbo audio clips (STT + NMT Greedy & Beam ×3)
      final sttLatMs = <double>[];
      final sttRtf = <double>[];
      final nmtIgEnGreedyMs = <double>[];
      final nmtIgEnGreedyTps = <double>[];
      final nmtIgEnBeam3Ms = <double>[];
      final nmtIgEnBeam3Tps = <double>[];
      final truecaseUsList = <double>[];
      final e2eGreedyMs = <double>[];
      final e2eBeam3Ms = <double>[];
      final utteranceRecords = <Map<String, dynamic>>[];

      for (int pass = 1; pass <= _passes; pass++) {
        for (final id in _audioClipIds) {
          if (_cancelRequested) break;
          final clip = clips[id]!;
          final sttSw = Stopwatch()..start();
          final res = await widget.whisperController.transcribe(
            model: widget.whisperModel,
            audioPath: clip.path,
            lang: widget.whisperLang,
          );
          sttSw.stop();

          final transcript = _cleanTranscript(res?.transcription.text ?? '');
          final sttMs = sttSw.elapsedMilliseconds.toDouble();
          final rtf = sttMs / (clip.durationSec * 1000.0);
          sttLatMs.add(sttMs);
          sttRtf.add(rtf);

          TranslationResult? gRes;
          TranslationResult? b3Res;
          if (transcript.isNotEmpty) {
            gRes = await widget.translationService.translateWithMetrics(
              transcript,
              numBeams: 1,
            );
            nmtIgEnGreedyMs.add(gRes.totalMs.toDouble());
            if (gRes.tokensPerSec > 0) nmtIgEnGreedyTps.add(gRes.tokensPerSec);
            truecaseUsList.add(gRes.truecaseUs.toDouble());
            e2eGreedyMs.add(sttMs + gRes.totalMs);

            if (_includeBeam3) {
              b3Res = await widget.translationService.translateWithMetrics(
                transcript,
                numBeams: 3,
              );
              nmtIgEnBeam3Ms.add(b3Res.totalMs.toDouble());
              if (b3Res.tokensPerSec > 0) {
                nmtIgEnBeam3Tps.add(b3Res.tokensPerSec);
              }
              e2eBeam3Ms.add(sttMs + b3Res.totalMs);
            }
          }

          utteranceRecords.add({
            'pass': pass,
            'clip_id': id,
            'audio_duration_s': double.parse(clip.durationSec.toStringAsFixed(2)),
            'stt_ms': sttMs.round(),
            'rtf': double.parse(rtf.toStringAsFixed(3)),
            'transcript': transcript,
            'nmt_greedy': gRes?.toJson(),
            if (_includeBeam3) 'nmt_beam3': b3Res?.toJson(),
            'e2e_greedy_ms': gRes != null ? (sttMs + gRes.totalMs).round() : null,
            if (_includeBeam3)
              'e2e_beam3_ms': b3Res != null ? (sttMs + b3Res.totalMs).round() : null,
          });

          _log(
            'Pass $pass Clip $id (${clip.durationSec.toStringAsFixed(1)}s): '
            'STT=${sttMs.round()}ms (RTF=${rtf.toStringAsFixed(2)}), '
            'NMT(B1)=${gRes?.totalMs ?? 0}ms (${gRes?.tokensPerSec.toStringAsFixed(1) ?? "0"} tok/s)'
            '${b3Res != null ? ", NMT(B3)=${b3Res.totalMs}ms (${b3Res.tokensPerSec.toStringAsFixed(1)} tok/s)" : ""}',
          );
          advance('Pass $pass/$_passes — Clip $id complete');
        }
        if (_cancelRequested) break;
      }

      // 5. Optional English -> Igbo session load & 6-sentence probe benchmark
      int? enIgInitMs;
      int? enIgModelBytes;
      final nmtEnIgGreedyMs = <double>[];
      final nmtEnIgGreedyTps = <double>[];
      final enIgRecords = <Map<String, dynamic>>[];

      if (_includeEnIg && !_cancelRequested) {
        _log('Switching ONNX session to English → Igbo...');
        await widget.translationService.init(
          modelBasePath: 'assets/models/onnx_model_en_ig',
          forceReload: true,
        );
        enIgInitMs = widget.translationService.lastInitMs;
        enIgModelBytes = widget.translationService.lastModelBytes;
        _log(
          'Cold load: ONNX en→ig=${_bytesToMb(enIgModelBytes)} MB (${enIgInitMs}ms)',
        );
        // Discarded warm-up on EN->IG
        await widget.translationService.translateWithMetrics(
          _enProbes.first,
          numBeams: 1,
        );

        for (int i = 0; i < _enProbes.length; i++) {
          if (_cancelRequested) break;
          final probe = _enProbes[i];
          final r = await widget.translationService.translateWithMetrics(
            probe,
            numBeams: 1,
          );
          nmtEnIgGreedyMs.add(r.totalMs.toDouble());
          if (r.tokensPerSec > 0) nmtEnIgGreedyTps.add(r.tokensPerSec);
          enIgRecords.add({'source_en': probe, 'nmt_greedy': r.toJson()});
          _log(
            'EN→IG #${i + 1}: ${r.totalMs}ms (${r.tokensPerSec.toStringAsFixed(1)} tok/s) -> "${r.text}"',
          );
          advance('EN→IG probe ${i + 1}/${_enProbes.length}');
        }

        // Restore ig_en session so home screen stays ready in default direction
        await widget.translationService.init(
          modelBasePath: 'assets/models/onnx_model_ig_en',
        );
      }

      final endRssBytes = ProcessInfo.currentRss;
      final peakRssBytes = ProcessInfo.maxRss;

      final totalModelBytes =
          whisperSizeBytes + igEnModelBytes + (enIgModelBytes ?? 0);

      final report = <String, dynamic>{
        'benchmark_version': 'phase_b2_v1',
        'timestamp_utc': DateTime.now().toUtc().toIso8601String(),
        'cancelled': _cancelRequested,
        'device': {
          'label': _deviceLabelController.text.trim(),
          'os': Platform.operatingSystem,
          'os_version': Platform.operatingSystemVersion,
          'cpu_cores': Platform.numberOfProcessors,
          'build_mode': _buildMode,
        },
        'protocol': {
          'warmup_discarded': true,
          'passes': _passes,
          'clips_per_pass': _audioClipIds.length,
          'measured_utterances': utteranceRecords.length,
          'include_beam3': _includeBeam3,
          'include_en_ig': _includeEnIg,
          'whisper_lang': widget.whisperLang,
        },
        'model_footprint_mb': {
          'whisper_q5_1': _bytesToMb(whisperSizeBytes),
          'onnx_ig_en': _bytesToMb(igEnModelBytes),
          if (enIgModelBytes != null) 'onnx_en_ig': _bytesToMb(enIgModelBytes),
          'total_measured_models': _bytesToMb(totalModelBytes),
        },
        'cold_start_ms': {
          'whisper_file_check_ms': whisperSw.elapsedMilliseconds,
          'onnx_ig_en_load_ms': igEnInitMs,
          if (enIgInitMs != null) 'onnx_en_ig_load_ms': enIgInitMs,
        },
        'memory_rss_mb': {
          'start_rss_mb': _bytesToMb(startRssBytes),
          'baseline_max_rss_mb': _bytesToMb(baselineMaxRssBytes),
          'end_rss_mb': _bytesToMb(endRssBytes),
          'peak_rss_mb': _bytesToMb(peakRssBytes),
        },
        'summary': {
          'stt_latency_ms': _summarize(sttLatMs),
          'stt_rtf': _summarize(sttRtf),
          'truecase_us': _summarize(truecaseUsList),
          'nmt_ig_en_greedy_ms': _summarize(nmtIgEnGreedyMs),
          'nmt_ig_en_greedy_tps': _summarize(nmtIgEnGreedyTps),
          'e2e_ig_en_greedy_ms': _summarize(e2eGreedyMs),
          if (_includeBeam3) ...{
            'nmt_ig_en_beam3_ms': _summarize(nmtIgEnBeam3Ms),
            'nmt_ig_en_beam3_tps': _summarize(nmtIgEnBeam3Tps),
            'e2e_ig_en_beam3_ms': _summarize(e2eBeam3Ms),
          },
          if (_includeEnIg) ...{
            'nmt_en_ig_greedy_ms': _summarize(nmtEnIgGreedyMs),
            'nmt_en_ig_greedy_tps': _summarize(nmtEnIgGreedyTps),
          },
        },
        'utterances': utteranceRecords,
        if (_includeEnIg) 'en_ig_probes': enIgRecords,
      };

      // Persist JSON report to app documents directory
      final docsDir = await getApplicationDocumentsDirectory();
      final ts = DateTime.now().millisecondsSinceEpoch;
      final outPath =
          '${docsDir.path}/echolang_mobile_bench_${Platform.operatingSystem}_$ts.json';
      await File(outPath).writeAsString(
        const JsonEncoder.withIndent('  ').convert(report),
        flush: true,
      );

      _log('✅ Saved benchmark JSON -> $outPath');
      if (mounted) {
        setState(() {
          _report = report;
          _savedJsonPath = outPath;
          _currentStep = _cancelRequested
              ? 'Benchmark stopped early (partial results saved)'
              : 'Benchmark completed (${utteranceRecords.length} measured utterances)';
          _progress = 1.0;
        });
      }
    } catch (e, st) {
      _log('❌ Benchmark failed: $e\n$st');
      if (mounted) {
        setState(() {
          _currentStep = 'Error: $e';
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isRunning = false;
        });
      }
    }
  }

  String _formatMarkdownTable(Map<String, dynamic> r) {
    final dev = r['device'] as Map<String, dynamic>;
    final foot = r['model_footprint_mb'] as Map<String, dynamic>;
    final cold = r['cold_start_ms'] as Map<String, dynamic>;
    final mem = r['memory_rss_mb'] as Map<String, dynamic>;
    final sum = r['summary'] as Map<String, dynamic>;

    String fmtStat(Map<String, dynamic> s, {int dec = 1, String unit = ''}) {
      final mean = (s['mean'] as num).toStringAsFixed(dec);
      final sd = (s['sd'] as num).toStringAsFixed(dec);
      final p95 = (s['p95'] as num).toStringAsFixed(dec);
      return '$mean ± $sd$unit (p95: $p95$unit)';
    }

    final lines = <String>[
      '### On-Device Systems Benchmark — ${dev['label']} (${dev['os']} / `${dev['build_mode']}`)',
      '',
      '| Metric | Measured Value |',
      '| :--- | :--- |',
      '| **Device / OS / Cores** | ${dev['label']} / ${dev['os']} (${dev['cpu_cores']} cores) |',
      '| **Build Mode** | `${dev['build_mode']}` |',
      '| **Measured Utterances** | ${r['protocol']['measured_utterances']} (+1 warm-up discarded) |',
      '| **Model Footprint (Disk)** | Whisper `Q5_1`: ${foot['whisper_q5_1']} MB · ONNX `ig→en`: ${foot['onnx_ig_en']} MB${foot['onnx_en_ig'] != null ? " · ONNX `en→ig`: ${foot['onnx_en_ig']} MB" : ""} |',
      '| **ONNX Session Cold Load (`ig→en`)** | ${cold['onnx_ig_en_load_ms']} ms |',
      if (cold['onnx_en_ig_load_ms'] != null)
        '| **ONNX Session Cold Load (`en→ig`)** | ${cold['onnx_en_ig_load_ms']} ms |',
      '| **Whisper STT Latency** | ${fmtStat(sum['stt_latency_ms'], dec: 0, unit: ' ms')} |',
      '| **Whisper Real-Time Factor (RTF)** | ${fmtStat(sum['stt_rtf'], dec: 3)} |',
      '| **Truecaser Bridge Latency** | ${fmtStat(sum['truecase_us'], dec: 0, unit: ' µs')} |',
      '| **NMT `ig→en` Greedy (`Beam ×1`)** | ${fmtStat(sum['nmt_ig_en_greedy_ms'], dec: 0, unit: ' ms')} · ${fmtStat(sum['nmt_ig_en_greedy_tps'], dec: 1, unit: ' tok/s')} |',
      '| **End-to-End Cascaded (`Beam ×1`)** | ${fmtStat(sum['e2e_ig_en_greedy_ms'], dec: 0, unit: ' ms')} |',
      if (sum['nmt_ig_en_beam3_ms'] != null)
        '| **NMT `ig→en` Beam Search (`Beam ×3`)** | ${fmtStat(sum['nmt_ig_en_beam3_ms'], dec: 0, unit: ' ms')} · ${fmtStat(sum['nmt_ig_en_beam3_tps'], dec: 1, unit: ' tok/s')} |',
      if (sum['e2e_ig_en_beam3_ms'] != null)
        '| **End-to-End Cascaded (`Beam ×3`)** | ${fmtStat(sum['e2e_ig_en_beam3_ms'], dec: 0, unit: ' ms')} |',
      if (sum['nmt_en_ig_greedy_ms'] != null)
        '| **NMT `en→ig` Greedy (`Beam ×1`)** | ${fmtStat(sum['nmt_en_ig_greedy_ms'], dec: 0, unit: ' ms')} · ${fmtStat(sum['nmt_en_ig_greedy_tps'], dec: 1, unit: ' tok/s')} |',
      '| **Process Memory (Start → Peak RSS)** | ${mem['start_rss_mb']} MB → **${mem['peak_rss_mb']} MB** |',
    ];
    return lines.join('\n');
  }

  void _copyToClipboard(String text, String label) {
    Clipboard.setData(ClipboardData(text: text));
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('$label copied to clipboard'),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final colorScheme = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;
    const isPublicationBuild = kReleaseMode || kProfileMode;

    return Scaffold(
      appBar: AppBar(
        backgroundColor: colorScheme.inversePrimary,
        title: const Text('Phase B2: Systems Benchmark'),
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Build mode warning / confirmation banner
              Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: isPublicationBuild
                      ? Colors.green.withValues(alpha: 0.12)
                      : Colors.orange.withValues(alpha: 0.16),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(
                    color: isPublicationBuild ? Colors.green : Colors.orange,
                  ),
                ),
                child: Row(
                  children: [
                    const Icon(
                      isPublicationBuild
                          ? Icons.verified
                          : Icons.warning_amber_rounded,
                      color: isPublicationBuild ? Colors.green : Colors.orange,
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        isPublicationBuild
                            ? 'Build mode: ${_buildMode.toUpperCase()} (${Platform.operatingSystem}, ${Platform.numberOfProcessors} cores) — Valid for Table 4 publication profiling.'
                            : 'Build mode: DEBUG — Fine for smoke testing, but run `flutter run --release` on a physical iPhone/Android for publication Table 4 numbers.',
                        style: textTheme.bodySmall,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 14),

              // Config card
              Card(
                elevation: 0,
                color: colorScheme.surfaceContainerLow,
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(14),
                  side: BorderSide(color: colorScheme.outlineVariant),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      TextField(
                        controller: _deviceLabelController,
                        enabled: !_isRunning,
                        decoration: const InputDecoration(
                          labelText: 'Device Label (for Table 4 export)',
                          hintText: 'e.g. iPhone 15 Pro (A17 Pro, iOS 18)',
                          border: OutlineInputBorder(),
                          isDense: true,
                        ),
                      ),
                      const SizedBox(height: 12),
                      Text(
                        'Passes (×5 Igbo clips):',
                        style: textTheme.bodyMedium,
                      ),
                      const SizedBox(height: 6),
                      SegmentedButton<int>(
                        segments: const [
                          ButtonSegment(value: 1, label: Text('1 (5)')),
                          ButtonSegment(value: 2, label: Text('2 (10)')),
                          ButtonSegment(value: 4, label: Text('4 (20)')),
                        ],
                        selected: {_passes},
                        onSelectionChanged: _isRunning
                            ? null
                            : (s) => setState(() => _passes = s.first),
                      ),
                      const SizedBox(height: 8),
                      Wrap(
                        spacing: 8,
                        children: [
                          FilterChip(
                            label: const Text('Compare Beam ×3 (Ablation 3)'),
                            selected: _includeBeam3,
                            onSelected: _isRunning
                                ? null
                                : (v) => setState(() => _includeBeam3 = v),
                          ),
                          FilterChip(
                            label: const Text('Benchmark EN → IG'),
                            selected: _includeEnIg,
                            onSelected: _isRunning
                                ? null
                                : (v) => setState(() => _includeEnIg = v),
                          ),
                        ],
                      ),
                      const SizedBox(height: 12),
                      Row(
                        children: [
                          Expanded(
                            child: FilledButton.icon(
                              onPressed: _isRunning ? null : _runBenchmark,
                              icon: const Icon(Icons.play_arrow),
                              label: Text(
                                _isRunning
                                    ? 'Benchmark Running...'
                                    : 'Run Benchmark (${_passes * 5} utterances)',
                              ),
                            ),
                          ),
                          if (_isRunning) ...[
                            const SizedBox(width: 8),
                            OutlinedButton(
                              onPressed: () {
                                setState(() => _cancelRequested = true);
                              },
                              child: const Text('Stop'),
                            ),
                          ],
                        ],
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 12),

              // Progress bar
              if (_isRunning || _report != null) ...[
                LinearProgressIndicator(value: _progress),
                const SizedBox(height: 6),
                Text(_currentStep, style: textTheme.bodySmall),
                const SizedBox(height: 12),
              ],

              // Summary results card + Export buttons
              if (_report != null) ...[
                _buildSummaryCard(_report!, colorScheme, textTheme),
                const SizedBox(height: 10),
                Row(
                  children: [
                    Expanded(
                      child: FilledButton.tonalIcon(
                        onPressed: () => _copyToClipboard(
                          _formatMarkdownTable(_report!),
                          'Markdown Table 4',
                        ),
                        icon: const Icon(Icons.table_chart, size: 18),
                        label: const Text('Copy Markdown'),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: FilledButton.tonalIcon(
                        onPressed: () => _copyToClipboard(
                          const JsonEncoder.withIndent('  ').convert(_report),
                          'Full Benchmark JSON',
                        ),
                        icon: const Icon(Icons.data_object, size: 18),
                        label: const Text('Copy JSON'),
                      ),
                    ),
                  ],
                ),
                if (_savedJsonPath != null) ...[
                  const SizedBox(height: 6),
                  Text(
                    'Saved locally: $_savedJsonPath',
                    style: textTheme.bodySmall?.copyWith(
                      color: colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
                const SizedBox(height: 14),
              ],

              // Live telemetry log
              if (_logs.isNotEmpty) ...[
                Text(
                  'Live Benchmark Log',
                  style: textTheme.titleSmall
                      ?.copyWith(fontWeight: FontWeight.w600),
                ),
                const SizedBox(height: 6),
                Container(
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: colorScheme.surfaceContainerHighest
                        .withValues(alpha: 0.45),
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: SelectableText(
                    _logs.join('\n'),
                    style: textTheme.bodySmall?.copyWith(
                      fontFamily: 'monospace',
                      fontSize: 11.5,
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildSummaryCard(
    Map<String, dynamic> r,
    ColorScheme colorScheme,
    TextTheme textTheme,
  ) {
    final sum = r['summary'] as Map<String, dynamic>;
    final mem = r['memory_rss_mb'] as Map<String, dynamic>;
    final cold = r['cold_start_ms'] as Map<String, dynamic>;
    final foot = r['model_footprint_mb'] as Map<String, dynamic>;

    Widget metricRow(String label, String val) => Padding(
          padding: const EdgeInsets.symmetric(vertical: 4),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Expanded(child: Text(label, style: textTheme.bodySmall)),
              const SizedBox(width: 8),
              Flexible(
                child: Text(
                  val,
                  textAlign: TextAlign.right,
                  style: textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ],
          ),
        );

    String ms(Map<String, dynamic> s) =>
        '${(s['mean'] as num).toStringAsFixed(0)} ± ${(s['sd'] as num).toStringAsFixed(0)} ms (p95 ${(s['p95'] as num).toStringAsFixed(0)})';

    return Card(
      elevation: 0,
      color: colorScheme.primaryContainer.withValues(alpha: 0.35),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              'Table 4 Summary (${r['device']['build_mode'].toString().toUpperCase()})',
              style: textTheme.titleSmall?.copyWith(
                color: colorScheme.primary,
                fontWeight: FontWeight.w700,
              ),
            ),
            const Divider(height: 14),
            metricRow(
              'Bundled Models',
              '${foot['total_measured_models']} MB (Whisper ${foot['whisper_q5_1']} + ONNX)',
            ),
            metricRow('ONNX ig→en Cold Load', '${cold['onnx_ig_en_load_ms']} ms'),
            metricRow('STT Latency', ms(sum['stt_latency_ms'])),
            metricRow(
              'STT RTF',
              '${(sum['stt_rtf']['mean'] as num).toStringAsFixed(3)} ± ${(sum['stt_rtf']['sd'] as num).toStringAsFixed(3)}',
            ),
            metricRow(
              'NMT ig→en (Beam ×1)',
              '${ms(sum['nmt_ig_en_greedy_ms'])} · ${(sum['nmt_ig_en_greedy_tps']['mean'] as num).toStringAsFixed(1)} tok/s',
            ),
            if (sum['nmt_ig_en_beam3_ms'] != null)
              metricRow(
                'NMT ig→en (Beam ×3)',
                '${ms(sum['nmt_ig_en_beam3_ms'])} · ${(sum['nmt_ig_en_beam3_tps']['mean'] as num).toStringAsFixed(1)} tok/s',
              ),
            metricRow('End-to-End (Beam ×1)', ms(sum['e2e_ig_en_greedy_ms'])),
            if (sum['nmt_en_ig_greedy_ms'] != null)
              metricRow(
                'NMT en→ig (Beam ×1)',
                '${ms(sum['nmt_en_ig_greedy_ms'])} · ${(sum['nmt_en_ig_greedy_tps']['mean'] as num).toStringAsFixed(1)} tok/s',
              ),
            metricRow(
              'Process RSS (Start → Peak)',
              '${mem['start_rss_mb']} → ${mem['peak_rss_mb']} MB',
            ),
          ],
        ),
      ),
    );
  }
}
