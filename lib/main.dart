import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:just_audio/just_audio.dart';
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';
import 'package:whisper_ggml/whisper_ggml.dart';

import 'igbo_translation_service.dart';
import 'mobile_benchmark_screen.dart';

enum TranslationDirection {
  igboToEnglish,
  englishToIgbo,
}

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'EchoLang',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple),
        useMaterial3: true,
      ),
      home: const MyHomePage(title: 'EchoLang Translator'),
    );
  }
}

class MyHomePage extends StatefulWidget {
  const MyHomePage({super.key, required this.title});

  final String title;

  @override
  State<MyHomePage> createState() => _MyHomePageState();
}

class _MyHomePageState extends State<MyHomePage> {
  final whisperBinFile = 'assets/models/whisper_igbo_ggml.bin';
  final player = AudioPlayer();
  final _beepPlayer = AudioPlayer();

  final model = WhisperModel.base;
  final IgboTranslationService translationService = IgboTranslationService();
  final AudioRecorder audioRecorder = AudioRecorder();
  final WhisperController whisperController = WhisperController();
  final TextEditingController _sourceController = TextEditingController();

  TranslationDirection _direction = TranslationDirection.igboToEnglish;
  String translatedText = '---';
  String? _statusMessage;
  String _whisperLang = 'auto';
  bool _useBeamSearch = false;

  String? _startBeepPath;
  String? _stopBeepPath;
  bool _isHoldRecording = false;
  bool _isStartingRecording = false;
  bool _stopRequestedWhileStarting = false;

  bool isWhisperReady = false;
  bool isOnnxReady = false;
  bool isProcessing = false;
  bool isProcessingFile = false;
  bool isListening = false;
  bool isTranslating = false;

  bool get _modelsReady => isWhisperReady && isOnnxReady;
  bool get _isIgboToEnglish => _direction == TranslationDirection.igboToEnglish;
  String get _sourceLabel => _isIgboToEnglish ? 'Igbo' : 'English';
  String get _targetLabel => _isIgboToEnglish ? 'English' : 'Igbo';

  @override
  void initState() {
    super.initState();
    _initAllModels();
  }

  @override
  void dispose() {
    _sourceController.dispose();
    player.dispose();
    _beepPlayer.dispose();
    audioRecorder.dispose();
    unawaited(translationService.dispose());
    super.dispose();
  }

  Future<void> _initAllModels() async {
    await Future.wait([
      initModel(),
      _initOnnxModel(),
      _initBeepSounds(),
    ]);
  }

  /// Generates two tiny smooth PCM16 WAV chimes (start = ascending, stop =
  /// descending) in temporary storage so record start/stop cues work offline
  /// with zero extra assets or packages.
  Future<void> _initBeepSounds() async {
    try {
      final dir = await getTemporaryDirectory();
      final startFile = File('${dir.path}/beep_start.wav');
      final stopFile = File('${dir.path}/beep_stop.wav');
      if (!startFile.existsSync()) {
        await startFile.writeAsBytes(
          _buildChimeWav(
              freqStartHz: 784.0, freqEndHz: 1175.0, durationMs: 130),
          flush: true,
        );
      }
      if (!stopFile.existsSync()) {
        await stopFile.writeAsBytes(
          _buildChimeWav(freqStartHz: 988.0, freqEndHz: 659.0, durationMs: 130),
          flush: true,
        );
      }
      _startBeepPath = startFile.path;
      _stopBeepPath = stopFile.path;
    } catch (e) {
      debugPrint('Beep init error: $e');
    }
  }

  Uint8List _buildChimeWav({
    required double freqStartHz,
    required double freqEndHz,
    required int durationMs,
    int sampleRate = 22050,
  }) {
    final numSamples = (sampleRate * durationMs / 1000).round();
    final dataSize = numSamples * 2; // 16-bit mono
    final bd = ByteData(44 + dataSize);

    void writeAscii(int offset, String s) {
      for (int i = 0; i < s.length; i++) {
        bd.setUint8(offset + i, s.codeUnitAt(i));
      }
    }

    // Standard 44-byte RIFF PCM WAV header
    writeAscii(0, 'RIFF');
    bd.setUint32(4, 36 + dataSize, Endian.little);
    writeAscii(8, 'WAVE');
    writeAscii(12, 'fmt ');
    bd.setUint32(16, 16, Endian.little);
    bd.setUint16(20, 1, Endian.little); // PCM
    bd.setUint16(22, 1, Endian.little); // Mono
    bd.setUint32(24, sampleRate, Endian.little);
    bd.setUint32(28, sampleRate * 2, Endian.little);
    bd.setUint16(32, 2, Endian.little);
    bd.setUint16(34, 16, Endian.little);
    writeAscii(36, 'data');
    bd.setUint32(40, dataSize, Endian.little);

    final fadeSamples = (sampleRate * 0.015).round(); // 15ms anti-click fade
    double phase = 0.0;
    for (int i = 0; i < numSamples; i++) {
      final t = i / numSamples;
      final freq = t < 0.45 ? freqStartHz : freqEndHz;
      phase += 2.0 * math.pi * freq / sampleRate;
      double env = 1.0;
      if (i < fadeSamples) {
        env = i / fadeSamples;
      } else if (i > numSamples - fadeSamples) {
        env = (numSamples - i) / fadeSamples;
      }
      final sample =
          (math.sin(phase) * env * 0.35 * 32767).round().clamp(-32768, 32767);
      bd.setInt16(44 + i * 2, sample, Endian.little);
    }

    return bd.buffer.asUint8List();
  }

  Future<void> _playBeep({required bool start}) async {
    try {
      if (start) {
        unawaited(HapticFeedback.mediumImpact());
      } else {
        unawaited(HapticFeedback.lightImpact());
      }
      final path = start ? _startBeepPath : _stopBeepPath;
      if (path == null) return;
      await _beepPlayer.setFilePath(path);
      await _beepPlayer.play().timeout(
            const Duration(milliseconds: 350),
            onTimeout: () {},
          );
      await _beepPlayer.stop();
    } catch (e) {
      debugPrint('Beep playback error: $e');
    }
  }

  String _onnxModelPathFor(TranslationDirection dir) =>
      dir == TranslationDirection.igboToEnglish
          ? 'assets/models/onnx_model_ig_en'
          : 'assets/models/onnx_model_en_ig';

  int _modelSwitchSeq = 0;
  Future<void>? _pendingOnnxInit;
  TranslationDirection? _pendingOnnxDirection;

  Future<void> _initOnnxModel([TranslationDirection? targetDir]) async {
    final dir = targetDir ?? _direction;
    if (_pendingOnnxInit != null && _pendingOnnxDirection == dir) {
      return _pendingOnnxInit!;
    }
    final future = _doInitOnnxModel(dir);
    _pendingOnnxInit = future;
    _pendingOnnxDirection = dir;
    try {
      await future;
    } finally {
      if (identical(_pendingOnnxInit, future)) {
        _pendingOnnxInit = null;
        _pendingOnnxDirection = null;
      }
    }
  }

  Future<void> _doInitOnnxModel(TranslationDirection dir) async {
    final modelPath = _onnxModelPathFor(dir);
    final reqId = ++_modelSwitchSeq;
    final dirLabel = dir == TranslationDirection.igboToEnglish
        ? 'Igbo → English'
        : 'English → Igbo';

    if (mounted) {
      setState(() {
        isOnnxReady = false;
        _statusMessage = 'Loading $dirLabel model...';
      });
    }

    try {
      debugPrint('Loading ONNX $dirLabel model ($modelPath)...');
      await translationService.init(modelBasePath: modelPath);
      if (reqId != _modelSwitchSeq) return; // Superseded by a newer switch
      debugPrint('✅ ONNX $dirLabel model ready.');
      if (mounted) {
        setState(() {
          isOnnxReady = true;
          if (_statusMessage == 'Loading $dirLabel model...') {
            _statusMessage = null;
          }
        });
      }
    } catch (e, st) {
      if (reqId != _modelSwitchSeq) return;
      debugPrint('❌ Error loading ONNX $dirLabel model: $e\n$st');
      if (mounted) {
        setState(() {
          isOnnxReady = false;
          translatedText = 'ONNX init error: $e';
        });
      }
    }
  }

  void _setDirection(TranslationDirection next) {
    if (_direction == next || isTranslating || isListening || isProcessing) {
      return;
    }
    FocusScope.of(context).unfocus();
    setState(() {
      _direction = next;
      _whisperLang = next == TranslationDirection.igboToEnglish ? 'auto' : 'en';
      translatedText = '---';
      _statusMessage = null;
    });
    unawaited(_initOnnxModel(next));
  }

  void _toggleDirection() {
    _setDirection(
      _isIgboToEnglish
          ? TranslationDirection.englishToIgbo
          : TranslationDirection.igboToEnglish,
    );
  }

  // 240143233: Ikwegbu George Chinedu

  @override
  Widget build(BuildContext context) {
    final colorScheme = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;

    return GestureDetector(
      onTap: () => FocusScope.of(context).unfocus(),
      child: Scaffold(
        appBar: AppBar(
          backgroundColor: colorScheme.inversePrimary,
          title: Text(
            _isIgboToEnglish
                ? 'Igbo → English (Offline)'
                : 'English → Igbo (Offline)',
          ),
          actions: [
            IconButton(
              tooltip: 'Phase B2: On-Device Systems Benchmark',
              icon: const Icon(Icons.speed),
              onPressed: (isListening || isProcessing || isTranslating)
                  ? null
                  : () async {
                      await Navigator.of(context).push(
                        MaterialPageRoute<void>(
                          builder: (_) => MobileBenchmarkScreen(
                            whisperController: whisperController,
                            whisperModel: model,
                            whisperAssetPath: whisperBinFile,
                            translationService: translationService,
                            whisperLang: _whisperLang,
                          ),
                        ),
                      );
                      // Ensure active direction ONNX session matches UI state after returning
                      if (mounted) {
                        unawaited(_initOnnxModel(_direction));
                      }
                    },
            ),
            DropdownButtonHideUnderline(
              child: DropdownButton<String>(
                value: _whisperLang,
                items: const [
                  DropdownMenuItem(value: 'auto', child: Text('auto')),
                  DropdownMenuItem(value: 'yo', child: Text('yo')),
                  DropdownMenuItem(value: 'en', child: Text('en')),
                ],
                onChanged: (value) {
                  if (value != null) {
                    setState(() {
                      _whisperLang = value;
                    });
                  }
                },
              ),
            ),
            const SizedBox(width: 12),
          ],
        ),
        body: SafeArea(
          child: Stack(
            fit: StackFit.expand,
            children: [
              SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(20, 16, 20, 104),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    if (!_modelsReady)
                      Padding(
                        padding: const EdgeInsets.only(bottom: 12),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            const SizedBox(
                              width: 16,
                              height: 16,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            ),
                            const SizedBox(width: 8),
                            Text(
                              'Whisper: ${isWhisperReady ? "ready" : "loading"} | ONNX: ${isOnnxReady ? "ready" : "loading"}',
                              style: textTheme.bodySmall,
                            ),
                          ],
                        ),
                      ),
                    _buildDirectionToggle(colorScheme, textTheme),
                    const SizedBox(height: 16),
                    _buildSourceCard(colorScheme, textTheme),
                    const SizedBox(height: 16),
                    _buildTargetCard(colorScheme, textTheme),
                  ],
                ),
              ),
              Positioned(
                bottom: 24,
                left: 20,
                child: Tooltip(
                  message: 'Transcribe Igbo audio asset file',
                  child: CircleAvatar(
                    backgroundColor: Colors.purple.shade100,
                    maxRadius: 25,
                    child: isProcessingFile
                        ? const CircularProgressIndicator.adaptive()
                        : PopupMenuButton<int>(
                            enabled: _modelsReady && !isProcessing,
                            itemBuilder: (context) => List.generate(5, (index) {
                              return optionItem(index + 1);
                            }),
                            offset: const Offset(10, -260),
                            elevation: 2,
                            onSelected: (value) {
                              if (!_isIgboToEnglish) {
                                _setDirection(
                                  TranslationDirection.igboToEnglish,
                                );
                              }
                              transcribeLocalAudio("$value");
                            },
                            child: const Icon(Icons.folder),
                          ),
                  ),
                ),
              ),
            ],
          ),
        ),
        floatingActionButton: _buildMicButton(colorScheme),
      ),
    );
  }

  Widget _buildMicButton(ColorScheme colorScheme) {
    final canInteract = _modelsReady && !isProcessing && !isProcessingFile;

    return Tooltip(
      message: isListening
          ? 'Tap or release to stop recording'
          : 'Tap or hold to speak $_sourceLabel',
      child: GestureDetector(
        onTap: canInteract
            ? () {
                if (_isHoldRecording) return;
                if (isListening || _isStartingRecording) {
                  _stopRecordingAndTranscribe();
                } else {
                  _startRecording();
                }
              }
            : null,
        onLongPressStart: canInteract
            ? (_) {
                if (isListening || _isStartingRecording) return;
                _isHoldRecording = true;
                _startRecording();
              }
            : null,
        onLongPressEnd: (_) {
          if (_isHoldRecording) {
            _isHoldRecording = false;
            _stopRecordingAndTranscribe();
          }
        },
        onLongPressCancel: () {
          if (_isHoldRecording) {
            _isHoldRecording = false;
            _stopRecordingAndTranscribe();
          }
        },
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 180),
          width: isListening ? 64 : 56,
          height: isListening ? 64 : 56,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: !canInteract
                ? colorScheme.surfaceContainerHighest
                : isListening
                    ? Colors.red.shade600
                    : colorScheme.primaryContainer,
            boxShadow: [
              BoxShadow(
                color: isListening
                    ? Colors.red.withValues(alpha: 0.45)
                    : Colors.black.withValues(alpha: 0.2),
                blurRadius: isListening ? 14 : 6,
                spreadRadius: isListening ? 3 : 0,
                offset: const Offset(0, 3),
              ),
            ],
          ),
          child: Center(
            child: isProcessing
                ? const SizedBox(
                    width: 24,
                    height: 24,
                    child: CircularProgressIndicator(strokeWidth: 2.5),
                  )
                : Icon(
                    isListening ? Icons.mic_off : Icons.mic,
                    size: isListening ? 30 : 26,
                    color: !canInteract
                        ? colorScheme.onSurfaceVariant.withValues(alpha: 0.4)
                        : isListening
                            ? Colors.white
                            : colorScheme.onPrimaryContainer,
                  ),
          ),
        ),
      ),
    );
  }

  Widget _buildDirectionToggle(ColorScheme colorScheme, TextTheme textTheme) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
      decoration: BoxDecoration(
        color: colorScheme.surfaceContainerHighest.withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: [
          Expanded(
            child: InkWell(
              onTap: _toggleDirection,
              borderRadius: BorderRadius.circular(12),
              child: Padding(
                padding: const EdgeInsets.symmetric(vertical: 10),
                child: Text(
                  _sourceLabel,
                  textAlign: TextAlign.center,
                  style: textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: colorScheme.primary,
                  ),
                ),
              ),
            ),
          ),
          IconButton.filledTonal(
            onPressed: _toggleDirection,
            tooltip: 'Switch translation direction',
            icon: const Icon(Icons.swap_horiz),
          ),
          Expanded(
            child: InkWell(
              onTap: _toggleDirection,
              borderRadius: BorderRadius.circular(12),
              child: Padding(
                padding: const EdgeInsets.symmetric(vertical: 10),
                child: Text(
                  _targetLabel,
                  textAlign: TextAlign.center,
                  style: textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: colorScheme.primary,
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSourceCard(ColorScheme colorScheme, TextTheme textTheme) {
    return Card(
      elevation: 0,
      color: colorScheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: colorScheme.outlineVariant),
      ),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Text(
                  _sourceLabel,
                  style: textTheme.labelLarge?.copyWith(
                    color: colorScheme.primary,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                if (_statusMessage != null) ...[
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      _statusMessage!,
                      style: textTheme.bodySmall?.copyWith(
                        color: isListening
                            ? Colors.red
                            : colorScheme.onSurfaceVariant,
                      ),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                ] else
                  const Spacer(),
                if (_sourceController.text.isNotEmpty)
                  IconButton(
                    visualDensity: VisualDensity.compact,
                    tooltip: 'Clear input',
                    icon: const Icon(Icons.close, size: 18),
                    onPressed: () {
                      setState(() {
                        _sourceController.clear();
                        translatedText = '---';
                        _statusMessage = null;
                      });
                    },
                  ),
              ],
            ),
            const SizedBox(height: 8),
            TextField(
              controller: _sourceController,
              minLines: 3,
              maxLines: 5,
              textInputAction: TextInputAction.done,
              onChanged: (_) => setState(() {}),
              onSubmitted: (_) => _translateCurrentInput(),
              style: textTheme.titleLarge,
              decoration: InputDecoration(
                hintText: 'Type $_sourceLabel text or tap the mic to speak...',
                border: InputBorder.none,
                isDense: true,
              ),
            ),
            const SizedBox(height: 12),
            Wrap(
              alignment: WrapAlignment.spaceBetween,
              crossAxisAlignment: WrapCrossAlignment.center,
              spacing: 8,
              runSpacing: 8,
              children: [
                Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    TextButton.icon(
                      onPressed: (isOnnxReady && !isTranslating)
                          ? () {
                              final sample = _isIgboToEnglish
                                  ? 'Ndeewo, kedu ka ị mere?'
                                  : 'Please give me water to drink.';
                              setState(() {
                                _sourceController.text = sample;
                                _statusMessage = null;
                              });
                              _runTranslation(sample);
                            }
                          : null,
                      icon: const Icon(Icons.auto_fix_high, size: 18),
                      label: const Text('Sample'),
                    ),
                    const SizedBox(width: 4),
                    FilterChip(
                      label: const Text('Beam ×3'),
                      selected: _useBeamSearch,
                      visualDensity: VisualDensity.compact,
                      onSelected: (selected) {
                        setState(() {
                          _useBeamSearch = selected;
                        });
                      },
                    ),
                  ],
                ),
                FilledButton.icon(
                  onPressed: (isOnnxReady &&
                          !isTranslating &&
                          _sourceController.text.trim().isNotEmpty)
                      ? _translateCurrentInput
                      : null,
                  icon: const Icon(Icons.translate, size: 18),
                  label: const Text('Translate'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildTargetCard(ColorScheme colorScheme, TextTheme textTheme) {
    final canCopy = translatedText.isNotEmpty && translatedText != '---';

    return Card(
      elevation: 0,
      color: colorScheme.primaryContainer.withValues(alpha: 0.35),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
      ),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Text(
                  '$_targetLabel Translation',
                  style: textTheme.labelLarge?.copyWith(
                    color: colorScheme.primary,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                if (isTranslating && translatedText.isNotEmpty) ...[
                  const SizedBox(width: 8),
                  const SizedBox(
                    width: 14,
                    height: 14,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
                ],
                const Spacer(),
                if (canCopy && !isTranslating)
                  IconButton(
                    visualDensity: VisualDensity.compact,
                    tooltip: 'Copy translation',
                    icon: const Icon(Icons.copy, size: 18),
                    onPressed: () {
                      Clipboard.setData(ClipboardData(text: translatedText));
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text('Translation copied to clipboard'),
                          duration: Duration(seconds: 1),
                        ),
                      );
                    },
                  ),
              ],
            ),
            const SizedBox(height: 12),
            if (isTranslating && translatedText.isEmpty)
              const Center(
                child: Padding(
                  padding: EdgeInsets.symmetric(vertical: 16),
                  child: CircularProgressIndicator(),
                ),
              )
            else
              SelectableText(
                translatedText.isEmpty ? '---' : translatedText,
                style: textTheme.headlineSmall,
              ),
          ],
        ),
      ),
    );
  }

  void _translateCurrentInput() {
    FocusScope.of(context).unfocus();
    _runTranslation(_sourceController.text);
  }

  PopupMenuItem<int> optionItem(int value) {
    return PopupMenuItem(
      value: value,
      child: Row(
        children: [
          const Icon(Icons.audio_file),
          const SizedBox(width: 10),
          Text("Audio $value"),
        ],
      ),
    );
  }

  Future<void> initModel() async {
    try {
      /// Copy custom Igbo Whisper GGML model from assets
      final bytesBase = await rootBundle.load(whisperBinFile);
      final modelPathBase = await whisperController.getPath(model);
      final fileBase = File(modelPathBase);
      final expectedBytes = bytesBase.lengthInBytes;
      if (!fileBase.existsSync() || fileBase.lengthSync() != expectedBytes) {
        await fileBase.writeAsBytes(
          bytesBase.buffer
              .asUint8List(bytesBase.offsetInBytes, bytesBase.lengthInBytes),
          flush: true,
        );
      }
      debugPrint(
        '✅ Whisper Igbo model ready at $modelPathBase (${fileBase.lengthSync()} bytes)',
      );
      if (mounted) {
        setState(() {
          isWhisperReady = true;
        });
      }
    } catch (e, st) {
      debugPrint('❌ Error loading Whisper Igbo model: $e\n$st');
      if (mounted) {
        setState(() {
          _statusMessage = 'Whisper init error: $e';
        });
      }
    }
  }

  Future<void> _startRecording() async {
    if (_isStartingRecording || isListening) return;
    FocusScope.of(context).unfocus();
    if (!await audioRecorder.hasPermission()) {
      _isHoldRecording = false;
      return;
    }

    _isStartingRecording = true;
    _stopRequestedWhileStarting = false;

    if (player.playing) {
      await player.stop();
    }

    // Clear previous text & translation immediately for incoming speech.
    if (mounted) {
      setState(() {
        _sourceController.clear();
        translatedText = '';
        isListening = true;
        _statusMessage = 'Listening...';
      });
    }

    // Play start beep BEFORE opening the microphone so the chime isn't recorded.
    await _playBeep(start: true);

    if (_stopRequestedWhileStarting) {
      _isStartingRecording = false;
      _stopRequestedWhileStarting = false;
      await _playBeep(start: false);
      if (mounted) {
        setState(() {
          isListening = false;
          _statusMessage = 'Hold or speak a bit longer';
        });
      }
      return;
    }

    try {
      debugPrint('🟢🟢🎙️ Started listening.');
      final Directory appDirectory = await getTemporaryDirectory();
      final ts = DateTime.now().millisecondsSinceEpoch;
      await audioRecorder.start(
        const RecordConfig(),
        path: '${appDirectory.path}/rec_$ts.m4a',
      );
    } catch (e) {
      debugPrint('❌ Failed to start recording: $e');
      if (mounted) {
        setState(() {
          isListening = false;
          _statusMessage = 'Mic error: $e';
        });
      }
    } finally {
      _isStartingRecording = false;
    }

    if (_stopRequestedWhileStarting) {
      _stopRequestedWhileStarting = false;
      await _stopRecordingAndTranscribe();
    }
  }

  Future<void> _stopRecordingAndTranscribe() async {
    if (_isStartingRecording) {
      _stopRequestedWhileStarting = true;
      return;
    }

    if (!await audioRecorder.isRecording()) {
      if (mounted && isListening) {
        setState(() {
          isListening = false;
          _statusMessage = null;
        });
      }
      return;
    }

    final audioPath = await audioRecorder.stop();
    // Play stop beep AFTER stopping the mic so the chime isn't recorded.
    await _playBeep(start: false);

    if (audioPath == null) {
      debugPrint('No recording exists.');
      if (mounted) {
        setState(() {
          isListening = false;
          _statusMessage = null;
        });
      }
      return;
    }

    debugPrint('🔴🔴🎙️ Stopped listening.');
    if (mounted) {
      setState(() {
        isListening = false;
        isProcessing = true;
        _statusMessage = 'Transcribing...';
      });
    }

    final recordedFile = File(audioPath);
    final fileSize = recordedFile.existsSync() ? recordedFile.lengthSync() : 0;
    debugPrint('Audio path: $audioPath ($fileSize bytes)');

    if (fileSize < 1024) {
      if (mounted) {
        setState(() {
          isProcessing = false;
          _statusMessage =
              'Recording empty ($fileSize bytes) — try speaking longer';
        });
      }
      return;
    }

    try {
      final result = await whisperController.transcribe(
        model: model,
        audioPath: audioPath,
        lang: _whisperLang,
      );

      unawaited(playAudioFile(recordedFile));

      final rawText = result?.transcription.text ?? '';
      final text = _cleanText(rawText);
      debugPrint(
        'Whisper transcript (lang=$_whisperLang): raw="$rawText" cleaned="$text"',
      );
      if (text.isNotEmpty) {
        _setSourceText(text, status: null);
        await _runTranslation(text);
      } else {
        _setStatus('(no speech detected)');
      }
    } catch (e, st) {
      debugPrint('❌ Whisper transcription error: $e\n$st');
      _setStatus('STT error: $e');
    } finally {
      if (mounted) {
        setState(() {
          isProcessing = false;
        });
      }
    }
  }

  Future<void> transcribeLocalAudio(String fileId) async {
    FocusScope.of(context).unfocus();
    // Immediately clear previous input & translation when a new file is picked.
    if (mounted) {
      setState(() {
        _sourceController.clear();
        translatedText = '';
        isProcessingFile = true;
        _statusMessage = 'Transcribing Audio $fileId...';
      });
    }
    try {
      final Directory tempDir = await getTemporaryDirectory();
      final asset = await rootBundle.load('assets/igbo_audio/$fileId.mp3');
      final String localAudioPath = "${tempDir.path}/$fileId.mp3";
      final File convertedFile = await File(localAudioPath).writeAsBytes(
        asset.buffer.asUint8List(),
        flush: true,
      );

      unawaited(playAudioFile(convertedFile));
      final result = await whisperController.transcribe(
        model: model,
        audioPath: convertedFile.path,
        lang: _whisperLang,
      );

      final rawText = result?.transcription.text ?? '';
      final text = _cleanText(rawText);
      debugPrint(
        'Whisper asset $fileId transcript (lang=$_whisperLang): raw="$rawText" cleaned="$text"',
      );
      if (text.isNotEmpty) {
        _setSourceText(text, status: null);
        await _runTranslation(text);
      } else {
        _setStatus('(no speech detected)');
      }
    } catch (e, st) {
      debugPrint('❌ Local audio transcription error: $e\n$st');
      _setStatus('STT error: $e');
    } finally {
      _updateIsProcessing(false);
    }
  }

  void _setSourceText(String text, {String? status}) {
    if (!mounted) return;
    setState(() {
      _sourceController.text = text;
      _statusMessage = status;
    });
  }

  void _setStatus(String? status) {
    if (!mounted) return;
    setState(() {
      _statusMessage = status;
    });
  }

  void _updateIsProcessing(bool val) {
    if (!mounted) return;
    setState(() {
      isProcessingFile = val;
    });
  }

  void _updateIsTranslating(bool val) {
    if (!mounted) return;
    setState(() {
      isTranslating = val;
    });
  }

  Future<void> playAudioFile(File audioFile) async {
    try {
      await player.setFilePath(audioFile.path);
      await player.play();
    } catch (e) {
      debugPrint('Audio playback error: $e');
    }
  }

  String _cleanText(String text) {
    return text.trim().replaceFirst(RegExp(r'^[\s.,;:!?-]+'), '').trim();
  }

  bool _hasTranslatableText(String text) {
    return RegExp(r'[A-Za-z0-9\u00C0-\u024F\u1E00-\u1EFF]').hasMatch(text);
  }

  Future<void> _runTranslation(String sourceText) async {
    final cleaned = _cleanText(sourceText);
    debugPrint('Running $_sourceLabel → $_targetLabel translation...');
    debugPrint('Source ($_sourceLabel): "$cleaned"');

    if (!_hasTranslatableText(cleaned)) {
      debugPrint('Skipping translation: input has no words.');
      if (mounted) {
        setState(() {
          translatedText = '(nothing to translate)';
        });
      }
      return;
    }

    final expectedPath = _onnxModelPathFor(_direction);
    if (!isOnnxReady ||
        translationService.loadedModelBasePath != expectedPath) {
      await _initOnnxModel(_direction);
      if (!isOnnxReady) {
        debugPrint('ONNX model failed to initialize for $_direction.');
        return;
      }
    }

    if (mounted) {
      setState(() {
        translatedText = '';
        isTranslating = true;
      });
    }
    try {
      // Allow UI to paint the loading indicator before ONNX inference runs.
      await Future.delayed(const Duration(milliseconds: 50));
      final rawOutput = await translationService.translate(
        cleaned,
        numBeams: _useBeamSearch ? 3 : 1,
        onPartialResult: (partial) {
          final cleanedPartial = _cleanText(partial);
          if (mounted && cleanedPartial.isNotEmpty) {
            setState(() {
              translatedText = cleanedPartial;
            });
          }
        },
      );
      final output = _cleanText(rawOutput);
      debugPrint(
        '✅ $_targetLabel translation: raw="$rawOutput" cleaned="$output"',
      );
      if (mounted) {
        setState(() {
          translatedText = output.isEmpty ? rawOutput : output;
        });
      }
    } catch (e, st) {
      debugPrint('❌ ONNX translation error: $e\n$st');
      if (mounted) {
        setState(() {
          translatedText = 'Translation error: $e';
        });
      }
    } finally {
      _updateIsTranslating(false);
    }
  }
}
