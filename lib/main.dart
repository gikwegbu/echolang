import 'dart:async';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:just_audio/just_audio.dart';
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';
import 'package:whisper_ggml/whisper_ggml.dart';

import 'igbo_translation_service.dart';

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

  final model = WhisperModel.base;
  final IgboTranslationService translationService = IgboTranslationService();
  final AudioRecorder audioRecorder = AudioRecorder();
  final WhisperController whisperController = WhisperController();
  final TextEditingController _sourceController = TextEditingController();

  TranslationDirection _direction = TranslationDirection.igboToEnglish;
  String translatedText = '---';
  String? _statusMessage;
  String _whisperLang = 'auto';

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
    audioRecorder.dispose();
    unawaited(translationService.dispose());
    super.dispose();
  }

  Future<void> _initAllModels() async {
    await Future.wait([
      initModel(),
      _initOnnxModel(),
    ]);
  }

  Future<void> _initOnnxModel() async {
    try {
      debugPrint('Loading ONNX Igbo → English model...');
      await translationService.init(
        modelBasePath: 'assets/models/onnx_model_ig_en',
      );
      debugPrint('✅ ONNX model ready.');
      if (mounted) {
        setState(() {
          isOnnxReady = true;
        });
      }
    } catch (e, st) {
      debugPrint('❌ Error loading ONNX model: $e\n$st');
      if (mounted) {
        setState(() {
          translatedText = 'ONNX init error: $e';
        });
      }
    }
  }

  void _setDirection(TranslationDirection next) {
    if (_direction == next) return;
    FocusScope.of(context).unfocus();
    setState(() {
      _direction = next;
      _whisperLang = next == TranslationDirection.igboToEnglish ? 'auto' : 'en';
      translatedText = '---';
      _statusMessage = null;
    });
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
                    if (!_isIgboToEnglish) ...[
                      const SizedBox(height: 12),
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 10,
                        ),
                        decoration: BoxDecoration(
                          color: colorScheme.tertiaryContainer
                              .withValues(alpha: 0.6),
                          borderRadius: BorderRadius.circular(12),
                        ),
                        child: Row(
                          children: [
                            Icon(
                              Icons.info_outline,
                              size: 18,
                              color: colorScheme.onTertiaryContainer,
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                'English → Igbo ONNX model is not bundled yet. Add opus-mt-en-ig to enable translation in this direction.',
                                style: textTheme.bodySmall?.copyWith(
                                  color: colorScheme.onTertiaryContainer,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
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
        floatingActionButton: FloatingActionButton(
          onPressed: _modelsReady ? record : null,
          tooltip: isListening ? 'Stop listening' : 'Speak $_sourceLabel',
          child: isProcessing
              ? const CircularProgressIndicator()
              : Icon(
                  isListening ? Icons.mic_off : Icons.mic,
                  color: isListening ? Colors.red : null,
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
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                if (_isIgboToEnglish)
                  TextButton.icon(
                    onPressed: (isOnnxReady && !isTranslating)
                        ? () {
                            const sample = 'Ndeewo, kedu ka ị mere?';
                            setState(() {
                              _sourceController.text = sample;
                              _statusMessage = null;
                            });
                            _runTranslation(sample);
                          }
                        : null,
                    icon: const Icon(Icons.auto_fix_high, size: 18),
                    label: const Text('Sample Igbo'),
                  )
                else
                  const SizedBox.shrink(),
                FilledButton.icon(
                  onPressed: (!isTranslating &&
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
            if (isTranslating)
              const Center(
                child: Padding(
                  padding: EdgeInsets.symmetric(vertical: 16),
                  child: CircularProgressIndicator(),
                ),
              )
            else
              SelectableText(
                translatedText,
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

  Future<void> record() async {
    FocusScope.of(context).unfocus();
    if (!await audioRecorder.hasPermission()) return;

    if (await audioRecorder.isRecording()) {
      final audioPath = await audioRecorder.stop();

      if (audioPath == null) {
        debugPrint('No recording exists.');
        return;
      }

      debugPrint('🔴🔴🎙️ Stopped listening.');
      setState(() {
        isListening = false;
        isProcessing = true;
        _statusMessage = 'Transcribing...';
      });

      final recordedFile = File(audioPath);
      final fileSize =
          recordedFile.existsSync() ? recordedFile.lengthSync() : 0;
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
    } else {
      debugPrint('🟢🟢🎙️ Started listening.');
      if (player.playing) {
        await player.stop();
      }

      setState(() {
        isListening = true;
        _statusMessage = 'Listening...';
      });

      final Directory appDirectory = await getTemporaryDirectory();
      final ts = DateTime.now().millisecondsSinceEpoch;
      await audioRecorder.start(
        const RecordConfig(),
        path: '${appDirectory.path}/rec_$ts.m4a',
      );
    }
  }

  Future<void> transcribeLocalAudio(String fileId) async {
    _updateIsProcessing(true);
    _setStatus('Transcribing Audio $fileId...');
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

    if (!_isIgboToEnglish) {
      if (mounted) {
        setState(() {
          translatedText =
              'English → Igbo ONNX model not bundled yet (add assets/models/onnx_model_en_ig).';
        });
      }
      return;
    }

    if (!isOnnxReady) {
      debugPrint('ONNX model not initialized yet.');
      if (mounted) {
        setState(() {
          translatedText = 'ONNX model still loading...';
        });
      }
      return;
    }

    _updateIsTranslating(true);
    try {
      // Allow UI to paint the loading indicator before ONNX inference runs.
      await Future.delayed(const Duration(milliseconds: 50));
      final rawOutput = await translationService.translate(cleaned);
      final output = _cleanText(rawOutput);
      debugPrint('✅ English translation: raw="$rawOutput" cleaned="$output"');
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
