# EchoLang — Phase B2 Physical Mobile Profiling Protocol (Table 4)

Peer reviewers require on-device mobile systems benchmarks to be collected on **physical iOS and Android hardware in Release (or Profile) mode — never Debug mode or simulator-only**. This protocol pairs EchoLang's built-in **Phase B2 Systems Benchmark** screen (`lib/mobile_benchmark_screen.dart`, launched via the speedometer icon in the top-right `AppBar`) with native install-size, RAM, and battery measurements.

---

## 1. Prerequisites & Controls (Report These in Paper Section 4)

For each physical device (1 iPhone + 1 Android phone), record:
- **Device Model, SoC, Total RAM, OS Version** (e.g., *iPhone 15 Pro, Apple A17 Pro, 8 GB RAM, iOS 18.x*; *Samsung Galaxy S23 / Pixel 8, Snapdragon 8 Gen 2 / Tensor G3, 8 GB RAM, Android 15*)
- **Pre-test State:** Close background apps, turn off Low Power / Battery Saver mode, keep device at room temperature (not actively charging during battery test), and set screen brightness to ~50%.
- **Build Mode:** Always use **`--release`** (or `--profile` when attaching Xcode Instruments / Android Studio Profiler).

---

## 2. Measure Install Footprint (APK / AAB / IPA)

Run these from the project root to capture exact release binary sizes for **Table 4**:

```bash
# Android Release APK (per-ABI split shows true single-device ARM64 size)
flutter build apk --release --split-per-abi
ls -lh build/app/outputs/flutter-apk/app-arm64-v8a-release.apk

# iOS Release Archive / IPA (requires Xcode signing configured)
flutter build ipa --release
ls -lh build/ios/ipa/
```

---

## 3. Run the In-App Phase B2 Benchmark Runner (Latency, RTF, tok/s & RSS)

### On Physical Android Device (USB Debugging Enabled)
```bash
flutter run --release -d <android-device-id>
```

### On Physical iPhone (Connected via USB, Trusted in Xcode)
```bash
flutter run --release -d <iphone-device-id>
```

### Inside the App
1. Wait for `Whisper: ready | ONNX: ready`.
2. Tap the **speedometer icon** (`Icons.speed`) in the top-right `AppBar`.
3. Verify the green banner reads **`Build mode: RELEASE`**.
4. Enter the exact **Device Label** (e.g., `iPhone 15 Pro (A17 Pro, 8 GB, iOS 18.2)`).
5. Select **`4 (20)` passes** (= 20 measured utterances across `1.mp3–5.mp3` + 1 automatically discarded warm-up run), keep **`Compare Beam ×3 (Ablation 3)`** and **`Benchmark EN → IG`** checked, and tap **Run Benchmark**.
6. When complete:
   - Tap **Copy Markdown** (ready for `README.md` / paper Table 4).
   - Tap **Copy JSON** and save it in this repository as:
     - `research/benchmarks/mobile_ios_release.json`
     - `research/benchmarks/mobile_android_release.json`

---

## 4. Native Peak RAM & Battery Drain Measurements

The in-app runner automatically records `ProcessInfo.currentRss` and `ProcessInfo.maxRss`. To corroborate native OS memory accounting (including Metal/CoreML/Vulkan buffers) and measure battery impact:

### Peak RAM
- **iOS (Xcode Instruments):** Run `flutter run --profile -d <iphone-id>` → in Xcode open **Product → Profile → Allocations / Activity Monitor** → run a 1-pass benchmark → record **Physical Footprint Peak (MB)**.
- **Android (Android Studio Profiler):** Run `flutter run --profile -d <android-id>` → open **Android Studio → Profiler → Memory** → run a 1-pass benchmark → record **Total PSS / Native Peak (MB)**.

### Sustained Battery Drain (20–50 Continuous Utterances)
1. Unplug the phone at ~70–90% charge, enable Airplane Mode (offline test!), and record exact starting battery `%` (and `dumpsys battery` mAh/level on Android if available).
2. Run **2 consecutive `4 (20)` passes** (= **40 continuous utterances** with STT + NMT Greedy + Beam ×3, ~3–5 minutes of sustained on-device Transformer inference).
3. Record ending battery `%`, total elapsed minutes, and report both **Δ% over 40 utterances** and **estimated % per 10 minutes of continuous inference**.

---

## 5. Target Table 4 Schema (Ready for Paper & README)

| Metric | Physical iOS (`--release`) | Physical Android (`--release`) |
| :--- | :---: | :---: |
| **Device / SoC / RAM / OS** | **iPhone XS** (Apple A12 Bionic, 6 cores, 4 GB RAM, iOS 18.7.2) | **Samsung Galaxy A55 5G** (`SM-A556E`, Exynos 1480, 8 cores) |
| **Release Install Size (IPA / ARM64 APK)** | *(Optional: `flutter build ipa --release`)* | *(Optional: `flutter build apk --release --split-per-abi`)* |
| **Bundled Models (`Whisper Q5_1` + Bidirectional `Full-INT8`)** | **`434.51 MB`** (`181.28 + 126.64 + 126.59 MB`) | **`434.51 MB`** (`181.28 + 126.64 + 126.59 MB`) |
| **ONNX Cold-Start Load (`ig→en` / `en→ig`)** | **`442 ms` / `895 ms`** | **`1,663 ms` / `1,966 ms`** |
| **Whisper `Q5_1` STT Latency (Mean ± SD, p95)** | **`25,542 ± 2,389 ms` (p95 `29,825 ms`)** | **`22,238 ± 2,485 ms` (p95 `26,680 ms`)** |
| **Whisper `Q5_1` Real-Time Factor (RTF)** | **`3.992 ± 0.606`** (+24.1% thermal throttling Pass 1→4) | **`3.501 ± 0.744`** (+4.0% thermal drift Pass 1→4) |
| **Truecaser Bridge Latency** | **`77.4 ± 14.1 µs`** | **`136.4 ± 163.6 µs`** (p50 `88 µs`) |
| **NMT `ig→en` Greedy (`Beam ×1`) Latency & Speed** | **`326.7 ± 119.9 ms` · `37.1 ± 6.5 tok/s`** | **`769.1 ± 288.9 ms` · `15.2 ± 2.3 tok/s`** |
| **NMT `ig→en` Beam Search (`Beam ×3`) Latency & Speed** | **`1,099.5 ± 336.2 ms` · `10.7 ± 1.8 tok/s`** | **`2,532.3 ± 760.3 ms` · `4.6 ± 0.7 tok/s`** |
| **End-to-End Cascaded (`Beam ×1` / `Beam ×3`)** | **`25,868 ± 2,458 ms` / `26,641 ± 2,576 ms`** | **`23,007 ± 2,472 ms` / `24,770 ± 2,310 ms`** |
| **NMT `en→ig` Greedy (`Beam ×1`) Latency & Speed** | **`215.0 ± 101.7 ms` · `45.0 ± 6.9 tok/s`** | **`546.3 ± 287.6 ms` · `18.3 ± 4.0 tok/s`** |
| **Peak Memory (Process RSS / Native Profiler)** | **`613.2 MB` RSS** (`144.2` → `288.1 MB`) | **`793.3 MB` RSS** (`590.2` → `363.9 MB`) |
| **Battery Drain (40 Sustained Utterances, Offline)** | *(Optional)* % | *(Optional)* % |

---

## 6. Tier 2 Peer-Review Upgrade: Direct Native `whisper.cpp` Benchmark, `Q4_0 / Q5_1 / Q8_0` Mobile Pareto & 30-Clip On-Device WER

To directly isolate **Flutter wrapper overhead** (addressing Hussain et al., 2021 without relying on adapted 2021 tables), split **encoder vs. decoder latency** (accounting for Whisper's fixed 30 s window and reduced `-ac` / `audio_ctx`), and build a true **on-device ASR Pareto frontier**, run standalone native `whisper.cpp` on the same physical phones:

### 6.1 Native Android (`adb` + Android NDK `arm64-v8a` Cross-Compile)
```bash
# Build native arm64-v8a whisper-cli & whisper-bench on macOS/Linux host
git clone --depth 1 https://github.com/ggml-org/whisper.cpp /tmp/whisper.cpp
cmake -S /tmp/whisper.cpp -B /tmp/whisper.cpp/build-android \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/whisper.cpp/build-android --target whisper-cli whisper-bench -j

# Push binaries, quantized models (Q4_0 / Q5_1 / Q8_0), and 30-clip FLEURS pack to Galaxy A55
adb shell mkdir -p /data/local/tmp/echolang_bench
adb push /tmp/whisper.cpp/build-android/bin/whisper-cli /data/local/tmp/echolang_bench/
adb push /tmp/whisper.cpp/build-android/bin/whisper-bench /data/local/tmp/echolang_bench/
adb push ncair1_q4_0.bin ncair1_q5_1.bin ncair1_q8_0.bin /data/local/tmp/echolang_bench/
adb push fleurs_30clip_wavs/ /data/local/tmp/echolang_bench/wavs/

# 1) Measure raw encode/decode ms with whisper-bench across thread counts (4, 6, 8)
adb shell "cd /data/local/tmp/echolang_bench && for m in ncair1_q4_0.bin ncair1_q5_1.bin ncair1_q8_0.bin; do \
  echo === \$m ===; ./whisper-bench -m \$m -t 4; ./whisper-bench -m \$m -t 8; done"

# 2) Measure per-clip wall time, encode/decode timings (-pp), reduced audio_ctx (-ac 512 vs default 1500), & on-device WER
adb shell "cd /data/local/tmp/echolang_bench && for w in wavs/*.wav; do \
  ./whisper-cli -m ncair1_q5_1.bin -f \$w -l ig -t 4 -bs 1 --print-progress -nt; done" > native_android_q5_1.log

# 3) Log battery temperature & level before/after session
adb shell dumpsys battery | grep -E "level|temperature|status"
```

### 6.2 Native iOS (`whisper.cpp` Swift/C++ `whisper.objc` or `whisper.swiftui` Bench Target)
- Open `whisper.cpp/examples/whisper.swiftui` (or `bench.objc`) in Xcode in **Release** mode targeting the same physical **iPhone XS** with identical `ncair1_q4_0.bin`, `ncair1_q5_1.bin`, and `ncair1_q8_0.bin` weights (`-t 4`, `beam_size=1`, `audio_ctx=1500` vs `512`).
- Record:
  1. `whisper_print_timings()` breakdown (`load time`, `mel time`, `encode time`, `decode time`, `total time`).
  2. `ProcessInfo.processInfo.thermalState` (`nominal / fair / serious / critical`) and `UIDevice.current.batteryLevel` before and after the 30-clip session.
  3. Direct Flutter (`EchoLang --release`) vs. Native (`whisper.cpp`) latency ratio on identical clips to quantify wrapper overhead empirically.

