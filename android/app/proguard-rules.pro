# Keep ONNX Runtime classes & JNI callbacks looked up reflectively by libonnxruntime4j_jni.so
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Keep FFmpegKit native JNI callbacks
-keep class com.antonkarpenko.ffmpegkit.** { *; }
-dontwarn com.antonkarpenko.ffmpegkit.**
