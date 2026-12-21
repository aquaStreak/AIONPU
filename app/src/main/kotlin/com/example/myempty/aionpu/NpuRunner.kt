package com.example.myempty.aionpu

import android.content.Context
import android.system.Os
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtHardwareDevice
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.LongBuffer
import java.security.MessageDigest

class NpuRunner(context: Context) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val libDir: String = context.applicationInfo.nativeLibraryDir
    private val cacheRoot: File = File(context.cacheDir, "qnn_cache").apply { mkdirs() }
    private var session: OrtSession? = null

    init {
        Os.setenv(
            "ADSP_LIBRARY_PATH",
            "$libDir;/odm/lib/rfsa/adsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp",
            true
        )

        val alreadyRegistered = env.epDevices.any { it.epName == "QNNExecutionProvider" }
        if (!alreadyRegistered) {
            env.registerExecutionProviderLibrary(
                "QNNExecutionProvider",
                "$libDir/libonnxruntime_providers_qnn.so"
            )
        }
    }

    fun loadModelOnNpu(modelFile: File): String {
        session?.close()
        val start = System.currentTimeMillis()

        val allQnnDevices = env.epDevices.filter { it.epName == "QNNExecutionProvider" }
        val npuDevices = allQnnDevices.filter {
            it.device.type == OrtHardwareDevice.OrtHardwareDeviceType.NPU
        }.ifEmpty { allQnnDevices }

        require(npuDevices.isNotEmpty()) {
            val found = env.epDevices.joinToString { "${it.epName}(${it.device.type})" }
            "No QNN NPU device found. Available devices: $found"
        }

        val modelHash = sha256Short(modelFile)
        val modelCacheDir = File(cacheRoot, modelHash)
        val ctxFile = File(modelCacheDir, "model.ctx.onnx")
        val isCacheHit = ctxFile.exists() && ctxFile.length() > 0L

        if (!isCacheHit) {
            modelCacheDir.deleteRecursively()
            modelCacheDir.mkdirs()
        }

        val options = OrtSession.SessionOptions().apply {
            setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING)
            addConfigEntry("session.disable_cpu_ep_fallback", "0")

            if (!isCacheHit) {
                // Compile and dump Hexagon v73 context binary only on a cache miss
                addConfigEntry("ep.context_enable", "1")
                addConfigEntry("ep.context_file_path", ctxFile.absolutePath)
            }

            addExecutionProvider(
                npuDevices,
                mapOf(
                    "backend_path" to "$libDir/libQnnHtp.so",
                    "soc_model" to "68",
                    "htp_arch" to "73",
                    "htp_performance_mode" to "burst",
                    "htp_graph_finalization_optimization_mode" to "3",
                    "rpc_control_latency" to "10",
                    "enable_htp_fp16_precision" to "0"
                )
            )
        }

        val targetPath = if (isCacheHit) ctxFile.absolutePath else modelFile.absolutePath
        val newSession = try {
            env.createSession(targetPath, options)
        } catch (e: Exception) {
            if (!isCacheHit) modelCacheDir.deleteRecursively()
            throw e
        }

        session = newSession
        val loadMs = System.currentTimeMillis() - start
        val modeLabel = if (isCacheHit) "CACHED" else "COMPILED"

        val deviceSummary = npuDevices.joinToString { "${it.epName} (${it.device.type})" }
        val inputsSummary = newSession.inputInfo.entries.joinToString("\n") { (name, node) ->
            val info = node.info as? TensorInfo
            "  • $name: ${info?.type} ${info?.shape?.contentToString()}"
        }

        return "Loaded ($modeLabel) on $deviceSummary in ${loadMs} ms\nInputs:\n$inputsSummary"
    }

    fun runBenchmark(runs: Int = 10): String {
        val activeSession = session ?: error("Load a model first.")
        val inputs = mutableMapOf<String, OnnxTensor>()

        try {
            for ((name, node) in activeSession.inputInfo) {
                val info = node.info as? TensorInfo
                    ?: error("Unsupported input type for $name")
                val shape = info.shape.map { if (it <= 0L) 1L else it }.toLongArray()
                val totalElements = shape.fold(1L) { acc, dim -> acc * dim }.toInt()

                inputs[name] = when (info.type) {
                    OnnxJavaType.FLOAT -> OnnxTensor.createTensor(
                        env, FloatBuffer.allocate(totalElements), shape
                    )
                    OnnxJavaType.UINT8, OnnxJavaType.INT8 -> OnnxTensor.createTensor(
                        env, ByteBuffer.allocateDirect(totalElements), shape, info.type
                    )
                    OnnxJavaType.INT32 -> OnnxTensor.createTensor(
                        env, IntBuffer.allocate(totalElements), shape
                    )
                    OnnxJavaType.INT64 -> OnnxTensor.createTensor(
                        env, LongBuffer.allocate(totalElements), shape
                    )
                    else -> error("Unsupported tensor type: ${info.type}")
                }
            }

            // Warmup pass
            activeSession.run(inputs).close()

            // Timed passes
            val startNs = System.nanoTime()
            repeat(runs) {
                activeSession.run(inputs).close()
            }
            val avgMs = (System.nanoTime() - startNs) / 1_000_000.0 / runs
            return "Benchmark ($runs runs): %.2f ms / inference".format(avgMs)
        } finally {
            inputs.values.forEach { it.close() }
        }
    }

    fun clearContextCache() {
        cacheRoot.deleteRecursively()
        cacheRoot.mkdirs()
    }

    fun close() {
        session?.close()
        session = null
    }

    private fun sha256Short(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(8192)
            var read = input.read(buffer)
            while (read != -1) {
                digest.update(buffer, 0, read)
                read = input.read(buffer)
            }
        }
        return digest.digest().take(8).joinToString("") { "%02x".format(it) }
    }
}
