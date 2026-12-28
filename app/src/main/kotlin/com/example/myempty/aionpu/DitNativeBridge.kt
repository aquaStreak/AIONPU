package com.example.myempty.aionpu

import android.graphics.Bitmap

data class DitGenResult(
    val argbPixels: IntArray?,
    val width: Int,
    val height: Int,
    val error: String?
) {
    fun toBitmap(): Bitmap? {
        val px = argbPixels ?: return null
        if (width <= 0 || height <= 0) return null
        return Bitmap.createBitmap(px, width, height, Bitmap.Config.ARGB_8888)
    }
}

interface DitListener {
    fun onProgress(step: Int, totalSteps: Int, stepSeconds: Float): Boolean
    fun onPreview(step: Int, argbPixels: IntArray, width: Int, height: Int)
    fun onLog(level: Int, message: String)
}

object DitNativeBridge {
    init {
        System.loadLibrary("aionpu_dit_jni")
    }

    external fun nativeLoadEngine(libDir: String, hmxI8Only: Boolean, vmemBytes: Long): String

    external fun nativeCreateContext(
        modelKind: Int,
        diffusionModelPath: String,
        llmPath: String,
        llmVisionPath: String,
        vaePath: String,
        t5xxlPath: String,
        taesdPath: String,
        backend: String,
        paramsBackend: String,
        nThreads: Int,
        flashAttn: Boolean,
        diffusionFlashAttn: Boolean,
        vaeConvDirect: Boolean,
        enableMmap: Boolean,
        previewInterval: Int,
        loraApplyMode: Int
    ): String

    external fun nativeGenerate(
        prompt: String,
        negativePrompt: String,
        width: Int,
        height: Int,
        steps: Int,
        cfgScale: Float,
        guidance: Float,
        seed: Long,
        sampleMethod: String,
        scheduler: String,
        vaeTileSize: Int,
        vaeTileOverlap: Float,
        initRgb: ByteArray?,
        initWidth: Int,
        initHeight: Int,
        denoiseStrength: Float,
        maskGray: ByteArray?,
        maskWidth: Int,
        maskHeight: Int,
        loraPaths: Array<String>?,
        loraMultipliers: FloatArray?,
        listener: DitListener?
    ): DitGenResult

    external fun nativeCancel()
    external fun nativeDestroyContext()
}
