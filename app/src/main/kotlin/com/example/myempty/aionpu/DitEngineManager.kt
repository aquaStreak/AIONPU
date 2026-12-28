package com.example.myempty.aionpu

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.system.Os
import java.io.File

class DitEngineManager(private val context: Context) {

    private var isLibraryLoaded = false
    private var activeContextKey: String? = null

    fun ensureContextReady(settings: EngineSettings): String {
        if (!isLibraryLoaded) {
            val libDir = context.applicationInfo.nativeLibraryDir
            val loadRes = DitNativeBridge.nativeLoadEngine(libDir, settings.hmxI8Only, 0L)
            if (loadRes != "OK") error("Engine load failed: $loadRes")
            isLibraryLoaded = true
        }

        val diffFile = File(settings.diffusionModelPath)
        require(diffFile.exists() && diffFile.length() > 0L) {
            "Diffusion model not found: ${settings.diffusionModelPath}"
        }
        val llmFile = File(settings.llmPath)
        require(llmFile.exists() && llmFile.length() > 0L) {
            "Text encoder not found: ${settings.llmPath}"
        }
        val vaeFile = File(settings.vaePath)
        require(vaeFile.exists() && vaeFile.length() > 0L) {
            "VAE model not found: ${settings.vaePath}"
        }

        val newKey = listOf(
            settings.modelProfile.abiKind,
            settings.diffusionModelPath,
            settings.llmPath,
            settings.vaePath,
            settings.buildBackendSpec(),
            settings.buildParamsBackendSpec(),
            settings.cpuThreads,
            settings.diffusionFlashAttn,
            settings.vaeConvDirect,
            settings.enableMmap,
            settings.previewInterval,
            settings.loraApplyMode
        ).joinToString("|")

        if (activeContextKey == newKey) {
            return "Reusing active HTP0 context"
        }

        Os.setenv("DIT_MAX_VRAM", "HTP0=2", true)
        val ctxRes = DitNativeBridge.nativeCreateContext(
            modelKind = settings.modelProfile.abiKind,
            diffusionModelPath = settings.diffusionModelPath,
            llmPath = settings.llmPath,
            llmVisionPath = "",
            vaePath = settings.vaePath,
            t5xxlPath = "",
            taesdPath = "",
            backend = settings.buildBackendSpec(),
            paramsBackend = settings.buildParamsBackendSpec(),
            nThreads = settings.cpuThreads,
            flashAttn = false,
            diffusionFlashAttn = settings.diffusionFlashAttn,
            vaeConvDirect = settings.vaeConvDirect,
            enableMmap = settings.enableMmap,
            previewInterval = settings.previewInterval,
            loraApplyMode = settings.loraApplyMode
        )
        if (ctxRes != "OK") {
            activeContextKey = null
            error("Context init failed: $ctxRes")
        }

        activeContextKey = newKey
        return "Context ready (${settings.buildBackendSpec()})"
    }

    fun generate(
        settings: EngineSettings,
        prompt: String,
        negativePrompt: String,
        initBitmap: Bitmap?,
        listener: DitListener
    ): DitGenResult {
        val initRgb = if (settings.promptMode == PromptMode.IMG2IMG && initBitmap != null) {
            bitmapToRgbBytes(initBitmap, settings.width, settings.height)
        } else {
            null
        }
        val effNeg = if (settings.cfgScale <= 1.01f) "" else negativePrompt
        val tileSize = settings.effectiveVaeTileSize()
        val activeLoras = settings.loras.filter { it.enabled && File(it.path).exists() }
        val loraPaths = if (activeLoras.isEmpty()) null else activeLoras.map { it.path }.toTypedArray()
        val loraMults = if (activeLoras.isEmpty()) null else activeLoras.map { it.strength }.toFloatArray()

        return DitNativeBridge.nativeGenerate(
            prompt = prompt,
            negativePrompt = effNeg,
            width = settings.width,
            height = settings.height,
            steps = settings.steps,
            cfgScale = settings.cfgScale,
            guidance = settings.guidance,
            seed = settings.seed,
            sampleMethod = settings.sampler,
            scheduler = settings.scheduler,
            vaeTileSize = tileSize,
            vaeTileOverlap = settings.vaeTileOverlap,
            initRgb = initRgb,
            initWidth = if (initRgb != null) settings.width else 0,
            initHeight = if (initRgb != null) settings.height else 0,
            denoiseStrength = settings.denoiseStrength,
            maskGray = null,
            maskWidth = 0,
            maskHeight = 0,
            loraPaths = loraPaths,
            loraMultipliers = loraMults,
            listener = listener
        )
    }

    fun cancel() {
        if (isLibraryLoaded) DitNativeBridge.nativeCancel()
    }

    fun destroyContext() {
        if (isLibraryLoaded && activeContextKey != null) {
            DitNativeBridge.nativeDestroyContext()
            activeContextKey = null
        }
    }

    private fun bitmapToRgbBytes(src: Bitmap, targetW: Int, targetH: Int): ByteArray {
        val scaled = if (src.width == targetW && src.height == targetH) {
            src
        } else {
            Bitmap.createScaledBitmap(src, targetW, targetH, true)
        }
        val argb = if (scaled.config == Bitmap.Config.ARGB_8888) {
            scaled
        } else {
            scaled.copy(Bitmap.Config.ARGB_8888, false)
        }
        val count = targetW * targetH
        val pixels = IntArray(count)
        argb.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)
        if (argb !== scaled && argb !== src) argb.recycle()
        if (scaled !== src) scaled.recycle()

        val rgb = ByteArray(count * 3)
        for (i in 0 until count) {
            val p = pixels[i]
            rgb[i * 3 + 0] = ((p shr 16) and 0xFF).toByte()
            rgb[i * 3 + 1] = ((p shr 8) and 0xFF).toByte()
            rgb[i * 3 + 2] = (p and 0xFF).toByte()
        }
        return rgb
    }

    fun saveBitmapToGallery(bitmap: Bitmap): String {
        val name = "AIONPU_${System.currentTimeMillis()}.png"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/AIONPU")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
        }
        val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: error("Could not create MediaStore entry")
        context.contentResolver.openOutputStream(uri)?.use { out ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        } ?: error("Could not write image stream")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            context.contentResolver.update(uri, values, null, null)
        }
        return "Pictures/AIONPU/$name"
    }
}
