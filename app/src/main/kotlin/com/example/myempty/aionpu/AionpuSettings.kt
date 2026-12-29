package com.example.myempty.aionpu

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.roundToInt

enum class DitModelProfile(
    val abiKind: Int,
    val displayName: String,
    val snapMultiple: Int,
    val defaultWidth: Int,
    val defaultHeight: Int,
    val presets: List<Pair<Int, Int>>,
    val defaultSteps: Int,
    val defaultCfg: Float,
    val defaultSampler: String,
    val supportsNegativeByDefault: Boolean,
    val supportsImg2Img: Boolean,
    val isVideo: Boolean
) {
    Z_IMAGE_TURBO(
        abiKind = 0,
        displayName = "Z-Image Turbo",
        snapMultiple = 16,
        defaultWidth = 512,
        defaultHeight = 512,
        presets = listOf(512 to 512, 512 to 768, 768 to 512, 768 to 768, 1024 to 1024),
        defaultSteps = 8,
        defaultCfg = 1.0f,
        defaultSampler = "euler",
        supportsNegativeByDefault = false,
        supportsImg2Img = true,
        isVideo = false
    ),
    FLUX2_KLEIN(
        abiKind = 1,
        displayName = "FLUX.2 Klein",
        snapMultiple = 16,
        defaultWidth = 512,
        defaultHeight = 512,
        presets = listOf(512 to 512, 768 to 768, 1024 to 576, 576 to 1024, 1024 to 1024),
        defaultSteps = 4,
        defaultCfg = 1.0f,
        defaultSampler = "euler",
        supportsNegativeByDefault = false,
        supportsImg2Img = true,
        isVideo = false
    ),
    QWEN_IMAGE_2_1(
        abiKind = 2,
        displayName = "Qwen-Image 2.1",
        snapMultiple = 16,
        defaultWidth = 512,
        defaultHeight = 512,
        presets = listOf(512 to 512, 640 to 640, 768 to 768, 1024 to 1024),
        defaultSteps = 25,
        defaultCfg = 4.0f,
        defaultSampler = "euler",
        supportsNegativeByDefault = true,
        supportsImg2Img = true,
        isVideo = false
    ),
    WAN_2_2(
        abiKind = 3,
        displayName = "Wan 2.2 TI2V",
        snapMultiple = 32,
        defaultWidth = 640,
        defaultHeight = 384,
        presets = listOf(640 to 384, 832 to 480, 960 to 544),
        defaultSteps = 20,
        defaultCfg = 4.0f,
        defaultSampler = "euler",
        supportsNegativeByDefault = true,
        supportsImg2Img = true,
        isVideo = true
    );

    fun snapDimension(value: Int): Int {
        val clamped = value.coerceIn(256, 1024)
        return ((clamped.toFloat() / snapMultiple).roundToInt() * snapMultiple)
            .coerceIn(256, 1024)
    }
}

enum class VaeTilingMode(val label: String) {
    AUTO("Auto"),
    ON("On"),
    OFF("Off")
}

enum class PromptMode(val label: String) {
    TXT2IMG("Text to Image"),
    IMG2IMG("Image to Image")
}

data class LoraEntry(
    val path: String,
    val strength: Float = 1.0f,
    val enabled: Boolean = true,
    val triggerWord: String = ""
) {
    fun fileName(): String = File(path).name
}

data class LoraPreset(val name: String, val entries: List<LoraEntry>)

data class EngineSettings(
    val modelProfile: DitModelProfile = DitModelProfile.Z_IMAGE_TURBO,
    val diffusionModelPath: String = "/sdcard/AIONPU/models/z-image-turbo/z_image_turbo-Q4_0.gguf",
    val llmPath: String = "/sdcard/AIONPU/models/z-image-turbo/Qwen3-4B-Instruct-2507-Q4_0.gguf",
    val vaePath: String = "/sdcard/AIONPU/models/z-image-turbo/ae.safetensors",
    val promptMode: PromptMode = PromptMode.TXT2IMG,
    val width: Int = 512,
    val height: Int = 512,
    val steps: Int = 8,
    val cfgScale: Float = 1.0f,
    val guidance: Float = 3.5f,
    val seed: Long = -1L,
    val sampler: String = "euler",
    val scheduler: String = "",
    val denoiseStrength: Float = 0.70f,
    val vaeTilingMode: VaeTilingMode = VaeTilingMode.AUTO,
    val vaeTileSize: Int = 256,
    val vaeTileOverlap: Float = 0.25f,
    val previewInterval: Int = 0,
    val diffusionBackend: String = "HTP0",
    val vaeBackend: String = "HTP0",
    val teBackend: String = "cpu",
    val streamDiffusionFromDisk: Boolean = true,
    val streamTeFromDisk: Boolean = true,
    val enableMmap: Boolean = false,
    val diffusionFlashAttn: Boolean = true,
    val vaeConvDirect: Boolean = true,
    val hmxI8Only: Boolean = true,
    val cpuThreads: Int = 4,
    val loraApplyMode: Int = 0,
    val loras: List<LoraEntry> = emptyList(),
    val autoAppendLoraTriggers: Boolean = true
) {
    fun activeLoras(): List<LoraEntry> = loras.filter { it.enabled && File(it.path).exists() }
    fun loraSummaryText(): String {
        if (loras.isEmpty()) return "No LoRAs queued · Baseline speed"
        val en = loras.filter { it.enabled }
        val miss = en.count { !File(it.path).exists() }
        if (en.isEmpty()) return "${loras.size} saved · 0 active · Baseline speed"
        val w = en.sumOf { it.strength.toDouble() }.toFloat()
        val wn = if (w > 1.35f) " · High weight" else ""
        val mn = if (miss > 0) " · $miss missing" else ""
        val th = if (en.size == 1) "~3.5x slower on HTP0" else "Expect slower HTP0 runs"
        return "${en.size} active · Σ ${String.format(Locale.US, "%.2f", w)}$wn$mn · $th"
    }
    fun buildBackendSpec(): String = "diffusion=$diffusionBackend,te=$teBackend,vae=$vaeBackend"

    fun buildParamsBackendSpec(): String {
        val parts = mutableListOf<String>()
        if (streamDiffusionFromDisk) parts += "diffusion=disk"
        if (streamTeFromDisk) parts += "te=disk"
        return parts.joinToString(",")
    }

    fun effectiveVaeTileSize(): Int = when (vaeTilingMode) {
        VaeTilingMode.OFF -> 0
        VaeTilingMode.ON -> (vaeTileSize.coerceIn(128, 512) / 8)
        VaeTilingMode.AUTO -> {
            if (modelProfile.isVideo || width > 512 || height > 512) {
                (vaeTileSize.coerceIn(128, 512) / 8)
            } else {
                0
            }
        }
    }

    fun vaeTilingStatusHint(): String {
        val eff = effectiveVaeTileSize()
        return if (eff == 0) {
            "Untiled · Faster (~9.5s at 512px)"
        } else {
            "Tiled (${eff}px) · Lower RAM, slower decode"
        }
    }
}

data class InvalidIssue(
    val id: String,
    val category: String,
    val description: String,
    val fileToDelete: File? = null
)

data class GuideEntry(
    val id: String,
    val category: String,
    val title: String,
    val summary: String,
    val impactTags: List<String>,
    val turnOnWhen: String,
    val turnOffWhen: String
)

object AionpuGuide {
    val entries: List<GuideEntry> = listOf(
        GuideEntry(
            id = "vae_tiling",
            category = "VAE & Resolution",
            title = "VAE Tiling (Auto / On / Off)",
            summary = "Slices the final pixel-decoding step into smaller overlapping tiles instead of decoding the full image in one pass.",
            impactTags = listOf("Lower RAM", "3x Slower Decode", "Prevents High-Res OOM"),
            turnOnWhen = "Rendering above 512x512 (768px, 1024px) or if VAE decode runs out of memory.",
            turnOffWhen = "Rendering at 512x512 on HTP0—untiled cuts decode from ~30s to ~9.5s with zero tile seams."
        ),
        GuideEntry(
            id = "hmx_i8only",
            category = "NPU & HMX",
            title = "INT8-Only HMX (GGML_HEXAGON_HMX_I8ONLY)",
            summary = "Forces Hexagon v73 HMX matrix units onto INT8 (W8A8) kernels and blocks broken FP16 HMX fallbacks.",
            impactTags = listOf("Required on v73", "Fixes Grey Output", "Restart Required"),
            turnOnWhen = "Always keep ON on Snapdragon 8s Gen 3 / Hexagon v73 to prevent all-zero grey renders.",
            turnOffWhen = "Only when testing newer silicon (v75/v79/v81) with verified FP16 HMX support."
        ),
        GuideEntry(
            id = "backend_routing",
            category = "NPU & HMX",
            title = "Per-Module Backend (HTP0 vs CPU)",
            summary = "Routes Diffusion (DiT), VAE, and Text Encoder independently to the Hexagon NPU or ARM CPU.",
            impactTags = listOf("Huge Speedup", "Reload Required"),
            turnOnWhen = "Use HTP0 for Diffusion and VAE, and CPU for Text Encoder (runs once in ~3.5s).",
            turnOffWhen = "Switch a single module to CPU only when troubleshooting model-specific NPU glitches."
        ),
        GuideEntry(
            id = "disk_streaming",
            category = "Memory & Storage",
            title = "Disk Weight Streaming & mmap",
            summary = "Streams model layers from UFS storage on demand instead of pinning all 6 GB of weights in RAM.",
            impactTags = listOf("Prevents App Kills", "Reload Required"),
            turnOnWhen = "Always recommended on 12 GB phones for Z-Image Turbo, FLUX, or Qwen models.",
            turnOffWhen = "Only on 16–24 GB devices if you want slightly faster repeat generations."
        ),
        GuideEntry(
            id = "diffusion_fa",
            category = "NPU & HMX",
            title = "Diffusion Flash Attention & VAE Direct Conv",
            summary = "Fuses attention and 2D convolutions to cut peak activation memory inside the NPU.",
            impactTags = listOf("Faster", "Lower Peak RAM", "Reload Required"),
            turnOnWhen = "Keep ON for normal generation—keeps HTP0 fast and avoids large intermediate buffers.",
            turnOffWhen = "Only if a custom checkpoint produces black frames or NaN artifacts."
        ),
        GuideEntry(
            id = "steps_cfg",
            category = "Sampling",
            title = "Steps, CFG Scale & Negative Prompts",
            summary = "Controls denoising iterations and prompt guidance strength. Distilled models run at CFG 1.0.",
            impactTags = listOf("Quality vs Speed", "Instant"),
            turnOnWhen = "Use 4 steps (~35s) for fast previews or 8 steps (~55s) for sharp Z-Image Turbo detail. Raise CFG above 1.0 only on non-distilled models.",
            turnOffWhen = "Keep CFG at 1.0 on Z-Image Turbo / FLUX.2 Klein—negative prompts are automatically skipped at CFG 1.0."
        ),
        GuideEntry(
            id = "maintenance",
            category = "Maintenance",
            title = "Clear Invalid & Reset All Defaults",
            summary = "Scans for truncated/missing model files, snapped dimension errors, and leftover temp caches without touching your saved Gallery images.",
            impactTags = listOf("Safe Cleanup", "Keeps Models Safe"),
            turnOnWhen = "Use Scan & Clear after interrupted downloads or crashes; use Reset Defaults to return to verified POCO F6 v73 settings.",
            turnOffWhen = "Reset preserves valid model paths so you never have to re-select working weights."
        )
    )
}

class SettingsStore(private val context: Context) {
    private val prefs = context.getSharedPreferences("aionpu_settings_v1", Context.MODE_PRIVATE)

    fun load(): EngineSettings {
        val def = EngineSettings()
        val profile = runCatching {
            DitModelProfile.valueOf(prefs.getString("modelProfile", def.modelProfile.name)!!)
        }.getOrDefault(def.modelProfile)
        val tiling = runCatching {
            VaeTilingMode.valueOf(prefs.getString("vaeTilingMode", def.vaeTilingMode.name)!!)
        }.getOrDefault(def.vaeTilingMode)
        val promptMode = runCatching {
            PromptMode.valueOf(prefs.getString("promptMode", def.promptMode.name)!!)
        }.getOrDefault(def.promptMode)

        return EngineSettings(
            modelProfile = profile,
            diffusionModelPath = prefs.getString("diffusionModelPath", def.diffusionModelPath) ?: def.diffusionModelPath,
            llmPath = prefs.getString("llmPath", def.llmPath) ?: def.llmPath,
            vaePath = prefs.getString("vaePath", def.vaePath) ?: def.vaePath,
            promptMode = promptMode,
            width = prefs.getInt("width", profile.defaultWidth),
            height = prefs.getInt("height", profile.defaultHeight),
            steps = prefs.getInt("steps", profile.defaultSteps),
            cfgScale = prefs.getFloat("cfgScale", profile.defaultCfg),
            guidance = prefs.getFloat("guidance", def.guidance),
            seed = prefs.getLong("seed", def.seed),
            sampler = prefs.getString("sampler", profile.defaultSampler) ?: profile.defaultSampler,
            scheduler = prefs.getString("scheduler", def.scheduler) ?: def.scheduler,
            denoiseStrength = prefs.getFloat("denoiseStrength", def.denoiseStrength),
            vaeTilingMode = tiling,
            vaeTileSize = prefs.getInt("vaeTileSize", def.vaeTileSize),
            vaeTileOverlap = prefs.getFloat("vaeTileOverlap", def.vaeTileOverlap),
            previewInterval = prefs.getInt("previewInterval", def.previewInterval),
            diffusionBackend = prefs.getString("diffusionBackend", def.diffusionBackend) ?: def.diffusionBackend,
            vaeBackend = prefs.getString("vaeBackend", def.vaeBackend) ?: def.vaeBackend,
            teBackend = prefs.getString("teBackend", def.teBackend) ?: def.teBackend,
            streamDiffusionFromDisk = prefs.getBoolean("streamDiffusionFromDisk", def.streamDiffusionFromDisk),
            streamTeFromDisk = prefs.getBoolean("streamTeFromDisk", def.streamTeFromDisk),
            enableMmap = prefs.getBoolean("enableMmap", def.enableMmap),
            diffusionFlashAttn = prefs.getBoolean("diffusionFlashAttn", def.diffusionFlashAttn),
            vaeConvDirect = prefs.getBoolean("vaeConvDirect", def.vaeConvDirect),
            hmxI8Only = prefs.getBoolean("hmxI8Only", def.hmxI8Only),
            cpuThreads = prefs.getInt("cpuThreads", def.cpuThreads),
            loraApplyMode = prefs.getInt("loraApplyMode", def.loraApplyMode),
            loras = decodeLoras(prefs.getString("loras_v1", "") ?: ""),
            autoAppendLoraTriggers = prefs.getBoolean("autoAppendLoraTriggers", def.autoAppendLoraTriggers)
        )
    }

    fun save(s: EngineSettings) {
        prefs.edit()
            .putString("modelProfile", s.modelProfile.name)
            .putString("diffusionModelPath", s.diffusionModelPath)
            .putString("llmPath", s.llmPath)
            .putString("vaePath", s.vaePath)
            .putString("promptMode", s.promptMode.name)
            .putInt("width", s.width)
            .putInt("height", s.height)
            .putInt("steps", s.steps)
            .putFloat("cfgScale", s.cfgScale)
            .putFloat("guidance", s.guidance)
            .putLong("seed", s.seed)
            .putString("sampler", s.sampler)
            .putString("scheduler", s.scheduler)
            .putFloat("denoiseStrength", s.denoiseStrength)
            .putString("vaeTilingMode", s.vaeTilingMode.name)
            .putInt("vaeTileSize", s.vaeTileSize)
            .putFloat("vaeTileOverlap", s.vaeTileOverlap)
            .putInt("previewInterval", s.previewInterval)
            .putString("diffusionBackend", s.diffusionBackend)
            .putString("vaeBackend", s.vaeBackend)
            .putString("teBackend", s.teBackend)
            .putBoolean("streamDiffusionFromDisk", s.streamDiffusionFromDisk)
            .putBoolean("streamTeFromDisk", s.streamTeFromDisk)
            .putBoolean("enableMmap", s.enableMmap)
            .putBoolean("diffusionFlashAttn", s.diffusionFlashAttn)
            .putBoolean("vaeConvDirect", s.vaeConvDirect)
            .putBoolean("hmxI8Only", s.hmxI8Only)
            .putInt("cpuThreads", s.cpuThreads)
            .putInt("loraApplyMode", s.loraApplyMode)
            .putString("loras_v1", encodeLoras(s.loras))
            .putBoolean("autoAppendLoraTriggers", s.autoAppendLoraTriggers)
            .apply()
    }

    fun resetToDefaults(keepValidPaths: Boolean = true): EngineSettings {
        val current = load()
        val defaults = EngineSettings(
            diffusionModelPath = if (keepValidPaths && isFileValid(current.diffusionModelPath, 10_000_000L))
                current.diffusionModelPath else EngineSettings().diffusionModelPath,
            llmPath = if (keepValidPaths && isFileValid(current.llmPath, 10_000_000L))
                current.llmPath else EngineSettings().llmPath,
            vaePath = if (keepValidPaths && isFileValid(current.vaePath, 1_000_000L))
                current.vaePath else EngineSettings().vaePath
        )
        save(defaults)
        return defaults
    }

    fun scanInvalidItems(current: EngineSettings): List<InvalidIssue> {
        val issues = mutableListOf<InvalidIssue>()

        if (current.diffusionModelPath.isNotBlank() && !isFileValid(current.diffusionModelPath, 10_000_000L)) {
            issues += InvalidIssue("bad_diff_path", "Model Path", "Diffusion model missing or truncated (<10 MB)")
        }
        if (current.llmPath.isNotBlank() && !isFileValid(current.llmPath, 10_000_000L)) {
            issues += InvalidIssue("bad_llm_path", "Model Path", "Text encoder missing or truncated (<10 MB)")
        }
        if (current.vaePath.isNotBlank() && !isFileValid(current.vaePath, 1_000_000L)) {
            issues += InvalidIssue("bad_vae_path", "Model Path", "VAE file missing or truncated (<1 MB)")
        }

        val snappedW = current.modelProfile.snapDimension(current.width)
        val snappedH = current.modelProfile.snapDimension(current.height)
        if (snappedW != current.width || snappedH != current.height) {
            issues += InvalidIssue(
                "bad_dims", "Resolution",
                "${current.width}x${current.height} is invalid for ${current.modelProfile.displayName} (will snap to ${snappedW}x${snappedH})"
            )
        }
        if (current.steps !in 1..50 || current.cfgScale !in 1.0f..20.0f) {
            issues += InvalidIssue("bad_params", "Sampling", "Steps or CFG out of valid range")
        }

        context.cacheDir.listFiles()?.forEach { f ->
            if (f.isFile && (f.length() == 0L || f.name.endsWith(".tmp") || f.name.endsWith(".log"))) {
                issues += InvalidIssue("tmp_${f.name}", "Temp Cache", "Stale temp/log file: ${f.name}", f)
            }
        }
        val onnxCopy = File(context.cacheDir, "selected_model.onnx")
        if (onnxCopy.exists() && onnxCopy.length() == 0L) {
            issues += InvalidIssue("bad_onnx", "ONNX Cache", "Empty cached .onnx copy", onnxCopy)
        }
        return issues
    }

    fun clearInvalidItems(current: EngineSettings, issues: List<InvalidIssue>): Pair<EngineSettings, String> {
        var fixed = current
        var deletedBytes = 0L
        var fixedCount = 0

        for (issue in issues) {
            when (issue.id) {
                "bad_diff_path" -> { fixed = fixed.copy(diffusionModelPath = ""); fixedCount++ }
                "bad_llm_path" -> { fixed = fixed.copy(llmPath = ""); fixedCount++ }
                "bad_vae_path" -> { fixed = fixed.copy(vaePath = ""); fixedCount++ }
                "bad_dims" -> {
                    fixed = fixed.copy(
                        width = fixed.modelProfile.snapDimension(fixed.width),
                        height = fixed.modelProfile.snapDimension(fixed.height)
                    )
                    fixedCount++
                }
                "bad_params" -> {
                    fixed = fixed.copy(
                        steps = fixed.steps.coerceIn(1, 50),
                        cfgScale = fixed.cfgScale.coerceIn(1.0f, 20.0f)
                    )
                    fixedCount++
                }
                else -> {
                    issue.fileToDelete?.let { f ->
                        deletedBytes += f.length()
                        if (f.delete()) fixedCount++
                    }
                }
            }
        }

        save(fixed)
        val mb = deletedBytes / (1024.0 * 1024.0)
        return fixed to "Cleaned $fixedCount invalid item(s) (freed %.1f MB)".format(mb)
    }

    fun loadLoraPresets(): List<LoraPreset> {
        val raw = prefs.getString("lora_presets_v1", "") ?: ""
        if (raw.isBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            val out = mutableListOf<LoraPreset>()
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val n = o.optString("name").trim()
                if (n.isEmpty()) continue
                val ea = o.optJSONArray("entries") ?: JSONArray()
                val es = mutableListOf<LoraEntry>()
                for (j in 0 until ea.length()) {
                    val eo = ea.getJSONObject(j)
                    val path = eo.optString("path")
                    if (path.isNotBlank()) es += LoraEntry(
                        path, eo.optDouble("strength", 0.75).toFloat(),
                        eo.optBoolean("enabled", true), eo.optString("triggerWord", "")
                    )
                }
                out += LoraPreset(n, es)
            }
            out
        }.getOrDefault(emptyList())
    }

    fun saveLoraPresets(presets: List<LoraPreset>) {
        val arr = JSONArray()
        presets.forEach { pr ->
            val ea = JSONArray()
            pr.entries.forEach { e ->
                ea.put(JSONObject().put("path", e.path).put("strength", e.strength.toDouble())
                    .put("enabled", e.enabled).put("triggerWord", sanitizeField(e.triggerWord)))
            }
            arr.put(JSONObject().put("name", pr.name.trim()).put("entries", ea))
        }
        prefs.edit().putString("lora_presets_v1", arr.toString()).apply()
    }

    private fun sanitizeField(v: String): String =
        v.replace("\n", " ").replace("\r", " ").replace("|", " ").trim()

    private fun encodeLoras(list: List<LoraEntry>): String =
        list.joinToString("\n") { "${if (it.enabled) 1 else 0}|${it.strength}|${sanitizeField(it.triggerWord)}|${it.path}" }

    private fun decodeLoras(raw: String): List<LoraEntry> =
        raw.lines().mapNotNull { line ->
            val q = line.split("|", limit = 4)
            when {
                q.size == 4 && q[3].isNotBlank() -> LoraEntry(q[3], q[1].toFloatOrNull() ?: 1.0f, q[0] == "1", q[2].trim())
                q.size == 3 && q[2].isNotBlank() -> LoraEntry(q[2], q[1].toFloatOrNull() ?: 1.0f, q[0] == "1", "")
                else -> null
            }
        }

    private fun isFileValid(path: String, minBytes: Long): Boolean {
        val f = File(path)
        return f.exists() && f.isFile && f.length() >= minBytes
    }
}
