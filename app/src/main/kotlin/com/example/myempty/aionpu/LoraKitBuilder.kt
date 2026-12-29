package com.example.myempty.aionpu

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.max
import kotlin.math.roundToInt

data class LoraKitResult(
    val zipFile: File, val imageCount: Int, val skippedCount: Int,
    val targetWidth: Int, val targetHeight: Int
)

object LoraKitBuilder {
    const val LORA_DIR = "/sdcard/AIONPU/loras"
    const val KIT_DIR = "/sdcard/AIONPU/lora_kits"
    private const val MIN_LORA_BYTES = 10_240L

    fun appendTriggers(prompt: String, loras: List<LoraEntry>, autoAppend: Boolean): String {
        if (!autoAppend) return prompt
        val base = prompt.trim()
        val lower = base.lowercase(Locale.US)
        val extras = loras.filter { it.enabled && File(it.path).exists() }
            .map { it.triggerWord.trim() }
            .filter { it.isNotEmpty() && !lower.contains(it.lowercase(Locale.US)) }
            .distinctBy { it.lowercase(Locale.US) }
        if (extras.isEmpty()) return prompt
        return if (base.isEmpty()) extras.joinToString(", ")
        else base + (if (base.endsWith(",")) " " else ", ") + extras.joinToString(", ")
    }

    fun importLoraFile(source: File, overwrite: Boolean = false): Result<File> = runCatching {
        require(source.exists() && source.isFile) { "Selected file does not exist." }
        require(source.extension.equals("safetensors", ignoreCase = true)) { "Only .safetensors supported." }
        require(source.length() >= MIN_LORA_BYTES) { "File too small (${source.length()} B)." }
        val dir = File(LORA_DIR).apply { mkdirs() }
        val clean = source.name.replace(Regex("[^A-Za-z0-9._-]"), "_")
        var dest = File(dir, clean)
        if (source.canonicalPath == dest.canonicalPath) return@runCatching dest
        if (dest.exists() && !overwrite) {
            val stem = clean.substringBeforeLast('.')
            var n = 2
            while (dest.exists()) { dest = File(dir, "${stem}_$n.safetensors"); n++ }
        }
        source.inputStream().use { inp -> dest.outputStream().use { out -> inp.copyTo(out, 64 * 1024) } }
        dest
    }

    fun buildDatasetZip(
        context: Context, imageUris: List<Uri>, kitName: String,
        triggerWord: String, baseCaption: String, targetWidth: Int, targetHeight: Int,
        onProgress: ((Int, Int) -> Unit)? = null
    ): Result<LoraKitResult> = runCatching {
        require(imageUris.isNotEmpty()) { "Select at least one panel image." }
        val safe = kitName.trim().replace(Regex("[^A-Za-z0-9._-]"), "_").trim('_')
            .ifEmpty { "custom_lora_${System.currentTimeMillis() / 1000}" }
        val trig = triggerWord.trim()
        require(trig.isNotEmpty()) { "Enter a trigger word." }
        val w = targetWidth.coerceIn(256, 1024)
        val h = targetHeight.coerceIn(256, 1024)
        val cap = listOf(trig, baseCaption.trim()).filter { it.isNotEmpty() }.joinToString(", ")
        val zipFile = File(File(KIT_DIR).apply { mkdirs() }, "$safe.zip")
        var added = 0; var skipped = 0
        try {
            ZipOutputStream(zipFile.outputStream().buffered()).use { zos ->
                imageUris.forEachIndexed { idx, uri ->
                    val bmp = decodeCenterCropped(context, uri, w, h)
                    if (bmp == null) skipped++ else try {
                        added++
                        val stem = String.format(Locale.US, "%03d", added)
                        val png = ByteArrayOutputStream().use { b ->
                            bmp.compress(Bitmap.CompressFormat.PNG, 100, b); b.toByteArray()
                        }
                        zos.putNextEntry(ZipEntry("$stem.png")); zos.write(png); zos.closeEntry()
                        zos.putNextEntry(ZipEntry("$stem.txt")); zos.write(cap.toByteArray(Charsets.UTF_8)); zos.closeEntry()
                    } finally { bmp.recycle() }
                    onProgress?.invoke(idx + 1, imageUris.size)
                }
                require(added > 0) { "No selected images could be decoded." }
                val meta = JSONObject().put("kit_name", safe).put("trigger_word", trig)
                    .put("base_caption", baseCaption.trim()).put("image_count", added)
                    .put("skipped_count", skipped).put("width", w).put("height", h)
                    .put("target_profile", "Z-Image Turbo")
                zos.putNextEntry(ZipEntry("dataset_info.json"))
                zos.write(meta.toString(2).toByteArray(Charsets.UTF_8)); zos.closeEntry()
                val note = "Kit: $safe\nTrigger: $trig\nBucket: ${w}x${h} ($added panels)\nTrain on PC/Colab/Kaggle, then import .safetensors into /sdcard/AIONPU/loras/.\n"
                zos.putNextEntry(ZipEntry("README_TRAIN.txt"))
                zos.write(note.toByteArray(Charsets.UTF_8)); zos.closeEntry()
            }
        } catch (t: Throwable) { zipFile.delete(); throw t }
        LoraKitResult(zipFile, added, skipped, w, h)
    }

    private fun decodeCenterCropped(context: Context, uri: Uri, tw: Int, th: Int): Bitmap? {
        val r = context.contentResolver
        val bo = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        r.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bo) } ?: return null
        if (bo.outWidth <= 0 || bo.outHeight <= 0) return null
        var s = 1
        while ((bo.outHeight / 2) / s >= th && (bo.outWidth / 2) / s >= tw) s *= 2
        val raw = r.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = max(1, s) })
        } ?: return null
        val ta = tw.toFloat() / th; val sa = raw.width.toFloat() / raw.height
        val cw: Int; val ch: Int; val cx: Int; val cy: Int
        if (sa > ta) { ch = raw.height; cw = (ch * ta).roundToInt().coerceIn(1, raw.width); cx = (raw.width - cw) / 2; cy = 0 }
        else { cw = raw.width; ch = (cw / ta).roundToInt().coerceIn(1, raw.height); cx = 0; cy = (raw.height - ch) / 2 }
        val crop = Bitmap.createBitmap(raw, cx, cy, cw, ch); if (crop !== raw) raw.recycle()
        val out = Bitmap.createScaledBitmap(crop, tw, th, true); if (out !== crop) crop.recycle()
        return out
    }
}
