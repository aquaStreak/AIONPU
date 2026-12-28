package com.example.myempty.aionpu

import android.content.Context
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import java.io.File

object LocalFilePicker {
    fun show(
        context: Context,
        title: String,
        startDirPath: String,
        extensions: Set<String>,
        onPicked: (File) -> Unit
    ) {
        val start = File(startDirPath).takeIf { it.exists() && it.isDirectory }
            ?: File("/sdcard/AIONPU").apply { mkdirs() }
        browse(context, title, start, extensions, onPicked)
    }

    private fun browse(
        context: Context,
        title: String,
        dir: File,
        extensions: Set<String>,
        onPicked: (File) -> Unit
    ) {
        val entries = mutableListOf<Pair<String, File?>>()
        val parent = dir.parentFile
        if (parent != null && dir.absolutePath != "/sdcard" && dir.absolutePath != "/storage/emulated/0") {
            entries += "⬆ .. (${parent.name.ifEmpty { "/" }})" to parent
        }
        val children = dir.listFiles()?.sortedWith(
            compareBy<File> { !it.isDirectory }.thenBy { it.name.lowercase() }
        ).orEmpty()

        for (f in children) {
            if (f.isDirectory) {
                entries += "📁 ${f.name}/" to f
            } else if (extensions.any { f.name.endsWith(it, ignoreCase = true) }) {
                val mb = f.length() / (1024.0 * 1024.0)
                entries += "📄 ${f.name} (%.1f MB)".format(mb) to f
            }
        }

        if (entries.isEmpty()) {
            entries += "(No matching files here)" to null
        }

        val labels = entries.map { it.first }.toTypedArray()
        MaterialAlertDialogBuilder(context)
            .setTitle("$title\n${dir.absolutePath}")
            .setItems(labels) { _, which ->
                val target = entries[which].second ?: return@setItems
                if (target.isDirectory) {
                    browse(context, title, target, extensions, onPicked)
                } else {
                    onPicked(target)
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }
}
