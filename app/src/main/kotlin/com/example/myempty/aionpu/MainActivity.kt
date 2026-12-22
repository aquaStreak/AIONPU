package com.example.myempty.aionpu

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import java.io.File
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var btnPickModel: Button
    private lateinit var btnBenchmark: Button
    private lateinit var btnClassifyImage: Button
    private lateinit var ivPreview: ImageView
    private lateinit var scrollView: ScrollView
    private lateinit var tvLog: TextView

    private val executor = Executors.newSingleThreadExecutor()
    private var npuRunner: NpuRunner? = null
    private var isModelLoaded = false

    private val imageNetLabels: List<String> by lazy {
        try {
            assets.open("imagenet_classes.txt").bufferedReader().useLines { lines ->
                lines.filter { it.isNotBlank() }.toList()
            }
        } catch (e: Exception) {
            emptyList()
        }
    }

    private val pickModelLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            loadSelectedModel(uri)
        }
    }

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            classifySelectedImage(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        btnPickModel = findViewById(R.id.btnPickModel)
        btnBenchmark = findViewById(R.id.btnBenchmark)
        btnClassifyImage = findViewById(R.id.btnClassifyImage)
        ivPreview = findViewById(R.id.ivPreview)
        scrollView = findViewById(R.id.scrollView)
        tvLog = findViewById(R.id.tvLog)

        btnBenchmark.isEnabled = false
        btnClassifyImage.isEnabled = false
        tvLog.text = "Ready. Pick a quantized static-shape .onnx model."

        btnPickModel.setOnClickListener {
            pickModelLauncher.launch(arrayOf("*/*"))
        }

        btnBenchmark.setOnClickListener {
            runBenchmark()
        }

        btnClassifyImage.setOnClickListener {
            pickImageLauncher.launch("image/*")
        }
    }

    private fun getOrCreateRunner(): NpuRunner {
        return npuRunner ?: NpuRunner(applicationContext).also { npuRunner = it }
    }

    private fun loadSelectedModel(uri: Uri) {
        setBusy(true)
        appendLog("\nCopying model to app cache...")

        executor.execute {
            try {
                val targetFile = File(cacheDir, "selected_model.onnx")
                contentResolver.openInputStream(uri)?.use { input ->
                    targetFile.outputStream().use { output ->
                        input.copyTo(output)
                    }
                } ?: error("Could not read selected .onnx file.")

                runOnUiThread {
                    appendLog("Compiling / loading on Hexagon v73 NPU...")
                }

                val summary = getOrCreateRunner().loadModelOnNpu(targetFile)
                isModelLoaded = true

                runOnUiThread {
                    appendLog(summary)
                    setBusy(false)
                }
            } catch (e: Exception) {
                isModelLoaded = false
                runOnUiThread {
                    appendLog("ERROR: ${e.message}")
                    setBusy(false)
                }
            }
        }
    }

    private fun runBenchmark() {
        setBusy(true)
        appendLog("\nRunning 10 NPU inferences...")

        executor.execute {
            try {
                val result = getOrCreateRunner().runBenchmark(10)
                runOnUiThread {
                    appendLog(result)
                    setBusy(false)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    appendLog("ERROR: ${e.message}")
                    setBusy(false)
                }
            }
        }
    }

    private fun classifySelectedImage(uri: Uri) {
        setBusy(true)
        appendLog("\nClassifying selected image...")

        executor.execute {
            try {
                val labels = imageNetLabels
                if (labels.isEmpty()) {
                    error("Missing app/src/main/assets/imagenet_classes.txt")
                }

                val rawBitmap = decodeBitmapSafe(uri)
                val cropSize = minOf(rawBitmap.width, rawBitmap.height)
                val xOffset = (rawBitmap.width - cropSize) / 2
                val yOffset = (rawBitmap.height - cropSize) / 2
                val squareBitmap = Bitmap.createBitmap(
                    rawBitmap, xOffset, yOffset, cropSize, cropSize
                )
                if (squareBitmap !== rawBitmap) {
                    rawBitmap.recycle()
                }

                val result = getOrCreateRunner().classifyBitmap(squareBitmap, labels)

                runOnUiThread {
                    ivPreview.visibility = View.VISIBLE
                    ivPreview.setImageBitmap(squareBitmap)
                    appendLog(result)
                    setBusy(false)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    appendLog("ERROR: ${e.message}")
                    setBusy(false)
                }
            }
        }
    }

    private fun decodeBitmapSafe(uri: Uri): Bitmap {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val minDim = minOf(info.size.width, info.size.height)
                if (minDim > 512) {
                    decoder.setTargetSampleSize((minDim / 256).coerceAtLeast(1))
                }
            }
        } else {
            contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream)
            } ?: error("Failed to open image.")
        }
    }

    private fun setBusy(busy: Boolean) {
        btnPickModel.isEnabled = !busy
        btnBenchmark.isEnabled = !busy && isModelLoaded
        btnClassifyImage.isEnabled = !busy && isModelLoaded
    }

    private fun appendLog(line: String) {
        tvLog.append("\n$line")
        scrollView.post {
            scrollView.fullScroll(ScrollView.FOCUS_DOWN)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.execute {
            npuRunner?.close()
            npuRunner = null
        }
        executor.shutdown()
    }
}
