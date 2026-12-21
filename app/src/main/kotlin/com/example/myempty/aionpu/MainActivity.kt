package com.example.myempty.aionpu

import android.net.Uri
import android.os.Bundle
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.example.myempty.aionpu.databinding.ActivityMainBinding
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var npuRunner: NpuRunner

    private val pickModelLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri != null) loadSelectedModel(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        npuRunner = NpuRunner(this)

        binding.btnPickModel.setOnClickListener {
            pickModelLauncher.launch(arrayOf("*/*"))
        }

        binding.btnBenchmark.setOnClickListener {
            runBenchmark()
        }
    }

    private fun loadSelectedModel(uri: Uri) {
        binding.btnPickModel.isEnabled = false
        binding.btnBenchmark.isEnabled = false
        appendLog("\nCopying model to app cache...")

        Thread {
            try {
                val cachedModel = File(cacheDir, "selected_model.onnx")
                contentResolver.openInputStream(uri)?.use { input ->
                    cachedModel.outputStream().use { output -> input.copyTo(output) }
                } ?: error("Could not read selected file.")

                runOnUiThread { appendLog("Compiling / loading on Hexagon v73 NPU...") }
                val result = npuRunner.loadModelOnNpu(cachedModel)

                runOnUiThread {
                    appendLog(result)
                    binding.btnPickModel.isEnabled = true
                    binding.btnBenchmark.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    appendLog("ERROR: ${e.message}")
                    binding.btnPickModel.isEnabled = true
                }
            }
        }.start()
    }

    private fun runBenchmark() {
        binding.btnBenchmark.isEnabled = false
        appendLog("\nRunning 10 NPU inferences...")

        Thread {
            try {
                val result = npuRunner.runBenchmark(10)
                runOnUiThread {
                    appendLog(result)
                    binding.btnBenchmark.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    appendLog("BENCHMARK ERROR: ${e.message}")
                    binding.btnBenchmark.isEnabled = true
                }
            }
        }.start()
    }

    private fun appendLog(line: String) {
        binding.tvLog.append("\n$line")
    }

    override fun onDestroy() {
        super.onDestroy()
        npuRunner.close()
    }
}
