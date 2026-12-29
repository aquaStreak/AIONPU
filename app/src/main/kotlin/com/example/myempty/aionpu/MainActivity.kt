package com.example.myempty.aionpu

import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.bottomnavigation.BottomNavigationView
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.card.MaterialCardView
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.snackbar.Snackbar
import com.google.android.material.switchmaterial.SwitchMaterial
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {

    private val npuExecutor = Executors.newSingleThreadExecutor()
    private lateinit var settingsStore: SettingsStore
    private lateinit var settings: EngineSettings
    private lateinit var ditManager: DitEngineManager

    private var npuRunner: NpuRunner? = null
    private var isOnnxLoaded = false
    private var isBusy = false
    private var isBindingUi = false

    private var initBitmap: Bitmap? = null
    private var lastGeneratedBitmap: Bitmap? = null

    private val samplers = listOf("euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "lcm")
    private val schedulers = listOf("", "discrete", "karras", "exponential", "ays")
    private val backends = listOf("HTP0", "cpu")
    private val tileSizes = listOf(128, 256, 384, 512)
    private val styleTags = listOf("photorealistic", "cinematic lighting", "anime style", "8k studio photo")

    // Navigation panels
    private lateinit var rootContainer: View
    private lateinit var panelGenerate: View
    private lateinit var panelClassify: View
    private lateinit var panelBenchmark: View
    private lateinit var panelSettings: View
    private lateinit var bottomNav: BottomNavigationView

    // Generate panel views
    private lateinit var bannerStoragePerm: MaterialCardView
    private lateinit var btnGrantStorage: MaterialButton
    private lateinit var spModelProfile: Spinner
    private lateinit var tvModelBadge: TextView
    private lateinit var cgResolutionPresets: ChipGroup
    private lateinit var btnCustomResToggle: MaterialButton
    private lateinit var layoutCustomRes: LinearLayout
    private lateinit var etCustomWidth: EditText
    private lateinit var etCustomHeight: EditText
    private lateinit var btnApplyCustomRes: MaterialButton
    private lateinit var toggleVaeTiling: MaterialButtonToggleGroup
    private lateinit var tvVaeTileHint: TextView
    private lateinit var togglePromptMode: MaterialButtonToggleGroup
    private lateinit var layoutImg2Img: LinearLayout
    private lateinit var ivInitThumb: ImageView
    private lateinit var btnPickInitImage: MaterialButton
    private lateinit var btnClearInitImage: MaterialButton
    private lateinit var tvDenoiseValue: TextView
    private lateinit var sbDenoise: SeekBar
    private lateinit var etPrompt: EditText
    private lateinit var cgStyleChips: ChipGroup
    private lateinit var tvNegHint: TextView
    private lateinit var etNegativePrompt: EditText
    private lateinit var tvStepsQuick: TextView
    private lateinit var sbStepsQuick: SeekBar
    private lateinit var tvCfgQuick: TextView
    private lateinit var sbCfgQuick: SeekBar
    private lateinit var etSeed: EditText
    private lateinit var btnRandomSeed: MaterialButton
    private lateinit var btnGenerate: MaterialButton
    private lateinit var btnCancelGen: MaterialButton
    private lateinit var btnSaveGen: MaterialButton
    private lateinit var progressGen: LinearProgressIndicator
    private lateinit var tvGenStatus: TextView
    private lateinit var ivGenOutput: ImageView
    private lateinit var tvGenLog: TextView

    // Classify & Benchmark views
    private lateinit var tvClassifyModelStatus: TextView
    private lateinit var btnClassifyPickModel: MaterialButton
    private lateinit var btnClassifyPickImage: MaterialButton
    private lateinit var ivClassifyPreview: ImageView
    private lateinit var tvClassifyLog: TextView
    private lateinit var tvBenchModelStatus: TextView
    private lateinit var btnBenchPickModel: MaterialButton
    private lateinit var btnBenchRun10x: MaterialButton
    private lateinit var btnBenchClearCache: MaterialButton
    private lateinit var tvBenchLog: TextView

    // Settings & Guide views
    private lateinit var toggleSettingsTab: MaterialButtonToggleGroup
    private lateinit var scrollControls: ScrollView
    private lateinit var scrollGuide: ScrollView
    private lateinit var containerGuideCards: LinearLayout
    private val guideCardViews = mutableMapOf<String, MaterialCardView>()
    private lateinit var etDiffPath: EditText
    private lateinit var etLlmPath: EditText
    private lateinit var etVaePath: EditText
    private lateinit var spSampler: Spinner
    private lateinit var spScheduler: Spinner
    private lateinit var tvTileSizeLabel: TextView
    private lateinit var sbTileSize: SeekBar
    private lateinit var tvPreviewIntLabel: TextView
    private lateinit var sbPreviewInt: SeekBar
    private lateinit var swHmxI8Only: SwitchMaterial
    private lateinit var spBackendDiff: Spinner
    private lateinit var spBackendVae: Spinner
    private lateinit var spBackendTe: Spinner
    private lateinit var swDiffFlashAttn: SwitchMaterial
    private lateinit var swVaeConvDirect: SwitchMaterial
    private lateinit var tvThreadsLabel: TextView
    private lateinit var sbThreads: SeekBar
    private lateinit var swStreamDiff: SwitchMaterial
    private lateinit var swStreamTe: SwitchMaterial
    private lateinit var swEnableMmap: SwitchMaterial

    private val imageNetLabels: List<String> by lazy {
        runCatching {
            assets.open("imagenet_classes.txt").bufferedReader().useLines { lines ->
                lines.filter { it.isNotBlank() }.toList()
            }
        }.getOrDefault(emptyList())
    }

    private val pickOnnxLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) loadOnnxModel(uri)
    }

    private val pickClassifyImgLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) classifyImage(uri)
    }

    private var pendingLoraKitCallback: ((List<Uri>) -> Unit)? = null

    private val pickLoraKitImagesLauncher = registerForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments()
    ) { uris ->
        val cb = pendingLoraKitCallback
        pendingLoraKitCallback = null
        if (uris.isNotEmpty()) cb?.invoke(uris)
    }

    private val pickInitImgLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            runCatching { decodeBitmapSafe(uri, 1024) }.onSuccess { bmp ->
                val old = initBitmap
                initBitmap = bmp
                ivInitThumb.setImageBitmap(bmp)
                old?.recycle()
                toastSnack("Init image loaded (${bmp.width}x${bmp.height})")
            }.onFailure { toastSnack("Failed to load image: ${it.message}") }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        settingsStore = SettingsStore(this)
        settings = settingsStore.load()
        ditManager = DitEngineManager(applicationContext)

        bindViews()
        setupModelBrowseButtons()
        setupLoraPickerButton()
        setupNavigation()
        setupGenerateArea()
        setupClassifyAndBenchmarkAreas()
        setupSettingsAndGuideArea()
        syncAllControlsFromSettings()
        refreshStorageBanner()
    }

    override fun onResume() {
        super.onResume()
        refreshStorageBanner()
    }

  private fun bindViews() {
    rootContainer = findViewById(R.id.rootContainer)
    panelGenerate = findViewById(R.id.panelGenerate)
    panelClassify = findViewById(R.id.panelClassify)
    panelBenchmark = findViewById(R.id.panelBenchmark)
    panelSettings = findViewById(R.id.panelSettings)
    bottomNav = findViewById(R.id.bottomNav)

    bannerStoragePerm = findViewById(R.id.bannerStoragePerm)
    btnGrantStorage = findViewById(R.id.btnGrantStorage)
    spModelProfile = findViewById(R.id.spModelProfile)
    tvModelBadge = findViewById(R.id.tvModelBadge)
    cgResolutionPresets = findViewById(R.id.cgResolutionPresets)
    btnCustomResToggle = findViewById(R.id.btnCustomResToggle)
    layoutCustomRes = findViewById(R.id.layoutCustomRes)
    etCustomWidth = findViewById(R.id.etCustomWidth)
    etCustomHeight = findViewById(R.id.etCustomHeight)
    btnApplyCustomRes = findViewById(R.id.btnApplyCustomRes)
    toggleVaeTiling = findViewById(R.id.toggleVaeTiling)
    tvVaeTileHint = findViewById(R.id.tvVaeTileHint)
    togglePromptMode = findViewById(R.id.togglePromptMode)
    layoutImg2Img = findViewById(R.id.layoutImg2Img)
    ivInitThumb = findViewById(R.id.ivInitThumb)
    btnPickInitImage = findViewById(R.id.btnPickInitImage)
    btnClearInitImage = findViewById(R.id.btnClearInitImage)
    tvDenoiseValue = findViewById(R.id.tvDenoiseValue)
    sbDenoise = findViewById(R.id.sbDenoise)
    etPrompt = findViewById(R.id.etPrompt)
    cgStyleChips = findViewById(R.id.cgStyleChips)
    tvNegHint = findViewById(R.id.tvNegHint)
    etNegativePrompt = findViewById(R.id.etNegativePrompt)
    tvStepsQuick = findViewById(R.id.tvStepsQuick)
    sbStepsQuick = findViewById(R.id.sbStepsQuick)
    tvCfgQuick = findViewById(R.id.tvCfgQuick)
    sbCfgQuick = findViewById(R.id.sbCfgQuick)
    etSeed = findViewById(R.id.etSeed)
    btnRandomSeed = findViewById(R.id.btnRandomSeed)
    btnGenerate = findViewById(R.id.btnGenerate)
    btnCancelGen = findViewById(R.id.btnCancelGen)
    btnSaveGen = findViewById(R.id.btnSaveGen)
    progressGen = findViewById(R.id.progressGen)
    tvGenStatus = findViewById(R.id.tvGenStatus)
    ivGenOutput = findViewById(R.id.ivGenOutput)
    tvGenLog = findViewById(R.id.tvGenLog)

    tvClassifyModelStatus = findViewById(R.id.tvClassifyModelStatus)
    btnClassifyPickModel = findViewById(R.id.btnClassifyPickModel)
    btnClassifyPickImage = findViewById(R.id.btnClassifyPickImage)
    ivClassifyPreview = findViewById(R.id.ivClassifyPreview)
    tvClassifyLog = findViewById(R.id.tvClassifyLog)
    tvBenchModelStatus = findViewById(R.id.tvBenchModelStatus)
    btnBenchPickModel = findViewById(R.id.btnBenchPickModel)
    btnBenchRun10x = findViewById(R.id.btnBenchRun10x)
    btnBenchClearCache = findViewById(R.id.btnBenchClearCache)
    tvBenchLog = findViewById(R.id.tvBenchLog)

    toggleSettingsTab = findViewById(R.id.toggleSettingsTab)
    scrollControls = findViewById(R.id.scrollControls)
    scrollGuide = findViewById(R.id.scrollGuide)
    containerGuideCards = findViewById(R.id.containerGuideCards)
    etDiffPath = findViewById(R.id.etDiffPath)
    etLlmPath = findViewById(R.id.etLlmPath)
    etVaePath = findViewById(R.id.etVaePath)
    spSampler = findViewById(R.id.spSampler)
    spScheduler = findViewById(R.id.spScheduler)
    tvTileSizeLabel = findViewById(R.id.tvTileSizeLabel)
    sbTileSize = findViewById(R.id.sbTileSize)
    tvPreviewIntLabel = findViewById(R.id.tvPreviewIntLabel)
    sbPreviewInt = findViewById(R.id.sbPreviewInt)
    swHmxI8Only = findViewById(R.id.swHmxI8Only)
    spBackendDiff = findViewById(R.id.spBackendDiff)
    spBackendVae = findViewById(R.id.spBackendVae)
    spBackendTe = findViewById(R.id.spBackendTe)
    swDiffFlashAttn = findViewById(R.id.swDiffFlashAttn)
    swVaeConvDirect = findViewById(R.id.swVaeConvDirect)
    tvThreadsLabel = findViewById(R.id.tvThreadsLabel)
    sbThreads = findViewById(R.id.sbThreads)
    swStreamDiff = findViewById(R.id.swStreamDiff)
    swStreamTe = findViewById(R.id.swStreamTe)
    swEnableMmap = findViewById(R.id.swEnableMmap)
}

private fun setupModelBrowseButtons() {
    findViewById<MaterialButton?>(R.id.btnBrowseDiff)?.setOnClickListener {
        LocalFilePicker.show(
            this,
            "Pick Diffusion Model",
            "/sdcard/AIONPU/models",
            setOf(".gguf", ".safetensors")
        ) { f ->
            etDiffPath.setText(f.absolutePath)
            persistSettingsFromForm()
        }
    }
    findViewById<MaterialButton?>(R.id.btnBrowseLlm)?.setOnClickListener {
        LocalFilePicker.show(
            this,
            "Pick Text Encoder",
            "/sdcard/AIONPU/models",
            setOf(".gguf", ".safetensors")
        ) { f ->
            etLlmPath.setText(f.absolutePath)
            persistSettingsFromForm()
        }
    }
    findViewById<MaterialButton?>(R.id.btnBrowseVae)?.setOnClickListener {
        LocalFilePicker.show(
            this,
            "Pick VAE",
            "/sdcard/AIONPU/models",
            setOf(".safetensors", ".gguf", ".pt")
        ) { f ->
            etVaePath.setText(f.absolutePath)
            persistSettingsFromForm()
        }
    }
}

    private fun setupLoraPickerButton() {
        val container = findViewById<LinearLayout?>(R.id.containerLoraRows) ?: return
        val emptyHint = findViewById<TextView?>(R.id.tvLoraEmptyHint) ?: return
        val swTriggers = findViewById<SwitchMaterial?>(R.id.swAutoLoraTriggers)

        swTriggers?.isChecked = settings.autoAppendLoraTriggers
        swTriggers?.setOnCheckedChangeListener { _, checked ->
            updateSettings(settings.copy(autoAppendLoraTriggers = checked))
        }

        rebuildLoraRows(container, emptyHint)

        findViewById<MaterialButton?>(R.id.btnAddLora)?.setOnClickListener {
            LocalFilePicker.show(this, "Pick LoRA", LoraKitBuilder.LORA_DIR, setOf(".safetensors")) { f ->
                addLoraUnique(f, container, emptyHint, "")
            }
        }
        findViewById<MaterialButton?>(R.id.btnImportLora)?.setOnClickListener {
            LocalFilePicker.show(this, "Import .safetensors", "/sdcard/Download", setOf(".safetensors")) { src ->
                showToastBar("Importing ${src.name}...")
                Thread {
                    val res = LoraKitBuilder.importLoraFile(src)
                    runOnUiThread {
                        res.onSuccess { dest ->
                            addLoraUnique(dest, container, emptyHint, "")
                            showToastBar("Imported ${dest.name}")
                        }.onFailure { err -> showToastBar("Import failed: ${err.message}") }
                    }
                }.start()
            }
        }
        findViewById<MaterialButton?>(R.id.btnLoraPresets)?.setOnClickListener {
            showLoraPresetsDialog(container, emptyHint)
        }
        findViewById<MaterialButton?>(R.id.btnLoraKit)?.setOnClickListener {
            pendingLoraKitCallback = { uris -> showLoraKitDialog(uris) }
            pickLoraKitImagesLauncher.launch(arrayOf("image/*"))
        }
    }

    private fun showToastBar(msg: String) {
        Snackbar.make(findViewById(android.R.id.content), msg, Snackbar.LENGTH_SHORT).show()
    }

    private fun updateLoraSummary() {
        findViewById<TextView?>(R.id.tvLoraSummary)?.text = settings.loraSummaryText()
    }

    private fun addLoraUnique(file: File, container: LinearLayout, emptyHint: TextView, trigger: String) {
        val canon = runCatching { file.canonicalPath }.getOrDefault(file.absolutePath)
        val exists = settings.loras.any {
            runCatching { File(it.path).canonicalPath }.getOrDefault(it.path) == canon
        }
        if (exists) {
            showToastBar("Already added: ${file.name}")
            return
        }
        val next = settings.loras + LoraEntry(file.absolutePath, 0.75f, true, trigger)
        updateSettings(settings.copy(loras = next))
        rebuildLoraRows(container, emptyHint)
    }

    private fun rebuildLoraRows(container: LinearLayout, emptyHint: TextView) {
        container.removeAllViews()
        emptyHint.visibility = if (settings.loras.isEmpty()) View.VISIBLE else View.GONE
        updateLoraSummary()
        val dp = resources.displayMetrics.density

        settings.loras.forEachIndexed { idx, entry ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundColor(ContextCompat.getColor(context, R.color.aionpu_surface_alt))
                val pad = (8 * dp).roundToInt()
                setPadding(pad, pad, pad, pad)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = (6 * dp).roundToInt() }
            }

            val missingTag = if (File(entry.path).exists()) "" else " [missing]"
            val top = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            val cb = SwitchMaterial(this).apply {
                text = "${entry.fileName()} (${String.format(Locale.US, "%.2f", entry.strength)})$missingTag"
                isChecked = entry.enabled
                setTextColor(ContextCompat.getColor(context, R.color.aionpu_text_primary))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                setOnCheckedChangeListener { _, checked ->
                    val next = settings.loras.toMutableList()
                    if (idx < next.size) {
                        next[idx] = next[idx].copy(enabled = checked)
                        updateSettings(settings.copy(loras = next))
                        updateLoraSummary()
                    }
                }
            }
            val btnRm = MaterialButton(this, null, android.R.attr.borderlessButtonStyle).apply {
                text = "×"
                setTextColor(ContextCompat.getColor(context, R.color.aionpu_danger))
                setOnClickListener {
                    val next = settings.loras.toMutableList()
                    if (idx < next.size) {
                        next.removeAt(idx)
                        updateSettings(settings.copy(loras = next))
                        rebuildLoraRows(container, emptyHint)
                    }
                }
            }
            top.addView(cb)
            top.addView(btnRm)

            val sb = SeekBar(this).apply {
                max = 150
                progress = (entry.strength * 100f).roundToInt().coerceIn(0, 150)
            }
            onSeekChanged(sb) { pr ->
                val w = pr / 100f
                cb.text = "${entry.fileName()} (${String.format(Locale.US, "%.2f", w)})$missingTag"
                val next = settings.loras.toMutableList()
                if (idx < next.size) {
                    next[idx] = next[idx].copy(strength = w)
                    updateSettings(settings.copy(loras = next))
                    updateLoraSummary()
                }
            }

            val trigTv = TextView(this).apply {
                text = if (entry.triggerWord.isBlank()) "Trigger: none · Tap to set"
                else "Trigger: ${entry.triggerWord} · Tap to edit"
                setTextColor(ContextCompat.getColor(context, R.color.aionpu_text_secondary))
                textSize = 11f
                setPadding(0, (4 * dp).roundToInt(), 0, 0)
                setOnClickListener { showEditLoraTriggerDialog(idx, container, emptyHint) }
            }

            row.addView(top)
            row.addView(sb)
            row.addView(trigTv)
            container.addView(row)
        }
    }

    private fun wrapDialogPad(v: View): LinearLayout {
        val pad = (16 * resources.displayMetrics.density).roundToInt()
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
            addView(v)
        }
    }

    private fun showEditLoraTriggerDialog(idx: Int, container: LinearLayout, emptyHint: TextView) {
        val entry = settings.loras.getOrNull(idx) ?: return
        val input = EditText(this).apply {
            hint = "e.g. mngink style"
            setText(entry.triggerWord)
            setSingleLine(true)
        }
        MaterialAlertDialogBuilder(this)
            .setTitle("Trigger word · ${entry.fileName()}")
            .setView(wrapDialogPad(input))
            .setPositiveButton("Save") { _, _ ->
                val next = settings.loras.toMutableList()
                if (idx < next.size) {
                    next[idx] = next[idx].copy(triggerWord = input.text.toString().trim())
                    updateSettings(settings.copy(loras = next))
                    rebuildLoraRows(container, emptyHint)
                }
            }
            .setNeutralButton("Clear") { _, _ ->
                val next = settings.loras.toMutableList()
                if (idx < next.size) {
                    next[idx] = next[idx].copy(triggerWord = "")
                    updateSettings(settings.copy(loras = next))
                    rebuildLoraRows(container, emptyHint)
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showLoraPresetsDialog(container: LinearLayout, emptyHint: TextView) {
        val store = SettingsStore(this)
        val presets = store.loadLoraPresets().toMutableList()
        val labels = mutableListOf("+ Save current stack as preset")
        presets.forEach { pr ->
            labels += "${pr.name} (${pr.entries.size} LoRA · ${pr.entries.count { it.enabled }} on)"
        }
        MaterialAlertDialogBuilder(this)
            .setTitle("LoRA Stack Presets")
            .setItems(labels.toTypedArray()) { _, which ->
                if (which == 0) {
                    if (settings.loras.isEmpty()) {
                        showToastBar("Add at least one LoRA first.")
                        return@setItems
                    }
                    val input = EditText(this).apply {
                        hint = "Preset name (e.g. Manga Ink)"
                        setSingleLine(true)
                    }
                    MaterialAlertDialogBuilder(this)
                        .setTitle("Save LoRA Preset")
                        .setView(wrapDialogPad(input))
                        .setPositiveButton("Save") { _, _ ->
                            val name = input.text.toString().trim()
                            if (name.isEmpty()) return@setPositiveButton
                            presets.removeAll { it.name.equals(name, ignoreCase = true) }
                            presets.add(0, LoraPreset(name, settings.loras.map { it.copy() }))
                            store.saveLoraPresets(presets)
                            showToastBar("Saved preset: $name")
                        }
                        .setNegativeButton("Cancel", null)
                        .show()
                } else {
                    val chosen = presets.getOrNull(which - 1) ?: return@setItems
                    MaterialAlertDialogBuilder(this)
                        .setTitle(chosen.name)
                        .setItems(arrayOf("Load stack", "Delete preset")) { _, act ->
                            if (act == 0) {
                                updateSettings(settings.copy(loras = chosen.entries.map { it.copy() }))
                                rebuildLoraRows(container, emptyHint)
                                showToastBar("Loaded preset: ${chosen.name}")
                            } else {
                                presets.removeAt(which - 1)
                                store.saveLoraPresets(presets)
                                showToastBar("Deleted preset: ${chosen.name}")
                            }
                        }
                        .setNegativeButton("Cancel", null)
                        .show()
                }
            }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun showLoraKitDialog(uris: List<Uri>) {
        if (uris.isEmpty()) return
        val pad = (16 * resources.displayMetrics.density).roundToInt()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
        }
        val info = TextView(this).apply {
            text = "Crops ${uris.size} panel(s) + writes .txt captions into /sdcard/AIONPU/lora_kits/ for PC/Colab/Kaggle training."
            setTextColor(ContextCompat.getColor(context, R.color.aionpu_text_secondary))
            textSize = 12f
        }
        val etName = EditText(this).apply { hint = "Kit name (e.g. manga_ink_v1)"; setSingleLine(true) }
        val etTrig = EditText(this).apply { hint = "Trigger word (e.g. mngink style)"; setSingleLine(true) }
        val etCap = EditText(this).apply { hint = "Base caption (optional, e.g. monochrome ink)" }
        val buckets = listOf(512 to 512, 512 to 768, 768 to 512, 768 to 768)
        val spinner = Spinner(this).apply {
            adapter = ArrayAdapter(context, android.R.layout.simple_spinner_dropdown_item, buckets.map { "${it.first}x${it.second}" })
            val i = buckets.indexOfFirst { it.first == settings.width && it.second == settings.height }
            setSelection(if (i >= 0) i else 1)
        }
        box.addView(info); box.addView(etName); box.addView(etTrig); box.addView(etCap); box.addView(spinner)

        MaterialAlertDialogBuilder(this)
            .setTitle("Build My LoRA Kit (${uris.size} panels)")
            .setView(box)
            .setPositiveButton("Build ZIP") { _, _ ->
                val (tw, th) = buckets[spinner.selectedItemPosition.coerceIn(0, buckets.lastIndex)]
                val name = etName.text.toString()
                val trig = etTrig.text.toString()
                val cap = etCap.text.toString()
                tvGenStatus.text = "Building LoRA kit (0/${uris.size})..."
                Thread {
                    val res = LoraKitBuilder.buildDatasetZip(this, uris, name, trig, cap, tw, th) { done, total ->
                        runOnUiThread { tvGenStatus.text = "Building LoRA kit ($done/$total)..." }
                    }
                    runOnUiThread {
                        res.onSuccess { out ->
                            tvGenStatus.text = "LoRA kit ready: ${out.zipFile.name} (${out.imageCount} imgs)"
                            MaterialAlertDialogBuilder(this)
                                .setTitle("LoRA Kit Exported")
                                .setMessage(
                                    "Saved: ${out.zipFile.absolutePath}\n" +
                                    "Panels: ${out.imageCount} (${out.targetWidth}x${out.targetHeight}), skipped: ${out.skippedCount}\n\n" +
                                    "Train on a PC or cloud GPU matching Z-Image Turbo, then bring the .safetensors back via Import."
                                )
                                .setPositiveButton("OK", null)
                                .show()
                        }.onFailure { err ->
                            tvGenStatus.text = "LoRA kit failed: ${err.message}"
                            showToastBar("Kit error: ${err.message}")
                        }
                    }
                }.start()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun setupNavigation() {
        bottomNav.setOnItemSelectedListener { item ->
            panelGenerate.visibility = if (item.itemId == R.id.nav_generate) View.VISIBLE else View.GONE
            panelClassify.visibility = if (item.itemId == R.id.nav_classify) View.VISIBLE else View.GONE
            panelBenchmark.visibility = if (item.itemId == R.id.nav_benchmark) View.VISIBLE else View.GONE
            panelSettings.visibility = if (item.itemId == R.id.nav_settings) View.VISIBLE else View.GONE
            true
        }
    }

    private fun setupGenerateArea() {
        btnGrantStorage.setOnClickListener {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val intent = Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION).apply {
                    data = Uri.parse("package:$packageName")
                }
                startActivity(intent)
            }
        }

        val profileNames = DitModelProfile.entries.map { it.displayName }
        spModelProfile.adapter = darkSpinnerAdapter(profileNames)
        spModelProfile.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, pos: Int, id: Long) {
                if (isBindingUi) return
                val picked = DitModelProfile.entries[pos]
                if (picked != settings.modelProfile) {
                    updateSettings(
                        settings.copy(
                            modelProfile = picked,
                            width = picked.defaultWidth,
                            height = picked.defaultHeight,
                            steps = picked.defaultSteps,
                            cfgScale = picked.defaultCfg,
                            sampler = picked.defaultSampler
                        )
                    )
                    syncAllControlsFromSettings()
                    toastSnack("Switched to ${picked.displayName} defaults")
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        btnCustomResToggle.setOnClickListener {
            layoutCustomRes.visibility = if (layoutCustomRes.visibility == View.VISIBLE) View.GONE else View.VISIBLE
            etCustomWidth.setText(settings.width.toString())
            etCustomHeight.setText(settings.height.toString())
        }

        btnApplyCustomRes.setOnClickListener {
            val rawW = etCustomWidth.text.toString().toIntOrNull() ?: settings.width
            val rawH = etCustomHeight.text.toString().toIntOrNull() ?: settings.height
            val snappedW = settings.modelProfile.snapDimension(rawW)
            val snappedH = settings.modelProfile.snapDimension(rawH)
            updateSettings(settings.copy(width = snappedW, height = snappedH))
            etCustomWidth.setText(snappedW.toString())
            etCustomHeight.setText(snappedH.toString())
            rebuildResolutionChips()
            updateVaeTileHint()
            toastSnack("Resolution snapped to ${snappedW}x${snappedH} (${settings.modelProfile.snapMultiple}px step)")
        }

        toggleVaeTiling.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (isBindingUi || !isChecked) return@addOnButtonCheckedListener
            val mode = when (checkedId) {
                R.id.btnTileOn -> VaeTilingMode.ON
                R.id.btnTileOff -> VaeTilingMode.OFF
                else -> VaeTilingMode.AUTO
            }
            updateSettings(settings.copy(vaeTilingMode = mode))
            updateVaeTileHint()
        }

        findViewById<ImageButton>(R.id.btnHelpVaeTile).setOnClickListener { openGuideEntry("vae_tiling") }

        togglePromptMode.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (isBindingUi || !isChecked) return@addOnButtonCheckedListener
            val mode = if (checkedId == R.id.btnModeImg2Img) PromptMode.IMG2IMG else PromptMode.TXT2IMG
            updateSettings(settings.copy(promptMode = mode))
            layoutImg2Img.visibility = if (mode == PromptMode.IMG2IMG) View.VISIBLE else View.GONE
        }

        btnPickInitImage.setOnClickListener { pickInitImgLauncher.launch("image/*") }
        btnClearInitImage.setOnClickListener {
            ivInitThumb.setImageDrawable(null)
            initBitmap?.recycle()
            initBitmap = null
            toastSnack("Cleared init image")
        }

        onSeekChanged(sbDenoise) { p ->
            val v = (5 + p) / 100f
            tvDenoiseValue.text = "Denoise Strength: %.2f".format(v)
            if (!isBindingUi) updateSettings(settings.copy(denoiseStrength = v))
        }

        findViewById<ImageButton>(R.id.btnClearPromptArea).setOnClickListener {
            etPrompt.setText("")
            etNegativePrompt.setText("")
            etSeed.setText("-1")
            ivInitThumb.setImageDrawable(null)
            initBitmap?.recycle()
            initBitmap = null
            updateSettings(settings.copy(seed = -1L))
            toastSnack("Cleared prompt, negative prompt, init image & seed")
        }

        styleTags.forEach { tag ->
            val chip = Chip(this).apply {
                text = "+ $tag"
                isCheckable = false
                setTextColor(ContextCompat.getColor(context, R.color.aionpu_text_primary))
                chipBackgroundColor = ColorStateList.valueOf(ContextCompat.getColor(context, R.color.aionpu_surface_alt))
                setOnClickListener {
                    val cur = etPrompt.text.toString().trim()
                    val next = if (cur.isEmpty()) tag else "$cur, $tag"
                    etPrompt.setText(next)
                    etPrompt.setSelection(next.length)
                }
            }
            cgStyleChips.addView(chip)
        }

        onSeekChanged(sbStepsQuick) { p ->
            val steps = (p + 1).coerceIn(1, 50)
            tvStepsQuick.text = "Steps: $steps"
            if (!isBindingUi) updateSettings(settings.copy(steps = steps))
        }

        onSeekChanged(sbCfgQuick) { p ->
            val cfg = 1.0f + p / 10f
            tvCfgQuick.text = "CFG Scale: %.1f".format(cfg)
            updateNegativeHint(cfg)
            if (!isBindingUi) updateSettings(settings.copy(cfgScale = cfg))
        }

        btnRandomSeed.setOnClickListener {
            etSeed.setText("-1")
            updateSettings(settings.copy(seed = -1L))
        }

        btnGenerate.setOnClickListener { startGeneration() }
        btnCancelGen.setOnClickListener {
            ditManager.cancel()
            tvGenStatus.text = "Cancelling after current step..."
        }
        btnSaveGen.setOnClickListener {
            val bmp = lastGeneratedBitmap ?: return@setOnClickListener
            runCatching { ditManager.saveBitmapToGallery(bmp) }
                .onSuccess { path -> toastSnack("Saved to $path") }
                .onFailure { err -> toastSnack("Save failed: ${err.message}") }
        }
    }

        private fun setupClassifyAndBenchmarkAreas() {
        val openOnnx = View.OnClickListener { pickOnnxLauncher.launch(arrayOf("*/*")) }
        btnClassifyPickModel.setOnClickListener(openOnnx)
        btnBenchPickModel.setOnClickListener(openOnnx)
        btnClassifyPickImage.setOnClickListener { pickClassifyImgLauncher.launch("image/*") }
        btnBenchRun10x.setOnClickListener { runOnnxBenchmark() }
        btnBenchClearCache.setOnClickListener {
            npuExecutor.execute {
                getOrCreateOnnxRunner().clearContextCache()
                runOnUiThread {
                    tvBenchLog.append("\nCleared QNN compiled context cache.")
                    toastSnack("QNN context cache cleared")
                }
            }
        }
    }

    private fun setupSettingsAndGuideArea() {
        toggleSettingsTab.check(R.id.btnTabControls)
        toggleSettingsTab.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            val showGuide = checkedId == R.id.btnTabGuide
            scrollControls.visibility = if (showGuide) View.GONE else View.VISIBLE
            scrollGuide.visibility = if (showGuide) View.VISIBLE else View.GONE
        }

        findViewById<MaterialButton>(R.id.btnAutoFillZImage).setOnClickListener {
            val base = "/sdcard/AIONPU/models/z-image-turbo"
            etDiffPath.setText("$base/z_image_turbo-Q4_0.gguf")
            etLlmPath.setText("$base/Qwen3-4B-Instruct-2507-Q4_0.gguf")
            etVaePath.setText("$base/ae.safetensors")
            persistSettingsFromForm()
            toastSnack("Auto-filled Z-Image Turbo paths")
        }

        spSampler.adapter = darkSpinnerAdapter(samplers)
        spScheduler.adapter = darkSpinnerAdapter(schedulers.map { it.ifEmpty { "model default" } })
        spBackendDiff.adapter = darkSpinnerAdapter(backends)
        spBackendVae.adapter = darkSpinnerAdapter(backends)
        spBackendTe.adapter = darkSpinnerAdapter(backends)

        onSeekChanged(sbTileSize) { p ->
            val px = tileSizes[p.coerceIn(0, tileSizes.lastIndex)]
            tvTileSizeLabel.text = "VAE Tile Size (when tiled): ${px}px"
            if (!isBindingUi) {
                updateSettings(settings.copy(vaeTileSize = px))
                updateVaeTileHint()
            }
        }

        onSeekChanged(sbPreviewInt) { p ->
            tvPreviewIntLabel.text = if (p == 0) "Live Step Preview Interval: Off (0)" else "Live Step Preview: every $p step(s)"
            if (!isBindingUi) updateSettings(settings.copy(previewInterval = p))
        }

        onSeekChanged(sbThreads) { p ->
            val t = p + 1
            tvThreadsLabel.text = "CPU Threads: $t"
            if (!isBindingUi) updateSettings(settings.copy(cpuThreads = t))
        }

        findViewById<ImageButton>(R.id.btnHelpSampling).setOnClickListener { openGuideEntry("steps_cfg") }
        findViewById<ImageButton>(R.id.btnHelpHmx).setOnClickListener { openGuideEntry("hmx_i8only") }
        findViewById<ImageButton>(R.id.btnHelpBackend).setOnClickListener { openGuideEntry("backend_routing") }
        findViewById<ImageButton>(R.id.btnHelpFa).setOnClickListener { openGuideEntry("diffusion_fa") }
        findViewById<ImageButton>(R.id.btnHelpMemory).setOnClickListener { openGuideEntry("disk_streaming") }
        findViewById<ImageButton>(R.id.btnHelpMaint).setOnClickListener { openGuideEntry("maintenance") }

        findViewById<MaterialButton>(R.id.btnApplyReloadEngine).setOnClickListener {
            val prevHmx = settings.hmxI8Only
            persistSettingsFromForm()
            reloadDitContext()
            if (prevHmx != settings.hmxI8Only) {
                toastSnack("Context reloaded. Restart app for HMX INT8 env change to take effect.")
            }
        }

        findViewById<MaterialButton>(R.id.btnScanClearInvalid).setOnClickListener {
            persistSettingsFromForm()
            val issues = settingsStore.scanInvalidItems(settings)
            if (issues.isEmpty()) {
                toastSnack("All checks passed · no invalid items found.")
                return@setOnClickListener
            }
            val msg = issues.joinToString("\n\n") { "• [${it.category}]${it.description}" }
            MaterialAlertDialogBuilder(this)
                .setTitle("Found ${issues.size} Invalid Item(s)")
                .setMessage(msg)
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Clear All") { _, _ ->
                    val (cleaned, summary) = settingsStore.clearInvalidItems(settings, issues)
                    settings = cleaned
                    syncAllControlsFromSettings()
                    toastSnack(summary)
                }
                .show()
        }

        findViewById<MaterialButton>(R.id.btnResetDefaults).setOnClickListener {
            MaterialAlertDialogBuilder(this)
                .setTitle("Reset All Settings?")
                .setMessage("Restores verified POCO F6 (Hexagon v73) defaults for NPU, VAE tiling, and generation. Valid model paths and saved Gallery images stay untouched.")
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Reset") { _, _ ->
                    settings = settingsStore.resetToDefaults(keepValidPaths = true)
                    syncAllControlsFromSettings()
                    Snackbar.make(rootContainer, "Restored verified v73 defaults", Snackbar.LENGTH_LONG)
                        .setAction("Reload Engine") { reloadDitContext() }
                        .show()
                }
                .show()
        }

        buildGuideCards()
    }

    private fun buildGuideCards() {
        containerGuideCards.removeAllViews()
        guideCardViews.clear()
        val dp = resources.displayMetrics.density

        for (entry in AionpuGuide.entries) {
            val card = MaterialCardView(this).apply {
                setCardBackgroundColor(ContextCompat.getColor(context, R.color.aionpu_surface))
                radius = 12 * dp
                strokeWidth = (1 * dp).roundToInt()
                strokeColor = ContextCompat.getColor(context, R.color.aionpu_stroke)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = (10 * dp).roundToInt() }
            }
            val body = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                val p = (12 * dp).roundToInt()
                setPadding(p, p, p, p)
            }
            fun addLine(text: String, colorRes: Int, sizeSp: Float, bold: Boolean = false, topDp: Int = 4) {
                val tv = TextView(this).apply {
                    this.text = text
                    setTextColor(ContextCompat.getColor(context, colorRes))
                    textSize = sizeSp
                    if (bold) setTypeface(null, android.graphics.Typeface.BOLD)
                    layoutParams = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT
                    ).apply { topMargin = (topDp * dp).roundToInt() }
                }
                body.addView(tv)
            }
            addLine(entry.category.uppercase(), R.color.aionpu_accent, 11f, true, 0)
            addLine(entry.title, R.color.aionpu_text_primary, 15f, true, 2)
            addLine(entry.summary, R.color.aionpu_text_primary, 13f, false, 6)
            addLine("Impact: ${entry.impactTags.joinToString(" · ")}", R.color.aionpu_accent, 12f, false, 6)
            addLine("Turn ON when: ${entry.turnOnWhen}", R.color.aionpu_success, 12f, false, 6)
            addLine("Turn OFF when: ${entry.turnOffWhen}", R.color.aionpu_text_secondary, 12f, false, 4)

            card.addView(body)
            containerGuideCards.addView(card)
            guideCardViews[entry.id] = card
        }
    }

    private fun openGuideEntry(id: String) {
        bottomNav.selectedItemId = R.id.nav_settings
        toggleSettingsTab.check(R.id.btnTabGuide)
        scrollGuide.post {
            val target = guideCardViews[id] ?: return@post
            scrollGuide.smoothScrollTo(0, target.top)
            target.strokeColor = ContextCompat.getColor(this, R.color.aionpu_accent)
            target.postDelayed({
                target.strokeColor = ContextCompat.getColor(this, R.color.aionpu_stroke)
            }, 1800)
        }
    }
        private fun syncAllControlsFromSettings() {
        isBindingUi = true
        try {
            spModelProfile.setSelection(DitModelProfile.entries.indexOf(settings.modelProfile))
            tvModelBadge.text = "${settings.modelProfile.displayName} · Snap ${settings.modelProfile.snapMultiple}px · Default CFG ${settings.modelProfile.defaultCfg}"
            rebuildResolutionChips()

            val tileBtnId = when (settings.vaeTilingMode) {
                VaeTilingMode.AUTO -> R.id.btnTileAuto
                VaeTilingMode.ON -> R.id.btnTileOn
                VaeTilingMode.OFF -> R.id.btnTileOff
            }
            toggleVaeTiling.check(tileBtnId)
            updateVaeTileHint()

            togglePromptMode.check(
                if (settings.promptMode == PromptMode.IMG2IMG) R.id.btnModeImg2Img else R.id.btnModeTxt2Img
            )
            layoutImg2Img.visibility = if (settings.promptMode == PromptMode.IMG2IMG) View.VISIBLE else View.GONE
            sbDenoise.progress = ((settings.denoiseStrength * 100f).roundToInt() - 5).coerceIn(0, 95)
            tvDenoiseValue.text = "Denoise Strength: %.2f".format(settings.denoiseStrength)

            sbStepsQuick.progress = (settings.steps - 1).coerceIn(0, 49)
            tvStepsQuick.text = "Steps: ${settings.steps}"
            sbCfgQuick.progress = ((settings.cfgScale - 1.0f) * 10f).roundToInt().coerceIn(0, 190)
            tvCfgQuick.text = "CFG Scale: %.1f".format(settings.cfgScale)
            updateNegativeHint(settings.cfgScale)
            etSeed.setText(settings.seed.toString())

            etDiffPath.setText(settings.diffusionModelPath)
            etLlmPath.setText(settings.llmPath)
            etVaePath.setText(settings.vaePath)
            spSampler.setSelection(samplers.indexOf(settings.sampler).coerceAtLeast(0))
            spScheduler.setSelection(schedulers.indexOf(settings.scheduler).coerceAtLeast(0))
            val tileIdx = tileSizes.indexOf(settings.vaeTileSize).coerceAtLeast(1)
            sbTileSize.progress = tileIdx
            tvTileSizeLabel.text = "VAE Tile Size (when tiled): ${tileSizes[tileIdx]}px"
            sbPreviewInt.progress = settings.previewInterval.coerceIn(0, 4)
            tvPreviewIntLabel.text = if (settings.previewInterval == 0)
                "Live Step Preview Interval: Off (0)" else "Live Step Preview: every ${settings.previewInterval} step(s)"
            swHmxI8Only.isChecked = settings.hmxI8Only
            spBackendDiff.setSelection(backends.indexOf(settings.diffusionBackend).coerceAtLeast(0))
            spBackendVae.setSelection(backends.indexOf(settings.vaeBackend).coerceAtLeast(0))
            spBackendTe.setSelection(backends.indexOf(settings.teBackend).coerceAtLeast(0))
            swDiffFlashAttn.isChecked = settings.diffusionFlashAttn
            swVaeConvDirect.isChecked = settings.vaeConvDirect
            sbThreads.progress = (settings.cpuThreads - 1).coerceIn(0, 7)
            tvThreadsLabel.text = "CPU Threads: ${settings.cpuThreads}"
            swStreamDiff.isChecked = settings.streamDiffusionFromDisk
            swStreamTe.isChecked = settings.streamTeFromDisk
            swEnableMmap.isChecked = settings.enableMmap
        } finally {
            isBindingUi = false
        }
    }

    private fun persistSettingsFromForm() {
        val seedParsed = etSeed.text.toString().toLongOrNull() ?: -1L
        val updated = settings.copy(
            diffusionModelPath = etDiffPath.text.toString().trim(),
            llmPath = etLlmPath.text.toString().trim(),
            vaePath = etVaePath.text.toString().trim(),
            sampler = samplers[spSampler.selectedItemPosition.coerceIn(0, samplers.lastIndex)],
            scheduler = schedulers[spScheduler.selectedItemPosition.coerceIn(0, schedulers.lastIndex)],
            hmxI8Only = swHmxI8Only.isChecked,
            diffusionBackend = backends[spBackendDiff.selectedItemPosition.coerceIn(0, backends.lastIndex)],
            vaeBackend = backends[spBackendVae.selectedItemPosition.coerceIn(0, backends.lastIndex)],
            teBackend = backends[spBackendTe.selectedItemPosition.coerceIn(0, backends.lastIndex)],
            diffusionFlashAttn = swDiffFlashAttn.isChecked,
            vaeConvDirect = swVaeConvDirect.isChecked,
            streamDiffusionFromDisk = swStreamDiff.isChecked,
            streamTeFromDisk = swStreamTe.isChecked,
            enableMmap = swEnableMmap.isChecked,
            seed = seedParsed
        )
        updateSettings(updated)
    }

    private fun rebuildResolutionChips() {
        cgResolutionPresets.removeAllViews()
        var matched = false
        for ((w, h) in settings.modelProfile.presets) {
            val chip = Chip(this).apply {
                text = "${w}x${h}"
                isCheckable = true
                setTextColor(ContextCompat.getColor(context, R.color.aionpu_text_primary))
                chipBackgroundColor = ColorStateList.valueOf(ContextCompat.getColor(context, R.color.aionpu_surface_alt))
                chipStrokeWidth = 2f
                chipStrokeColor = ColorStateList.valueOf(ContextCompat.getColor(context, R.color.aionpu_accent))
                if (w == settings.width && h == settings.height) {
                    isChecked = true
                    matched = true
                }
                setOnClickListener {
                    updateSettings(settings.copy(width = w, height = h))
                    updateVaeTileHint()
                }
            }
            cgResolutionPresets.addView(chip)
        }
        if (!matched) {
            val customChip = Chip(this).apply {
                text = "${settings.width}x${settings.height} (Custom)"
                isCheckable = true
                isChecked = true
                setTextColor(ContextCompat.getColor(context, R.color.aionpu_accent))
                chipBackgroundColor = ColorStateList.valueOf(ContextCompat.getColor(context, R.color.aionpu_surface_alt))
            }
            cgResolutionPresets.addView(customChip)
        }
    }

    private fun updateVaeTileHint() {
        tvVaeTileHint.text = "${settings.width}x${settings.height} ->${settings.vaeTilingStatusHint()}"
    }

    private fun updateNegativeHint(cfg: Float) {
        val active = cfg > 1.01f
        etNegativePrompt.isEnabled = active
        etNegativePrompt.alpha = if (active) 1.0f else 0.45f
        tvNegHint.text = if (active) {
            "Negative Prompt (active at CFG %.1f)".format(cfg)
        } else {
            "Negative Prompt (disabled at CFG 1.0 for distilled models)"
        }
    }
            private fun startGeneration() {
        if (isBusy) return
        persistSettingsFromForm()
        val prompt = etPrompt.text.toString().trim()
        if (prompt.isEmpty()) {
            toastSnack("Enter a prompt first.")
            return
        }
        if (settings.promptMode == PromptMode.IMG2IMG && initBitmap == null) {
            toastSnack("Pick an Init Image or switch to Text to Image.")
            return
        }

        val neg = etNegativePrompt.text.toString().trim()
        val snapSettings = settings
        val initCopy = initBitmap

        setBusyState(true, generating = true)
        progressGen.visibility = View.VISIBLE
        progressGen.isIndeterminate = true
        tvGenStatus.text = "Preparing Hexagon v73 engine..."
        tvGenLog.text = "Starting ${snapSettings.width}x${snapSettings.height} · ${snapSettings.steps} steps · ${snapSettings.vaeTilingStatusHint()}"

        npuExecutor.execute {
            val t0 = System.currentTimeMillis()
            try {
                // Release QNN ONNX session before running DiT on HTP0
                npuRunner?.close()
                npuRunner = null
                isOnnxLoaded = false

                val ctxMsg = ditManager.ensureContextReady(snapSettings)
                runOnUiThread {
                    tvGenStatus.text = "$ctxMsg · Generating..."
                    appendGenLog(ctxMsg)
                }

                val listener = object : DitListener {
                    override fun onProgress(step: Int, totalSteps: Int, stepSeconds: Float): Boolean {
                        runOnUiThread {
                            if (totalSteps > 0) {
                                progressGen.isIndeterminate = false
                                progressGen.max = totalSteps
                                progressGen.progress = step
                                tvGenStatus.text = "Sampling step $step / $totalSteps (%.2fs)".format(stepSeconds)
                            } else {
                                progressGen.isIndeterminate = true
                                tvGenStatus.text = "Encoding prompt / Decoding VAE on NPU..."
                            }
                        }
                        return true
                    }

                    override fun onPreview(step: Int, argbPixels: IntArray, width: Int, height: Int) {
                        val preview = Bitmap.createBitmap(argbPixels, width, height, Bitmap.Config.ARGB_8888)
                        runOnUiThread {
                            ivGenOutput.visibility = View.VISIBLE
                            ivGenOutput.setImageBitmap(preview)
                        }
                    }

                    override fun onLog(level: Int, message: String) {
                        if (level >= 2 || message.contains("HTP0") || message.contains("decoded") || message.contains("sampling")) {
                            runOnUiThread { appendGenLog(message.trim()) }
                        }
                    }
                }

                val finalPrompt = LoraKitBuilder.appendTriggers(prompt, snapSettings.loras, snapSettings.autoAppendLoraTriggers)
                if (finalPrompt != prompt) {
                    runOnUiThread { appendGenLog("LoRA trigger prompt: $finalPrompt") }
                }
                val result = ditManager.generate(snapSettings, finalPrompt, neg, initCopy, listener)
                val elapsed = (System.currentTimeMillis() - t0) / 1000.0
                val bmp = result.toBitmap()

                runOnUiThread {
                    progressGen.visibility = View.GONE
                    setBusyState(false, generating = false)
                    if (bmp != null) {
                        val old = lastGeneratedBitmap
                        lastGeneratedBitmap = bmp
                        ivGenOutput.visibility = View.VISIBLE
                        ivGenOutput.setImageBitmap(bmp)
                        old?.recycle()
                        btnSaveGen.visibility = View.VISIBLE
                        tvGenStatus.text = "Done in %.1fs (%dx%d)".format(elapsed, bmp.width, bmp.height)
                        appendGenLog("Completed in %.2fs".format(elapsed))
                    } else {
                        tvGenStatus.text = "Failed: ${result.error ?: "Unknown error"}"
                        appendGenLog("ERROR: ${result.error}")
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    progressGen.visibility = View.GONE
                    setBusyState(false, generating = false)
                    tvGenStatus.text = "Error: ${e.message}"
                    appendGenLog("ERROR: ${e.message}")
                }
            }
        }
    }

    private fun reloadDitContext() {
        if (isBusy) return
        val snap = settings
        setBusyState(true, generating = false)
        tvGenStatus.text = "Reloading DiT context..."
        npuExecutor.execute {
            try {
                ditManager.destroyContext()
                val msg = ditManager.ensureContextReady(snap)
                runOnUiThread {
                    setBusyState(false, generating = false)
                    tvGenStatus.text = msg
                    toastSnack("Settings saved & $msg")
                }
            } catch (e: Exception) {
                runOnUiThread {
                    setBusyState(false, generating = false)
                    tvGenStatus.text = "Reload failed: ${e.message}"
                    toastSnack("Saved (reload failed: ${e.message})")
                }
            }
        }
    }
        private fun getOrCreateOnnxRunner(): NpuRunner {
        return npuRunner ?: NpuRunner(applicationContext).also { npuRunner = it }
    }

    private fun loadOnnxModel(uri: Uri) {
        if (isBusy) return
        setBusyState(true, generating = false)
        tvClassifyLog.append("\nCopying .onnx model to cache...")
        tvBenchLog.append("\nCopying .onnx model to cache...")

        npuExecutor.execute {
            try {
                ditManager.destroyContext()

                val targetFile = File(cacheDir, "selected_model.onnx")
                contentResolver.openInputStream(uri)?.use { input ->
                    targetFile.outputStream().use { output -> input.copyTo(output) }
                } ?: error("Could not read selected .onnx file.")

                val summary = getOrCreateOnnxRunner().loadModelOnNpu(targetFile)
                isOnnxLoaded = true
                runOnUiThread {
                    val status = "ONNX ready on QNN HTP v73"
                    tvClassifyModelStatus.text = status
                    tvBenchModelStatus.text = status
                    tvClassifyLog.append("\n$summary")
                    tvBenchLog.append("\n$summary")
                    setBusyState(false, generating = false)
                }
            } catch (e: Exception) {
                isOnnxLoaded = false
                runOnUiThread {
                    tvClassifyLog.append("\nERROR: ${e.message}")
                    tvBenchLog.append("\nERROR: ${e.message}")
                    setBusyState(false, generating = false)
                }
            }
        }
    }

    private fun runOnnxBenchmark() {
        if (isBusy || !isOnnxLoaded) return
        setBusyState(true, generating = false)
        tvBenchLog.append("\nRunning 10x QNN HTP benchmark...")
        npuExecutor.execute {
            try {
                val res = getOrCreateOnnxRunner().runBenchmark(10)
                runOnUiThread {
                    tvBenchLog.append("\n$res")
                    setBusyState(false, generating = false)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    tvBenchLog.append("\nERROR: ${e.message}")
                    setBusyState(false, generating = false)
                }
            }
        }
    }

    private fun classifyImage(uri: Uri) {
        if (isBusy || !isOnnxLoaded) return
        setBusyState(true, generating = false)
        tvClassifyLog.append("\nClassifying image...")
        npuExecutor.execute {
            try {
                if (imageNetLabels.isEmpty()) error("Missing assets/imagenet_classes.txt")
                val raw = decodeBitmapSafe(uri, 512)
                val crop = minOf(raw.width, raw.height)
                val sq = Bitmap.createBitmap(raw, (raw.width - crop) / 2, (raw.height - crop) / 2, crop, crop)
                if (sq !== raw) raw.recycle()
                val res = getOrCreateOnnxRunner().classifyBitmap(sq, imageNetLabels)
                runOnUiThread {
                    ivClassifyPreview.visibility = View.VISIBLE
                    ivClassifyPreview.setImageBitmap(sq)
                    tvClassifyLog.append("\n$res")
                    setBusyState(false, generating = false)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    tvClassifyLog.append("\nERROR: ${e.message}")
                    setBusyState(false, generating = false)
                }
            }
        }
    }

    private fun decodeBitmapSafe(uri: Uri, maxMinDim: Int): Bitmap {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val minDim = minOf(info.size.width, info.size.height)
                if (minDim > maxMinDim) {
                    decoder.setTargetSampleSize((minDim / (maxMinDim / 2)).coerceAtLeast(1))
                }
            }
        } else {
            contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
                ?: error("Failed to open image.")
        }
    }

    private fun refreshStorageBanner() {
        val granted = Build.VERSION.SDK_INT < Build.VERSION_CODES.R || Environment.isExternalStorageManager()
        bannerStoragePerm.visibility = if (granted) View.GONE else View.VISIBLE
    }

    private fun setBusyState(busy: Boolean, generating: Boolean) {
        isBusy = busy
        btnGenerate.isEnabled = !busy
        btnCancelGen.isEnabled = busy && generating
        btnClassifyPickModel.isEnabled = !busy
        btnBenchPickModel.isEnabled = !busy
        btnClassifyPickImage.isEnabled = !busy && isOnnxLoaded
        btnBenchRun10x.isEnabled = !busy && isOnnxLoaded
    }

    private fun updateSettings(next: EngineSettings) {
        settings = next
        settingsStore.save(next)
    }

    private fun appendGenLog(line: String) {
        if (line.isBlank()) return
        val existing = tvGenLog.text.toString().lines().takeLast(14)
        tvGenLog.text = (existing + line).joinToString("\n")
    }

    private fun darkSpinnerAdapter(items: List<String>): ArrayAdapter<String> {
        val textColor = ContextCompat.getColor(this, R.color.aionpu_text_primary)
        val dropBg = ContextCompat.getColor(this, R.color.aionpu_surface_alt)
        return object : ArrayAdapter<String>(this, android.R.layout.simple_spinner_dropdown_item, items) {
            override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
                val v = super.getView(position, convertView, parent)
                (v as? TextView)?.setTextColor(textColor)
                return v
            }

            override fun getDropDownView(position: Int, convertView: View?, parent: ViewGroup): View {
                val v = super.getDropDownView(position, convertView, parent)
                (v as? TextView)?.setTextColor(textColor)
                v.setBackgroundColor(dropBg)
                return v
            }
        }
    }

    private fun onSeekChanged(sb: SeekBar, onChange: (Int) -> Unit) {
        sb.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) = onChange(progress)
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
    }

    private fun toastSnack(msg: String) {
        Snackbar.make(rootContainer, msg, Snackbar.LENGTH_SHORT).show()
    }

    override fun onDestroy() {
        super.onDestroy()
        npuExecutor.execute {
            ditManager.destroyContext()
            npuRunner?.close()
            npuRunner = null
        }
        npuExecutor.shutdown()
    }
}
