package com.plantguard.leafscanner

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.exifinterface.media.ExifInterface
import java.io.File
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var imagePreview: ImageView
    private lateinit var tvPlaceholder: TextView
    private lateinit var btnCamera: Button
    private lateinit var btnGallery: Button
    private lateinit var tvStatus: TextView
    private lateinit var resultContainer: LinearLayout
    private lateinit var tvBadge: TextView
    private lateinit var tvDiseaseTitle: TextView
    private lateinit var tvRawLabel: TextView
    private lateinit var tvMetrics: TextView
    private lateinit var tvSummary: TextView
    private lateinit var tvTop3: TextView

    private val executor: ExecutorService = Executors.newSingleThreadExecutor()
    @Volatile
    private var classifier: LeafClassifier? = null
    private var pendingPhotoUri: Uri? = null

    private val takePictureLauncher =
        registerForActivityResult(ActivityResultContracts.TakePicture()) { success ->
            val uri = pendingPhotoUri
            if (success && uri != null) {
                analyzeImageUri(uri)
            }
        }

    private val pickImageLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            if (uri != null) {
                analyzeImageUri(uri)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imagePreview = findViewById(R.id.imagePreview)
        tvPlaceholder = findViewById(R.id.tvPlaceholder)
        btnCamera = findViewById(R.id.btnCamera)
        btnGallery = findViewById(R.id.btnGallery)
        tvStatus = findViewById(R.id.tvStatus)
        resultContainer = findViewById(R.id.resultContainer)
        tvBadge = findViewById(R.id.tvBadge)
        tvDiseaseTitle = findViewById(R.id.tvDiseaseTitle)
        tvRawLabel = findViewById(R.id.tvRawLabel)
        tvMetrics = findViewById(R.id.tvMetrics)
        tvSummary = findViewById(R.id.tvSummary)
        tvTop3 = findViewById(R.id.tvTop3)

        btnCamera.isEnabled = false
        btnGallery.isEnabled = false

        executor.execute {
            try {
                val loaded = LeafClassifier(applicationContext)
                classifier = loaded
                runOnUiThread {
                    tvStatus.text = "Mô hình sẵn sàng (chạy offline)"
                    btnCamera.isEnabled = true
                    btnGallery.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    tvStatus.text = "Lỗi nạp mô hình: ${e.message}"
                    tvStatus.setTextColor(Color.parseColor("#B91C1C"))
                }
            }
        }

        btnCamera.setOnClickListener { launchCamera() }
        btnGallery.setOnClickListener { pickImageLauncher.launch("image/*") }
    }

    private fun launchCamera() {
        try {
            val photoFile = File(cacheDir, "leaf_capture.jpg")
            val uri = FileProvider.getUriForFile(
                this,
                "${applicationContext.packageName}.fileprovider",
                photoFile
            )
            pendingPhotoUri = uri
            takePictureLauncher.launch(uri)
        } catch (e: Exception) {
            Toast.makeText(this, "Không mở được camera: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun analyzeImageUri(uri: Uri) {
        val activeClassifier = classifier
        if (activeClassifier == null) {
            Toast.makeText(this, "Mô hình đang tải, vui lòng đợi...", Toast.LENGTH_SHORT).show()
            return
        }

        tvStatus.visibility = View.VISIBLE
        tvStatus.text = "Đang phân tích lá cây..."
        tvStatus.setTextColor(Color.parseColor("#166534"))
        resultContainer.visibility = View.GONE

        executor.execute {
            try {
                val bitmap = loadNormalizedBitmap(uri)
                    ?: throw IllegalStateException("Không đọc được file ảnh")

                runOnUiThread {
                    imagePreview.setImageBitmap(bitmap)
                    tvPlaceholder.visibility = View.GONE
                }

                val result = activeClassifier.classify(bitmap)
                runOnUiThread {
                    renderResult(result)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    tvStatus.visibility = View.VISIBLE
                    tvStatus.text = "Lỗi phân tích: ${e.message}"
                    tvStatus.setTextColor(Color.parseColor("#B91C1C"))
                }
            }
        }
    }

    private fun renderResult(res: ClassificationResult) {
        tvStatus.visibility = View.GONE
        resultContainer.visibility = View.VISIBLE

        val top1 = res.top1
        val label = top1.label
        val confPct = String.format(Locale.US, "%.1f%%", top1.confidence * 100f)

        if (label.isHealthy) {
            tvBadge.text = "LÁ KHỎE MẠNH"
            tvBadge.setBackgroundColor(Color.parseColor("#DCFCE7"))
            tvBadge.setTextColor(Color.parseColor("#15803D"))
            tvDiseaseTitle.text = "${label.plantVi} — Khỏe mạnh"
            tvMetrics.setTextColor(Color.parseColor("#15803D"))
        } else {
            tvBadge.text = "PHÁT HIỆN BỆNH"
            tvBadge.setBackgroundColor(Color.parseColor("#FEE2E2"))
            tvBadge.setTextColor(Color.parseColor("#B91C1C"))
            tvDiseaseTitle.text = "${label.plantVi} — ${label.condition}"
            tvMetrics.setTextColor(Color.parseColor("#C2410C"))
        }

        tvRawLabel.text = label.raw
        tvMetrics.text = "Độ tin cậy: $confPct  •  Tốc độ: ${res.inferenceMs} ms"
        tvSummary.text = label.summary

        val sb = StringBuilder()
        res.top3.forEachIndexed { idx, item ->
            val pct = String.format(Locale.US, "%.1f%%", item.confidence * 100f)
            val cond = if (item.label.isHealthy) "Khỏe mạnh" else item.label.condition
            sb.append("${idx + 1}. ${item.label.plantVi} ($cond): $pct")
            if (idx < res.top3.lastIndex) sb.append("\n")
        }
        tvTop3.text = sb.toString()
    }

    private fun loadNormalizedBitmap(uri: Uri): Bitmap? {
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, boundsOpts)
        }

        val maxDim = 1024
        var sampleSize = 1
        while (boundsOpts.outWidth / sampleSize > maxDim || boundsOpts.outHeight / sampleSize > maxDim) {
            sampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }

        val decoded = contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, decodeOpts)
        } ?: return null

        val orientation = contentResolver.openInputStream(uri)?.use { stream ->
            ExifInterface(stream).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } ?: ExifInterface.ORIENTATION_NORMAL

        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
        }

        val oriented = if (!matrix.isIdentity) {
            Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true).also {
                if (it !== decoded) decoded.recycle()
            }
        } else {
            decoded
        }

        return if (oriented.config != Bitmap.Config.ARGB_8888) {
            oriented.copy(Bitmap.Config.ARGB_8888, false).also { oriented.recycle() }
        } else {
            oriented
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.shutdownNow()
        classifier?.close()
    }
}
