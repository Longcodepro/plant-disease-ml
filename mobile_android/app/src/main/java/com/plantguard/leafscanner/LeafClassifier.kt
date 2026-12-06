package com.plantguard.leafscanner

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import org.json.JSONArray
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp

data class DiseaseLabel(
    val index: Int,
    val raw: String,
    val plant: String,
    val plantVi: String,
    val condition: String,
    val isHealthy: Boolean,
    val summary: String
)

data class ScoredPrediction(
    val label: DiseaseLabel,
    val confidence: Float
)

data class ClassificationResult(
    val top1: ScoredPrediction,
    val top3: List<ScoredPrediction>,
    val inferenceMs: Long
)

class LeafClassifier(context: Context) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val labels: List<DiseaseLabel>

    init {
        labels = loadLabels(context)

        val modelFile = File(context.filesDir, "resnet18_v2_int8_1.onnx")
        if (!modelFile.exists() || modelFile.length() == 0L) {
            context.assets.open("model.onnx").use { input ->
                modelFile.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
        }
        session = env.createSession(modelFile.absolutePath, opts)
        inputName = session.inputNames.iterator().next()
    }

    private fun loadLabels(context: Context): List<DiseaseLabel> {
        val text = context.assets.open("labels.json").bufferedReader().use { it.readText() }
        val arr = JSONArray(text)
        val result = ArrayList<DiseaseLabel>(arr.length())
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            result.add(
                DiseaseLabel(
                    index = obj.getInt("index"),
                    raw = obj.getString("raw"),
                    plant = obj.getString("plant"),
                    plantVi = obj.getString("plant_vi"),
                    condition = obj.getString("condition"),
                    isHealthy = obj.getBoolean("is_healthy"),
                    summary = obj.getString("summary")
                )
            )
        }
        return result
    }

    fun classify(bitmap: Bitmap): ClassificationResult {
        val tStart = System.nanoTime()

        val resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        resized.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        val stride = INPUT_SIZE * INPUT_SIZE
        val inputArray = FloatArray(3 * stride)
        for (i in 0 until stride) {
            val px = pixels[i]
            val r = ((px shr 16) and 0xFF) / 255.0f
            val g = ((px shr 8) and 0xFF) / 255.0f
            val b = (px and 0xFF) / 255.0f

            inputArray[i] = (r - MEAN_R) / STD_R
            inputArray[stride + i] = (g - MEAN_G) / STD_G
            inputArray[2 * stride + i] = (b - MEAN_B) / STD_B
        }

        val buffer = FloatBuffer.wrap(inputArray)
        val shape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())

        val logits: FloatArray = OnnxTensor.createTensor(env, buffer, shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { outputs ->
                @Suppress("UNCHECKED_CAST")
                val rawOut = outputs[0].value as Array<FloatArray>
                rawOut[0]
            }
        }

        val probs = softmax(logits)
        val ranked = probs.indices
            .sortedByDescending { probs[it] }
            .take(3)
            .map { idx ->
                val label = labels.getOrNull(idx) ?: DiseaseLabel(
                    index = idx,
                    raw = "Class_$idx",
                    plant = "Unknown",
                    plantVi = "Không rõ",
                    condition = "Unknown",
                    isHealthy = false,
                    summary = ""
                )
                ScoredPrediction(label = label, confidence = probs[idx])
            }

        val elapsedMs = (System.nanoTime() - tStart) / 1_000_000L
        return ClassificationResult(
            top1 = ranked.first(),
            top3 = ranked,
            inferenceMs = elapsedMs
        )
    }

    private fun softmax(logits: FloatArray): FloatArray {
        var maxVal = Float.NEGATIVE_INFINITY
        for (v in logits) {
            if (v > maxVal) maxVal = v
        }
        val exps = FloatArray(logits.size)
        var sum = 0.0f
        for (i in logits.indices) {
            val e = exp((logits[i] - maxVal).toDouble()).toFloat()
            exps[i] = e
            sum += e
        }
        val safeSum = if (sum > 0f) sum else 1f
        for (i in exps.indices) {
            exps[i] /= safeSum
        }
        return exps
    }

    fun close() {
        session.close()
    }

    companion object {
        private const val INPUT_SIZE = 224
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val STD_R = 0.229f
        private const val STD_G = 0.224f
        private const val STD_B = 0.225f
    }
}
