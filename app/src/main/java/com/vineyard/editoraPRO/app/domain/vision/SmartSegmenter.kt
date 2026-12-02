package com.vineyard.editoraPRO.app.domain.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.os.SystemClock
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenter
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import com.vineyard.editoraPRO.app.data.model.DetectedBox
import com.vineyard.editoraPRO.app.data.model.MaskCorrectionPin
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class SamPointPrompt(
    val x: Float,
    val y: Float,
    val label: Int
)

data class SamPromptOptions(
    val boxes: List<List<Float>> = emptyList(),
    val points: List<SamPointPrompt> = emptyList()
)

data class MaskResult(
    val width: Int,
    val height: Int,
    val data: FloatArray
)

/**
 * 5-Model Cooperative Vision Engine:
 * - Tier 1 (Fast All-People MediaPipe): deeplab_v3.tflite (class 15) + selfie_multiclass_256x256.tflite (1 - class 0) with selfie-prioritized fusion.
 * - Tier 2 (Zero-Click Detection & Promptable HD Cutout): efficientdet_lite0.tflite + edge_sam_3x_encoder.onnx + edge_sam_3x_decoder.onnx.
 * - Interactive Mask Refiner: Bidirectional tracking + EdgeSAM point prompt injection + local color-aware circle snapping.
 */
class SmartSegmenter(
    private val context: Context,
    private val onLog: (String) -> Unit = {}
) {
    private val appContext = context.applicationContext
    private val initMutex = Mutex()
    private val inferMutex = Mutex()

    private var deepLabSegmenter: ImageSegmenter? = null
    private var multiclassSegmenter: ImageSegmenter? = null
    private var objectDetector: ObjectDetector? = null

    private var ortEnv: OrtEnvironment? = null
    private var samEncoderSession: OrtSession? = null
    private var samDecoderSession: OrtSession? = null

    // Multi-frame LRU cache for detections, EdgeSAM embeddings, and final masks
    private val maskCache = MaskCacheManager()

    // Pre-allocated reusable 1024x1024 EdgeSAM buffers (protected by inferMutex)
    private var samScaled1024Bmp: Bitmap? = null
    private var samScaled1024Canvas: Canvas? = null
    private var samPixels1024: IntArray? = null
    private var samTensorData1024: FloatArray? = null
    private var samEmptyMaskInput: FloatArray? = null
    private val samScalePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val samSrcRect = Rect()
    private val samDstValidRect1024 = Rect()

    private fun assetExists(name: String): Boolean = runCatching {
        appContext.assets.open(name).use { true }
    }.getOrDefault(false)

    private fun ensureSegmenterWithDelegate(assetName: String): ImageSegmenter? {
        if (!assetExists(assetName)) {
            onLog("Model asset missing: $assetName")
            return null
        }
        return runCatching {
            val baseOpts = BaseOptions.builder()
                .setModelAssetPath(assetName)
                .setDelegate(Delegate.CPU)
                .build()
            val opts = ImageSegmenter.ImageSegmenterOptions.builder()
                .setBaseOptions(baseOpts)
                .setRunningMode(RunningMode.IMAGE)
                .setOutputConfidenceMasks(true)
                .setOutputCategoryMask(false)
                .build()
            ImageSegmenter.createFromOptions(appContext, opts)
        }.getOrElse { cpuErr ->
            onLog("CPU delegate failed for $assetName (${cpuErr.message}).")
            null
        }
    }

    private suspend fun ensureTier1Ready() = initMutex.withLock {
        if (deepLabSegmenter == null) {
            deepLabSegmenter = ensureSegmenterWithDelegate(MODEL_DEEPLAB)
            if (deepLabSegmenter != null) onLog("Tier 1 loaded: $MODEL_DEEPLAB")
        }
        if (multiclassSegmenter == null) {
            multiclassSegmenter = ensureSegmenterWithDelegate(MODEL_SELFIE_MULTICLASS)
            if (multiclassSegmenter != null) onLog("Tier 1 loaded: $MODEL_SELFIE_MULTICLASS")
        }
    }

    private suspend fun ensureDetectorReady() = initMutex.withLock {
        if (objectDetector == null && assetExists(MODEL_EFFICIENTDET)) {
            objectDetector = runCatching {
                val baseOpts = BaseOptions.builder()
                    .setModelAssetPath(MODEL_EFFICIENTDET)
                    .setDelegate(Delegate.CPU)
                    .build()
                val opts = ObjectDetector.ObjectDetectorOptions.builder()
                    .setBaseOptions(baseOpts)
                    .setRunningMode(RunningMode.IMAGE)
                    .setScoreThreshold(0.25f)
                    .setMaxResults(12)
                    .build()
                ObjectDetector.createFromOptions(appContext, opts)
            }.getOrElse { err ->
                onLog("Tier 2 detector load failed for $MODEL_EFFICIENTDET (${err.message}).")
                null
            }
            if (objectDetector != null) onLog("Tier 2 loaded: $MODEL_EFFICIENTDET")
        }
    }

    private fun copyOnnxAssetToFilesDir(assetName: String): File? {
        if (!assetExists(assetName)) return null
        val dir = File(appContext.filesDir, "onnx_models").apply { mkdirs() }
        val outFile = File(dir, assetName)
        if (outFile.exists() && outFile.length() > 100_000L) return outFile
        return runCatching {
            appContext.assets.open(assetName).use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output, bufferSize = 128 * 1024)
                }
            }
            outFile
        }.getOrNull()
    }

    private suspend fun ensureEdgeSamReady() = initMutex.withLock {
        if (ortEnv == null) {
            ortEnv = OrtEnvironment.getEnvironment()
        }
        val env = ortEnv ?: return@withLock
        if (samEncoderSession == null) {
            val encFile = copyOnnxAssetToFilesDir(MODEL_EDGE_SAM_ENCODER)
            if (encFile != null) {
                samEncoderSession = createOrtSession(env, encFile)
                if (samEncoderSession != null) onLog("Tier 2 mmap-loaded: $MODEL_EDGE_SAM_ENCODER")
            }
        }
        if (samDecoderSession == null) {
            val decFile = copyOnnxAssetToFilesDir(MODEL_EDGE_SAM_DECODER)
            if (decFile != null) {
                samDecoderSession = createOrtSession(env, decFile)
                if (samDecoderSession != null) onLog("Tier 2 mmap-loaded: $MODEL_EDGE_SAM_DECODER")
            }
        }
    }

    private fun createOrtSession(env: OrtEnvironment, modelFile: File): OrtSession? {
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        return runCatching {
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(threads)
                setInterOpNumThreads(1)
                runCatching { addNnapi() }
            }
            env.createSession(modelFile.absolutePath, opts)
        }.getOrElse {
            runCatching {
                val cpuOpts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(threads)
                    setInterOpNumThreads(1)
                }
                env.createSession(modelFile.absolutePath, cpuOpts)
            }.getOrNull()
        }
    }

    private fun createCoverBitmap(source: Bitmap, w: Int, h: Int): Bitmap {
        if (source.width == w && source.height == h) return source
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        drawCover(Canvas(out), source, 0f, 0f, w.toFloat(), h.toFloat(), 1f)
        return out
    }

    private fun mapPromptsToCover(
        opts: SamPromptOptions,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ): SamPromptOptions {
        if (srcW == dstW && srcH == dstH) return opts
        val sw = srcW.coerceAtLeast(1).toFloat()
        val sh = srcH.coerceAtLeast(1).toFloat()
        val dwF = dstW.toFloat()
        val dhF = dstH.toFloat()
        val scale = max(dwF / sw, dhF / sh)
        val scaledW = sw * scale
        val scaledH = sh * scale
        val offX = (dwF - scaledW) * 0.5f
        val offY = (dhF - scaledH) * 0.5f

        val mappedBoxes = opts.boxes.mapNotNull { b ->
            if (b.size < 4) return@mapNotNull null
            val rawX0 = (b[0] * scaledW + offX) / dwF
            val rawY0 = (b[1] * scaledH + offY) / dhF
            val rawX1 = ((b[0] + b[2]) * scaledW + offX) / dwF
            val rawY1 = ((b[1] + b[3]) * scaledH + offY) / dhF
            if (rawX1 <= 0f || rawX0 >= 1f || rawY1 <= 0f || rawY0 >= 1f) {
                return@mapNotNull null
            }
            val x0 = rawX0.coerceIn(0f, 1f)
            val y0 = rawY0.coerceIn(0f, 1f)
            val x1 = rawX1.coerceIn(0f, 1f)
            val y1 = rawY1.coerceIn(0f, 1f)
            val bw = (x1 - x0).coerceAtLeast(0f)
            val bh = (y1 - y0).coerceAtLeast(0f)
            if (bw > 0.005f && bh > 0.005f) listOf(x0, y0, bw, bh) else null
        }

        val mappedPoints = opts.points.mapNotNull { p ->
            val px = (p.x * scaledW + offX) / dwF
            val py = (p.y * scaledH + offY) / dhF
            if (px in -0.05f..1.05f && py in -0.05f..1.05f) {
                SamPointPrompt(px.coerceIn(0f, 1f), py.coerceIn(0f, 1f), p.label)
            } else {
                null
            }
        }

        return SamPromptOptions(boxes = mappedBoxes, points = mappedPoints)
    }

    /**
     * Tier 1: Dual MediaPipe human segmentation (DeepLab-v3 class 15 + Selfie Multiclass inverted class 0).
     * Uses selfie-prioritized fusion to prevent DeepLab dark-shadow wall bleed while keeping full-body leg support.
     */
    suspend fun getMediaPipeMask(
        source: Bitmap,
        outW: Int,
        outH: Int,
        pins: List<MaskCorrectionPin> = emptyList(),
        tSec: Float = 0f
    ): MaskResult = withContext(Dispatchers.Default) {
        val w = outW.coerceAtLeast(2)
        val h = outH.coerceAtLeast(2)
        if (source.isRecycled || source.width <= 0 || source.height <= 0) {
            onLog("Tier 1 MediaPipe skipped: invalid or recycled source bitmap.")
            return@withContext MaskResult(w, h, FloatArray(w * h))
        }

        val workBmp = createCoverBitmap(source, w, h)
        val trackedPins = if (pins.isNotEmpty()) {
            MaskPatchTracker.resolveActivePins(pins, workBmp, null, tSec)
        } else {
            emptyList()
        }
        val pinSig = computePinsSignature(trackedPins)

        val srcHash = computeBitmapHash(source)
        maskCache.getMediaPipeMask(srcHash, w, h, pinSig)?.let { cached ->
            if (workBmp !== source && !workBmp.isRecycled) workBmp.recycle()
            return@withContext cached
        }

        ensureTier1Ready()
        inferMutex.withLock {
            if (source.isRecycled || source.width <= 0 || source.height <= 0) {
                onLog("Tier 1 MediaPipe skipped: source bitmap recycled before inference.")
                if (workBmp !== source && !workBmp.isRecycled) workBmp.recycle()
                return@withLock MaskResult(w, h, FloatArray(w * h))
            }
            maskCache.getMediaPipeMask(srcHash, w, h, pinSig)?.let { cached ->
                if (workBmp !== source && !workBmp.isRecycled) workBmp.recycle()
                return@withLock cached
            }

            val startMs = SystemClock.elapsedRealtime()
            val mpImage = BitmapImageBuilder(workBmp).build()
            var dlMask: FloatArray? = null
            var mcMask: FloatArray? = null

            try {
                val dl = deepLabSegmenter
                if (dl != null) {
                    val res = dl.segment(mpImage)
                    val masksOpt = res.confidenceMasks()
                    if (masksOpt.isPresent && masksOpt.get().size > 15) {
                        val personMp = masksOpt.get()[15]
                        val buf = ByteBufferExtractor.extract(personMp)
                            .order(ByteOrder.nativeOrder())
                            .asFloatBuffer()
                        val raw = FloatArray(buf.remaining())
                        buf.get(raw)
                        dlMask = resizeMaskBilinear(raw, personMp.width, personMp.height, w, h)
                    }
                }

                val mc = multiclassSegmenter
                if (mc != null) {
                    val res = mc.segment(mpImage)
                    val masksOpt = res.confidenceMasks()
                    if (masksOpt.isPresent && masksOpt.get().isNotEmpty()) {
                        val bgMp = masksOpt.get()[0]
                        val buf = ByteBufferExtractor.extract(bgMp)
                            .order(ByteOrder.nativeOrder())
                            .asFloatBuffer()
                        val raw = FloatArray(buf.remaining())
                        buf.get(raw)
                        val bgResized = resizeMaskBilinear(raw, bgMp.width, bgMp.height, w, h)
                        for (i in bgResized.indices) {
                            bgResized[i] = (1.0f - bgResized[i]).coerceIn(0f, 1f)
                        }
                        mcMask = bgResized
                    }
                }
            } finally {
                mpImage.close()
            }

            val fused = FloatArray(w * h)
            val anyMask = dlMask != null || mcMask != null
            if (dlMask != null && mcMask != null) {
                for (i in fused.indices) {
                    val d = dlMask[i].coerceIn(0f, 1f)
                    val m = mcMask[i].coerceIn(0f, 1f)
                    fused[i] = when {
                        m >= 0.35f -> (0.25f * d + 0.75f * m).coerceIn(0f, 1f)
                        d >= 0.88f -> (0.55f * d + 0.45f * m).coerceIn(0f, 1f)
                        else -> (0.20f * d + 0.80f * m).coerceIn(0f, 1f)
                    }
                }
            } else if (mcMask != null) {
                for (i in fused.indices) fused[i] = mcMask[i].coerceIn(0f, 1f)
            } else if (dlMask != null) {
                for (i in fused.indices) fused[i] = dlMask[i].coerceIn(0f, 1f)
            }

            val elapsed = SystemClock.elapsedRealtime() - startMs
            var maskRes = if (!anyMask) {
                fused.fill(0f)
                onLog("Tier 1 MediaPipe failed (${w}x${h}): no segmentation model loaded/active (${elapsed}ms)")
                MaskResult(w, h, fused)
            } else {
                onLog("Tier 1 MediaPipe dual fusion (${w}x${h}) completed in ${elapsed}ms")
                MaskResult(w, h, fused)
            }

            if (trackedPins.isNotEmpty()) {
                maskRes = MaskPatchTracker.applyColorAwareRefinement(maskRes, workBmp, trackedPins)
            }
            maskCache.putMediaPipeMask(srcHash, maskRes, pinSig)
            if (workBmp !== source && !workBmp.isRecycled) workBmp.recycle()
            maskRes
        }
    }

    /**
     * Tier 2 Step 1: EfficientDet-Lite0 zero-click 80-class COCO detector.
     */
    suspend fun detectBoxes(source: Bitmap): List<DetectedBox> = withContext(Dispatchers.Default) {
        if (source.isRecycled || source.width <= 0 || source.height <= 0) {
            return@withContext emptyList()
        }
        val srcHash = computeBitmapHash(source)
        maskCache.getBoxes(srcHash)?.let { return@withContext it }

        ensureDetectorReady()
        inferMutex.withLock {
            if (source.isRecycled || source.width <= 0 || source.height <= 0) {
                return@withLock emptyList()
            }
            maskCache.getBoxes(srcHash)?.let { return@withLock it }

            val detector = objectDetector ?: return@withLock emptyList()
            val detInput = source.copy(Bitmap.Config.ARGB_8888, false)
                ?: return@withLock emptyList()
            val mpImage = BitmapImageBuilder(detInput).build()
            try {
                val result = detector.detect(mpImage)
                val imgW = detInput.width.coerceAtLeast(1).toFloat()
                val imgH = detInput.height.coerceAtLeast(1).toFloat()
                val boxes = result.detections().mapNotNull { det ->
                    val cat = det.categories().firstOrNull() ?: return@mapNotNull null
                    val box = det.boundingBox()
                    val nx = (box.left / imgW).coerceIn(0f, 1f)
                    val ny = (box.top / imgH).coerceIn(0f, 1f)
                    val nw = (box.width() / imgW).coerceIn(0f, 1f - nx)
                    val nh = (box.height() / imgH).coerceIn(0f, 1f - ny)
                    DetectedBox(
                        label = cat.categoryName(),
                        score = cat.score(),
                        box = listOf(nx, ny, nw, nh)
                    )
                }
                maskCache.putBoxes(srcHash, boxes)
                boxes
            } finally {
                mpImage.close()
                if (!detInput.isRecycled) detInput.recycle()
            }
        }
    }

    /**
     * Tier 2 Step 2 & 3: EdgeSAM ONNX Encoder + Decoder (aspect-preserving ResizeLongestSide(1024),
     * multi-part human prompting, whole-object mask ranking, and pin tracking).
     */
    suspend fun getSamMask(
        source: Bitmap,
        outW: Int,
        outH: Int,
        promptOpts: SamPromptOptions,
        pins: List<MaskCorrectionPin> = emptyList(),
        tSec: Float = 0f
    ): MaskResult = withContext(Dispatchers.Default) {
        val w = outW.coerceAtLeast(2)
        val h = outH.coerceAtLeast(2)
        if (source.isRecycled || source.width <= 0 || source.height <= 0) {
            onLog("Tier 2 EdgeSAM skipped: invalid or recycled source bitmap.")
            return@withContext MaskResult(w, h, FloatArray(w * h))
        }
        ensureEdgeSamReady()

        val hasExplicitPrompts = promptOpts.boxes.isNotEmpty() || promptOpts.points.isNotEmpty()
        val workBmp = createCoverBitmap(source, w, h)

        try {
            var primaryPersonBox: DetectedBox? = null
            val resolvedPrompts = if (!hasExplicitPrompts) {
                val detected = detectBoxes(workBmp)
                val best = detected.maxByOrNull { det ->
                    val bw = det.box.getOrElse(2) { 0f }.coerceAtLeast(0f)
                    val bh = det.box.getOrElse(3) { 0f }.coerceAtLeast(0f)
                    val area = bw * bh
                    val cx = det.box.getOrElse(0) { 0.5f } + bw * 0.5f
                    val cy = det.box.getOrElse(1) { 0.5f } + bh * 0.5f
                    val dx = cx - 0.5f
                    val dy = cy - 0.5f
                    val centerWeight = (1.0f - sqrt(dx * dx + dy * dy)).coerceIn(0.25f, 1.0f)
                    det.score * sqrt(area.coerceAtLeast(0.0001f)) * centerWeight
                }
                primaryPersonBox = best
                if (best != null && best.box.size >= 4) {
                    if (best.label.equals("person", ignoreCase = true)) {
                        deriveMultiPointPersonPrompt(workBmp, best.box)
                    } else {
                        val cx = (best.box[0] + best.box[2] * 0.5f).coerceIn(0f, 1f)
                        val cy = (best.box[1] + best.box[3] * 0.5f).coerceIn(0f, 1f)
                        SamPromptOptions(
                            boxes = listOf(best.box),
                            points = listOf(SamPointPrompt(cx, cy, 1))
                        )
                    }
                } else {
                    deriveAutoPromptFromMask(workBmp)
                }
            } else {
                val mapped = mapPromptsToCover(promptOpts, source.width, source.height, w, h)
                if (mapped.boxes.isNotEmpty() && mapped.boxes[0].size >= 4) {
                    primaryPersonBox = DetectedBox("person", 0.9f, mapped.boxes[0])
                }
                mapped
            }

            // 1. Resolve bidirectional tracked pins for current frame timestamp tSec
            val trackedPins = if (pins.isNotEmpty()) {
                MaskPatchTracker.resolveActivePins(pins, workBmp, primaryPersonBox, tSec)
            } else {
                emptyList()
            }
            val pinSig = computePinsSignature(trackedPins)

            // 2. Inject tracked pins as explicit positive (1) or negative (0) EdgeSAM point prompts!
            val extraPoints = trackedPins.map { tp ->
                SamPointPrompt(tp.normX, tp.normY, if (tp.isInclude) 1 else 0)
            }
            val finalPrompts = if (extraPoints.isNotEmpty()) {
                resolvedPrompts.copy(points = resolvedPrompts.points + extraPoints)
            } else {
                resolvedPrompts
            }

            if (finalPrompts.boxes.isEmpty() && finalPrompts.points.isEmpty()) {
                return@withContext MaskResult(w, h, FloatArray(w * h))
            }

            val frameHash = computeBitmapHash(workBmp)
            val promptSig = buildPromptSignature(finalPrompts)
            maskCache.getSamMask(frameHash, w, h, promptSig, pinSig)?.let { cachedMask ->
                return@withContext cachedMask
            }

            inferMutex.withLock {
                if (workBmp.isRecycled || workBmp.width <= 0 || workBmp.height <= 0) {
                    onLog("Tier 2 EdgeSAM skipped: source bitmap recycled before inference.")
                    return@withLock MaskResult(w, h, FloatArray(w * h))
                }
                maskCache.getSamMask(frameHash, w, h, promptSig, pinSig)?.let { cachedMask ->
                    return@withLock cachedMask
                }

                val env = ortEnv
                val enc = samEncoderSession
                val dec = samDecoderSession
                if (env == null || enc == null || dec == null) {
                    onLog("EdgeSAM ONNX sessions unavailable; falling back to Tier 1 mask.")
                    return@withLock MaskResult(w, h, FloatArray(w * h))
                }

                // Aspect-preserving ResizeLongestSide(1024) + zero-padded tensor dimensions
                val maxSide = max(workBmp.width, workBmp.height).coerceAtLeast(1)
                val scale1024 = 1024f / maxSide.toFloat()
                val validW1024 = (workBmp.width * scale1024).roundToInt().coerceIn(1, 1024)
                val validH1024 = (workBmp.height * scale1024).roundToInt().coerceIn(1, 1024)

                // 3. Run or reuse 1024x1024 EdgeSAM encoder embedding from multi-frame cache
                val embData: FloatArray
                val embShape: LongArray
                val cachedEmb = maskCache.getEmbedding(frameHash)

                if (cachedEmb != null) {
                    embData = cachedEmb.data
                    embShape = cachedEmb.shape
                } else {
                    val bmp1024 = samScaled1024Bmp?.takeIf { !it.isRecycled }
                        ?: Bitmap.createBitmap(1024, 1024, Bitmap.Config.ARGB_8888).also {
                            samScaled1024Bmp = it
                            samScaled1024Canvas = Canvas(it)
                        }
                    val canvas1024 = samScaled1024Canvas ?: Canvas(bmp1024).also { samScaled1024Canvas = it }
                    canvas1024.drawColor(Color.BLACK)
                    samSrcRect.set(0, 0, workBmp.width, workBmp.height)
                    samDstValidRect1024.set(0, 0, validW1024, validH1024)
                    canvas1024.drawBitmap(workBmp, samSrcRect, samDstValidRect1024, samScalePaint)

                    val plane = 1024 * 1024
                    val pixels = samPixels1024 ?: IntArray(plane).also { samPixels1024 = it }
                    bmp1024.getPixels(pixels, 0, 1024, 0, 0, 1024, 1024)

                    val tensorData = samTensorData1024 ?: FloatArray(3 * plane).also { samTensorData1024 = it }
                    val invR = 1f / 58.395f
                    val invG = 1f / 57.12f
                    val invB = 1f / 57.375f
                    for (py in 0 until 1024) {
                        val row = py * 1024
                        if (py >= validH1024) {
                            for (pxIdx in 0 until 1024) {
                                val i = row + pxIdx
                                tensorData[i] = 0f
                                tensorData[plane + i] = 0f
                                tensorData[2 * plane + i] = 0f
                            }
                        } else {
                            for (pxIdx in 0 until 1024) {
                                val i = row + pxIdx
                                if (pxIdx >= validW1024) {
                                    tensorData[i] = 0f
                                    tensorData[plane + i] = 0f
                                    tensorData[2 * plane + i] = 0f
                                } else {
                                    val px = pixels[i]
                                    val r = ((px shr 16) and 0xFF).toFloat()
                                    val g = ((px shr 8) and 0xFF).toFloat()
                                    val b = (px and 0xFF).toFloat()
                                    tensorData[i] = (r - 123.675f) * invR
                                    tensorData[plane + i] = (g - 116.28f) * invG
                                    tensorData[2 * plane + i] = (b - 103.53f) * invB
                                }
                            }
                        }
                    }

                    val encInputName = enc.inputNames.first()
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), longArrayOf(1, 3, 1024, 1024)).use { inpTensor ->
                        enc.run(mapOf(encInputName to inpTensor)).use { encRes ->
                            val outTensor = encRes[0] as OnnxTensor
                            embShape = outTensor.info.shape
                            val fb = outTensor.floatBuffer
                            embData = FloatArray(fb.remaining())
                            fb.get(embData)
                            maskCache.putEmbedding(frameHash, embData, embShape)
                        }
                    }
                }

                // 4. Map boxes (labels 2.0 top-left, 3.0 bottom-right) & points into valid (validW1024, validH1024) padded space
                val coordsList = mutableListOf<Float>()
                val labelsList = mutableListOf<Float>()

                for (box in finalPrompts.boxes) {
                    if (box.size >= 4) {
                        val x0 = (box[0].coerceIn(0f, 1f)) * validW1024.toFloat()
                        val y0 = (box[1].coerceIn(0f, 1f)) * validH1024.toFloat()
                        val x1 = ((box[0] + box[2]).coerceIn(0f, 1f)) * validW1024.toFloat()
                        val y1 = ((box[1] + box[3]).coerceIn(0f, 1f)) * validH1024.toFloat()
                        coordsList.add(x0); coordsList.add(y0); labelsList.add(2.0f)
                        coordsList.add(x1); coordsList.add(y1); labelsList.add(3.0f)
                    }
                }
                for (pt in finalPrompts.points) {
                    coordsList.add(pt.x.coerceIn(0f, 1f) * validW1024.toFloat())
                    coordsList.add(pt.y.coerceIn(0f, 1f) * validH1024.toFloat())
                    labelsList.add(pt.label.toFloat())
                }
                if (finalPrompts.boxes.isEmpty() && finalPrompts.points.isNotEmpty()) {
                    coordsList.add(0f); coordsList.add(0f); labelsList.add(-1f)
                }

                val numPts = labelsList.size.coerceAtLeast(1)
                val coordsArr = coordsList.toFloatArray()
                val labelsArr = labelsList.toFloatArray()
                val emptyMaskArr = samEmptyMaskInput ?: FloatArray(256 * 256).also { samEmptyMaskInput = it }

                val decInputs = mutableMapOf<String, OnnxTensor>()
                val createdTensors = mutableListOf<OnnxTensor>()
                try {
                    for (name in dec.inputNames) {
                        val tensor = when (name) {
                            "image_embeddings" -> OnnxTensor.createTensor(env, FloatBuffer.wrap(embData), embShape)
                            "point_coords" -> OnnxTensor.createTensor(env, FloatBuffer.wrap(coordsArr), longArrayOf(1, numPts.toLong(), 2))
                            "point_labels" -> OnnxTensor.createTensor(env, FloatBuffer.wrap(labelsArr), longArrayOf(1, numPts.toLong()))
                            "mask_input" -> OnnxTensor.createTensor(env, FloatBuffer.wrap(emptyMaskArr), longArrayOf(1, 1, 256, 256))
                            "has_mask_input" -> OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(0f)), longArrayOf(1))
                            "orig_im_size" -> OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(h.toFloat(), w.toFloat())), longArrayOf(2))
                            else -> null
                        }
                        if (tensor != null) {
                            decInputs[name] = tensor
                            createdTensors.add(tensor)
                        }
                    }

                    dec.run(decInputs).use { decRes ->
                        var scoresArr: FloatArray? = null
                        var maskTensor: OnnxTensor? = null
                        for ((idx, entry) in decRes.withIndex()) {
                            val t = entry.value as? OnnxTensor ?: continue
                            val shape = t.info.shape
                            if (shape.size == 2 && shape[0] == 1L && shape[1] in 1L..4L) {
                                val scores = FloatArray(shape[1].toInt())
                                t.floatBuffer.get(scores)
                                scoresArr = scores
                            } else if (shape.size == 4 && maskTensor == null) {
                                maskTensor = t
                            } else if (idx == 0 && maskTensor == null && shape.size == 4) {
                                maskTensor = t
                            }
                        }

                        val chosenMask = maskTensor ?: (decRes[0] as OnnxTensor)
                        val mShape = chosenMask.info.shape // [1, C, MH, MW]
                        val numMasks = mShape[1].toInt().coerceAtLeast(1)
                        val mh = mShape[2].toInt().coerceAtLeast(1)
                        val mw = mShape[3].toInt().coerceAtLeast(1)
                        val planeSize = mh * mw

                        val fb = chosenMask.floatBuffer
                        val allLogits = FloatArray(fb.remaining())
                        fb.get(allLogits)

                        // If ONNX decoder already cropped/resized via orig_im_size to (w, h), use full mw x mh;
                        // otherwise slice only the unpadded [0..mwValid, 0..mhValid] region from the 1024-space logits.
                        val alreadyCropped = (mw == w && mh == h)
                        val mwValid = if (alreadyCropped) mw else ((mw.toFloat() * validW1024) / 1024f).roundToInt().coerceIn(1, mw)
                        val mhValid = if (alreadyCropped) mh else ((mh.toFloat() * validH1024) / 1024f).roundToInt().coerceIn(1, mh)

                        val pickedIdx = selectBestWholeObjectMaskIdx(
                            allLogits = allLogits,
                            numMasks = numMasks,
                            mw = mw,
                            mh = mh,
                            mwValid = mwValid,
                            mhValid = mhValid,
                            scores = scoresArr,
                            boxes = finalPrompts.boxes
                        )

                        val croppedMask = FloatArray(mwValid * mhValid)
                        val offset = pickedIdx * planeSize
                        for (cy in 0 until mhValid) {
                            val srcRow = offset + cy * mw
                            val dstRow = cy * mwValid
                            for (cx in 0 until mwValid) {
                                val logit = allLogits.getOrElse(srcRow + cx) { -10f }
                                croppedMask[dstRow + cx] = (1.0f / (1.0f + exp(-logit))).coerceIn(0f, 1f)
                            }
                        }

                        val resized = if (mwValid == w && mhValid == h) {
                            croppedMask
                        } else {
                            resizeMaskBilinear(croppedMask, mwValid, mhValid, w, h)
                        }
                        var maskRes = MaskResult(w, h, resized)

                        // 5. Apply local color-aware circle snapping for tiny fingers/sleeves/gap slivers
                        if (trackedPins.isNotEmpty()) {
                            maskRes = MaskPatchTracker.applyColorAwareRefinement(maskRes, workBmp, trackedPins)
                        }

                        maskCache.putSamMask(frameHash, promptSig, maskRes, pinSig)
                        maskRes
                    }
                } finally {
                    createdTensors.forEach { runCatching { it.close() } }
                }
            }
        } finally {
            if (workBmp !== source && !workBmp.isRecycled) workBmp.recycle()
        }
    }

    /**
     * Ranks EdgeSAM's candidate decoder masks [0..numMasks-1] by IoU score combined with prompt-box
     * coverage consistency, preventing small sub-part masks (e.g., face-only or half-head) or spills.
     */
    private fun selectBestWholeObjectMaskIdx(
        allLogits: FloatArray,
        numMasks: Int,
        mw: Int,
        mh: Int,
        mwValid: Int,
        mhValid: Int,
        scores: FloatArray?,
        boxes: List<List<Float>>
    ): Int {
        if (numMasks <= 1) return 0
        val defaultIdx = scores?.indices?.maxByOrNull { scores[it] }?.coerceIn(0, numMasks - 1) ?: 0
        if (boxes.isEmpty() || boxes[0].size < 4) return defaultIdx

        val box = boxes[0]
        val bx0 = (box[0].coerceIn(0f, 1f) * mwValid).roundToInt().coerceIn(0, mwValid - 1)
        val by0 = (box[1].coerceIn(0f, 1f) * mhValid).roundToInt().coerceIn(0, mhValid - 1)
        val bx1 = ((box[0] + box[2]).coerceIn(0f, 1f) * mwValid).roundToInt().coerceIn(bx0 + 1, mwValid)
        val by1 = ((box[1] + box[3]).coerceIn(0f, 1f) * mhValid).roundToInt().coerceIn(by0 + 1, mhValid)
        val boxArea = ((bx1 - bx0) * (by1 - by0)).coerceAtLeast(1)

        val padX = ((bx1 - bx0) * 0.10f).roundToInt().coerceAtLeast(1)
        val padY = ((by1 - by0) * 0.10f).roundToInt().coerceAtLeast(1)
        val ex0 = (bx0 - padX).coerceAtLeast(0)
        val ey0 = (by0 - padY).coerceAtLeast(0)
        val ex1 = (bx1 + padX).coerceAtMost(mwValid)
        val ey1 = (by1 + padY).coerceAtMost(mhValid)

        val maxScore = scores?.maxOrNull() ?: 1.0f
        var bestIdx = defaultIdx
        var bestRank = -1e9f
        val planeSize = mw * mh

        for (k in 0 until numMasks) {
            val baseScore = scores?.getOrNull(k) ?: 0.5f
            val offset = k * planeSize
            var inBoxFg = 0
            var totalFg = 0
            var outBoxFg = 0

            for (cy in 0 until mhValid) {
                val rowOff = offset + cy * mw
                val inY = cy in by0 until by1
                val inExY = cy in ey0 until ey1
                for (cx in 0 until mwValid) {
                    if (allLogits.getOrElse(rowOff + cx) { -10f } > 0f) {
                        totalFg++
                        if (inY && cx in bx0 until bx1) {
                            inBoxFg++
                        } else if (!(inExY && cx in ex0 until ex1)) {
                            outBoxFg++
                        }
                    }
                }
            }

            val boxFill = inBoxFg.toFloat() / boxArea.toFloat()
            val outSpill = if (totalFg > 0) outBoxFg.toFloat() / totalFg.toFloat() else 0f
            var rank = baseScore
            if (boxFill < 0.22f && baseScore >= maxScore - 0.18f) {
                rank -= 0.35f
            } else if (baseScore >= maxScore - 0.15f) {
                rank += 0.15f * boxFill.coerceAtMost(0.85f)
            }
            if (outSpill > 0.45f) {
                rank -= 0.25f
            }
            if (rank > bestRank) {
                bestRank = rank
                bestIdx = k
            }
        }
        return bestIdx.coerceIn(0, numMasks - 1)
    }

    /**
     * Derives spread positive interior anchors (head, torso, left/right quartiles) and outer background
     * negative anchors inside a detected "person" box so EdgeSAM captures full hair, face, and clothes.
     */
    private suspend fun deriveMultiPointPersonPrompt(source: Bitmap, box: List<Float>): SamPromptOptions {
        val probeW = 128
        val probeH = 128
        val probe = getMediaPipeMask(source, probeW, probeH)

        val bx = box[0].coerceIn(0f, 1f)
        val by = box[1].coerceIn(0f, 1f)
        val bw = box[2].coerceIn(0.02f, 1f - bx)
        val bh = box[3].coerceIn(0.02f, 1f - by)

        val x0 = (bx * probeW).roundToInt().coerceIn(0, probeW - 1)
        val y0 = (by * probeH).roundToInt().coerceIn(0, probeH - 1)
        val x1 = ((bx + bw) * probeW).roundToInt().coerceIn(x0 + 1, probeW)
        val y1 = ((by + bh) * probeH).roundToInt().coerceIn(y0 + 1, probeH)

        val bandSpan = (y1 - y0).coerceAtLeast(3)
        val yCut1 = y0 + (bandSpan * 0.33f).roundToInt()
        val yCut2 = y0 + (bandSpan * 0.66f).roundToInt()
        val midX = (x0 + x1) / 2

        fun bandCentroid(rx0: Int, rx1: Int, ry0: Int, ry1: Int): SamPointPrompt? {
            var sx = 0f
            var sy = 0f
            var cnt = 0
            for (y in ry0 until ry1) {
                val row = y * probeW
                for (x in rx0 until rx1) {
                    if (probe.data[row + x] >= 0.65f) {
                        sx += x
                        sy += y
                        cnt++
                    }
                }
            }
            return if (cnt >= 6) {
                SamPointPrompt(
                    (sx / cnt / probeW).coerceIn(0f, 1f),
                    (sy / cnt / probeH).coerceIn(0f, 1f),
                    1
                )
            } else {
                null
            }
        }

        val pts = mutableListOf<SamPointPrompt>()
        bandCentroid(x0, x1, y0, yCut1)?.let { pts.add(it) }
        bandCentroid(x0, x1, yCut1, yCut2)?.let { pts.add(it) }
        bandCentroid(x0, midX, yCut2, y1)?.let { pts.add(it) }
        bandCentroid(midX, x1, yCut2, y1)?.let { pts.add(it) }

        if (pts.isEmpty()) {
            val cx = (bx + bw * 0.5f).coerceIn(0f, 1f)
            pts.add(SamPointPrompt(cx, (by + bh * 0.25f).coerceIn(0f, 1f), 1))
            pts.add(SamPointPrompt(cx, (by + bh * 0.50f).coerceIn(0f, 1f), 1))
            pts.add(SamPointPrompt(cx, (by + bh * 0.72f).coerceIn(0f, 1f), 1))
        }

        // Add negative anchors in upper outer corners only where strictly low foreground confidence (< 0.15)
        val negLeftX = ((bx - 0.06f).coerceIn(0.02f, 0.98f))
        val negRightX = ((bx + bw + 0.06f).coerceIn(0.02f, 0.98f))
        val negY = (by + bh * 0.15f).coerceIn(0.04f, 0.45f)
        val nyIdx = (negY * probeH).roundToInt().coerceIn(0, probeH - 1) * probeW
        if (bx > 0.08f && probe.data[nyIdx + (negLeftX * probeW).roundToInt().coerceIn(0, probeW - 1)] < 0.15f) {
            pts.add(SamPointPrompt(negLeftX, negY, 0))
        }
        if (bx + bw < 0.92f && probe.data[nyIdx + (negRightX * probeW).roundToInt().coerceIn(0, probeW - 1)] < 0.15f) {
            pts.add(SamPointPrompt(negRightX, negY, 0))
        }

        return SamPromptOptions(boxes = listOf(listOf(bx, by, bw, bh)), points = pts)
    }

    private suspend fun deriveAutoPromptFromMask(source: Bitmap): SamPromptOptions {
        val probeW = 128
        val probeH = 128
        val probe = getMediaPipeMask(source, probeW, probeH)
        var minX = probeW
        var minY = probeH
        var maxX = -1
        var maxY = -1
        var sumX = 0f
        var sumY = 0f
        var count = 0

        for (y in 0 until probeH) {
            val row = y * probeW
            for (x in 0 until probeW) {
                if (probe.data[row + x] >= 0.45f) {
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                    sumX += x
                    sumY += y
                    count++
                }
            }
        }

        return if (count >= 16 && maxX > minX && maxY > minY) {
            val bx = (minX.toFloat() / probeW).coerceIn(0f, 1f)
            val by = (minY.toFloat() / probeH).coerceIn(0f, 1f)
            val bw = ((maxX - minX + 1).toFloat() / probeW).coerceIn(0.02f, 1f - bx)
            val bh = ((maxY - minY + 1).toFloat() / probeH).coerceIn(0.02f, 1f - by)
            val cx = (sumX / count / probeW).coerceIn(0f, 1f)
            val cy = (sumY / count / probeH).coerceIn(0f, 1f)
            val pts = mutableListOf(SamPointPrompt(cx, cy, 1))
            if (bh >= 0.30f) {
                pts.add(SamPointPrompt(cx, (by + bh * 0.25f).coerceIn(0f, 1f), 1))
                pts.add(SamPointPrompt(cx, (by + bh * 0.72f).coerceIn(0f, 1f), 1))
            }
            SamPromptOptions(
                boxes = listOf(listOf(bx, by, bw, bh)),
                points = pts
            )
        } else {
            SamPromptOptions(points = listOf(SamPointPrompt(0.5f, 0.5f, 1)))
        }
    }

    fun applyMaskToCutout(
        source: Bitmap,
        mask: MaskResult,
        feather: Float = 0.45f,
        hardEdge: Boolean = false,
        threshold: Float = 0.5f
    ): Bitmap {
        val w = mask.width
        val h = mask.height
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        drawCover(canvas, source, 0f, 0f, w.toFloat(), h.toFloat(), 1f)

        val pixels = IntArray(w * h)
        out.getPixels(pixels, 0, w, 0, 0, w, h)
        val data = mask.data
        val denom = max(0.05f, 1f - feather)

        for (i in pixels.indices) {
            val conf = data.getOrElse(i) { 0f }
            val alpha = if (hardEdge || feather <= 0f) {
                if (conf >= threshold) 1f else 0f
            } else {
                if (conf > feather) min(1f, (conf - feather) / denom) else 0f
            }
            val a = (255f * alpha).roundToInt().coerceIn(0, 255)
            pixels[i] = (pixels[i] and 0x00FFFFFF) or (a shl 24)
        }
        out.setPixels(pixels, 0, w, 0, 0, w, h)
        return out
    }

    fun drawCover(
        canvas: Canvas,
        media: Bitmap,
        x: Float,
        y: Float,
        w: Float,
        h: Float,
        zoom: Float = 1f
    ) {
        if (media.isRecycled || media.width <= 0 || media.height <= 0 || w <= 0f || h <= 0f) return
        val mw = media.width.coerceAtLeast(1).toFloat()
        val mh = media.height.coerceAtLeast(1).toFloat()
        val scale = max(w / mw, h / mh) * zoom
        val dw = mw * scale
        val dh = mh * scale
        val left = x + (w - dw) / 2f
        val top = y + (h - dh) / 2f
        canvas.save()
        canvas.clipRect(x, y, x + w, y + h)
        canvas.drawBitmap(
            media,
            null,
            android.graphics.RectF(left, top, left + dw, top + dh),
            Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
        )
        canvas.restore()
    }

    fun chromaKey(
        source: Bitmap,
        outW: Int,
        outH: Int,
        targetR: Int = 0,
        targetG: Int = 200,
        targetB: Int = 0,
        tolerance: Float = 90f,
        feather: Float = 35f
    ): Bitmap {
        val w = outW.coerceAtLeast(2)
        val h = outH.coerceAtLeast(2)
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        drawCover(Canvas(out), source, 0f, 0f, w.toFloat(), h.toFloat(), 1f)

        val pixels = IntArray(w * h)
        out.getPixels(pixels, 0, w, 0, 0, w, h)
        val safeFeather = max(1f, feather)

        for (i in pixels.indices) {
            val px = pixels[i]
            val a = (px ushr 24) and 0xFF
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF
            val dr = (r - targetR).toFloat()
            val dg = (g - targetG).toFloat()
            val db = (b - targetB).toFloat()
            val dist = sqrt(dr * dr + dg * dg + db * db)
            val newA = when {
                dist < tolerance -> 0
                dist < tolerance + safeFeather -> (a * ((dist - tolerance) / safeFeather)).roundToInt().coerceIn(0, 255)
                else -> a
            }
            pixels[i] = (px and 0x00FFFFFF) or (newA shl 24)
        }
        out.setPixels(pixels, 0, w, 0, 0, w, h)
        return out
    }

    private fun resizeMaskBilinear(src: FloatArray, sw: Int, sh: Int, dw: Int, dh: Int): FloatArray {
        if (sw == dw && sh == dh && src.size >= sw * sh) return src
        if (sw <= 0 || sh <= 0 || src.isEmpty()) return FloatArray(dw * dh)
        val out = FloatArray(dw * dh)
        val xRatio = if (dw > 1) (sw - 1).toFloat() / (dw - 1) else 0f
        val yRatio = if (dh > 1) (sh - 1).toFloat() / (dh - 1) else 0f

        for (y in 0 until dh) {
            val gy = y * yRatio
            val y0 = gy.toInt().coerceIn(0, sh - 1)
            val y1 = min(y0 + 1, sh - 1)
            val dy = gy - y0
            val row0 = y0 * sw
            val row1 = y1 * sw
            val outRow = y * dw

            for (x in 0 until dw) {
                val gx = x * xRatio
                val x0 = gx.toInt().coerceIn(0, sw - 1)
                val x1 = min(x0 + 1, sw - 1)
                val dx = gx - x0

                val v00 = src.getOrElse(row0 + x0) { 0f }
                val v10 = src.getOrElse(row0 + x1) { 0f }
                val v01 = src.getOrElse(row1 + x0) { 0f }
                val v11 = src.getOrElse(row1 + x1) { 0f }
                val top = v00 + (v10 - v00) * dx
                val bot = v01 + (v11 - v01) * dx
                out[outRow + x] = (top + (bot - top) * dy).coerceIn(0f, 1f)
            }
        }
        return out
    }

    private fun computePinsSignature(trackedPins: List<TrackedPinState>): Int {
        if (trackedPins.isEmpty()) return 0
        var h = 19
        for (p in trackedPins) {
            h = h * 31 + p.pinId.hashCode()
            h = h * 31 + (p.normX * 1000f).roundToInt()
            h = h * 31 + (p.normY * 1000f).roundToInt()
            h = h * 31 + (p.radiusNorm * 1000f).roundToInt()
            h = h * 31 + if (p.isInclude) 1 else 0
        }
        return h
    }

    private fun buildPromptSignature(opts: SamPromptOptions): Int {
        var h = 17
        for (box in opts.boxes) {
            for (v in box) {
                h = h * 31 + (v * 1000f).roundToInt()
            }
        }
        for (pt in opts.points) {
            h = h * 31 + (pt.x * 1000f).roundToInt()
            h = h * 31 + (pt.y * 1000f).roundToInt()
            h = h * 31 + pt.label
        }
        return h
    }

    private fun computeBitmapHash(bmp: Bitmap): Int {
        val sample = Bitmap.createScaledBitmap(bmp, 32, 32, false)
        val px = IntArray(1024)
        sample.getPixels(px, 0, 32, 0, 0, 32, 32)
        if (sample !== bmp) sample.recycle()
        var h = bmp.width * 31 + bmp.height
        for (p in px) h = h * 31 + p
        return h
    }

    fun clearMasksOnly() {
        maskCache.clearMasksOnly()
    }

    fun clearCaches() {
        maskCache.clear()
    }

    fun release() {
        runCatching { deepLabSegmenter?.close() }
        runCatching { multiclassSegmenter?.close() }
        runCatching { objectDetector?.close() }
        runCatching { samEncoderSession?.close() }
        runCatching { samDecoderSession?.close() }
        runCatching {
            if (samScaled1024Bmp?.isRecycled == false) samScaled1024Bmp?.recycle()
        }
        deepLabSegmenter = null
        multiclassSegmenter = null
        objectDetector = null
        samEncoderSession = null
        samDecoderSession = null
        samScaled1024Bmp = null
        samScaled1024Canvas = null
        samPixels1024 = null
        samTensorData1024 = null
        samEmptyMaskInput = null
        maskCache.clear()
    }

    companion object {
        const val MODEL_DEEPLAB = "deeplab_v3.tflite"
        const val MODEL_SELFIE_MULTICLASS = "selfie_multiclass_256x256.tflite"
        const val MODEL_EFFICIENTDET = "efficientdet_lite0.tflite"
        const val MODEL_EDGE_SAM_ENCODER = "edge_sam_3x_encoder.onnx"
        const val MODEL_EDGE_SAM_DECODER = "edge_sam_3x_decoder.onnx"
    }
}