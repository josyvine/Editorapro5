package com.vineyard.editoraPRO.app.domain.vision

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import com.vineyard.editoraPRO.app.data.model.CustomActivationMode
import com.vineyard.editoraPRO.app.data.model.CustomInputSizeCap
import com.vineyard.editoraPRO.app.data.model.CustomModelFamily
import com.vineyard.editoraPRO.app.data.model.CustomNormPreset
import com.vineyard.editoraPRO.app.data.model.CustomOutputHeadMode
import com.vineyard.editoraPRO.app.data.model.CustomVisionSlotProfile
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.LongBuffer
import java.util.Locale
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Universal ONNX inspection, preprocessing, inference, and postprocessing adapter for Slot 1 & Slot 2.
 * Supports:
 * - 1-Stage Direct Matting: BiRefNet / BiRefNet-Lite, RMBG-1.4 / 2.0, IS-Net, U2-Net, MODNet, InSPyReNet
 * - 2-Part & Unified SAM: EdgeSAM, EfficientSAM, HQ-SAM (2-embed), SAM 2.1 (3-embed)
 */
class CustomOnnxModelAdapter {

    data class SingleModelSpec(
        val imageInputName: String,
        val imageInputType: OnnxJavaType,
        val isNchw: Boolean,
        val isDynamicSpatial: Boolean,
        val inputW: Int,
        val inputH: Int,
        val coordsInputName: String?,
        val coordsInputType: OnnxJavaType?,
        val labelsInputName: String?,
        val labelsInputType: OnnxJavaType?,
        val boxesInputName: String?,
        val boxesInputType: OnnxJavaType?,
        val boxesRank: Int,
        val maskInputName: String?,
        val maskInputType: OnnxJavaType?,
        val maskInputH: Int,
        val maskInputW: Int,
        val hasMaskInputName: String?,
        val hasMaskInputType: OnnxJavaType?,
        val hasMaskInputRank: Int,
        val origSizeInputName: String?,
        val origSizeInputType: OnnxJavaType?,
        val origSizeRank: Int,
        val maskOutputCandidates: List<String>,
        val scoreOutputName: String?,
        val defaultProfile: CustomVisionSlotProfile
    ) {
        val hasPromptInputs: Boolean
            get() = coordsInputName != null || boxesInputName != null
    }

    data class EncoderSpec(
        val imageInputName: String,
        val imageInputType: OnnxJavaType,
        val imageRank: Int,
        val isDynamicSpatial: Boolean,
        val isNchw: Boolean,
        val inputW: Int,
        val inputH: Int,
        val origSizeInputName: String?,
        val origSizeInputType: OnnxJavaType?,
        val origSizeRank: Int,
        val outputNames: List<String>,
        val isPreprocessWrapper: Boolean
    )

    data class DecoderSpec(
        val embeddingInputs: Map<String, TensorInfo>,
        val coordsInputName: String?,
        val coordsInputType: OnnxJavaType?,
        val labelsInputName: String?,
        val labelsInputType: OnnxJavaType?,
        val boxesInputName: String?,
        val boxesInputType: OnnxJavaType?,
        val boxesRank: Int,
        val maskInputName: String?,
        val maskInputType: OnnxJavaType?,
        val maskInputH: Int,
        val maskInputW: Int,
        val hasMaskInputName: String?,
        val hasMaskInputType: OnnxJavaType?,
        val hasMaskInputRank: Int,
        val origSizeInputName: String?,
        val origSizeInputType: OnnxJavaType?,
        val origSizeRank: Int,
        val maskOutputCandidates: List<String>,
        val scoreOutputName: String?
    )

    data class PairModelBundle(
        val encoderSession: OrtSession,
        val encoderSpec: EncoderSpec,
        val decoderSession: OrtSession,
        val decoderSpec: DecoderSpec,
        val encoderToDecoderMap: Map<String, String>,
        val defaultProfile: CustomVisionSlotProfile
    )

    data class TemporalMaskState(
        val lowResMask: FloatArray,
        val lowResW: Int,
        val lowResH: Int,
        val frameTimeSec: Float,
        val outW: Int,
        val outH: Int
    )

    data class SingleInspectOutcome(
        val spec: SingleModelSpec? = null,
        val errorMsg: String? = null
    )

    data class PairInspectOutcome(
        val encoderPath: String? = null,
        val decoderPath: String? = null,
        val encoderSpec: EncoderSpec? = null,
        val decoderSpec: DecoderSpec? = null,
        val embeddingMapping: Map<String, String> = emptyMap(),
        val defaultProfile: CustomVisionSlotProfile = CustomVisionSlotProfile(),
        val errorMsg: String? = null
    )

    data class InferOutput(
        val mask: MaskResult,
        val nextTemporalState: TemporalMaskState? = null,
        val updatedPairOutputs: Map<String, Pair<FloatArray, LongArray>>? = null
    )

    private val scalePaint = Paint(Paint.FILTER_BITMAP_FLAG)

    fun inspectSingleGraph(session: OrtSession, fileNameHint: String? = null): SingleInspectOutcome {
        val inputMap = session.inputInfo
        val outputMap = session.outputInfo
        if (inputMap.isEmpty() || outputMap.isEmpty()) {
            return SingleInspectOutcome(errorMsg = "ONNX model has missing inputs or outputs.")
        }

        val inputTensors = mutableMapOf<String, TensorInfo>()
        for ((name, node) in inputMap) {
            val ti = node.info as? TensorInfo
                ?: return SingleInspectOutcome(errorMsg = "Unsupported non-tensor ONNX input '$name'.")
            inputTensors[name] = ti
        }

        if (inputTensors.keys.any {
                val l = it.lowercase(Locale.US)
                l == "image_embeddings" || l == "image_embed" || l == "high_res_feats_0"
            }
        ) {
            return SingleInspectOutcome(
                errorMsg = "Standalone decoder ONNX detected. Import the full .zip containing both encoder + decoder ONNX files."
            )
        }

        // Prefer explicit 4D RGB image tensor; if single 4D tensor exists, accept any input name (e.g. "src", "img", "input.1")
        val fourDTensors = inputTensors.entries.filter { (_, ti) -> ti.shape.size == 4 }
        val imageEntry = fourDTensors.firstOrNull { (name, ti) ->
            val lower = name.lowercase(Locale.US)
            val s = ti.shape
            !lower.contains("mask") &&
                !lower.contains("embed") &&
                (s[1] == 3L || s[3] == 3L || (s[1] <= 0L && s[3] <= 0L) ||
                    lower.contains("image") || lower.contains("pixel") || lower == "x" ||
                    lower.contains("input") || lower == "src" || lower == "img" || lower == "data")
        } ?: fourDTensors.singleOrNull { (name, _) ->
            val l = name.lowercase(Locale.US)
            !l.contains("mask") && !l.contains("embed")
        } ?: return SingleInspectOutcome(
            errorMsg = "No 4D RGB image input tensor found. Import a unified .onnx or a .zip encoder+decoder pair."
        )

        val imageName = imageEntry.key
        val imageInfo = imageEntry.value
        if (imageInfo.type != OnnxJavaType.FLOAT &&
            imageInfo.type != OnnxJavaType.FLOAT16 &&
            imageInfo.type != OnnxJavaType.UINT8
        ) {
            return SingleInspectOutcome(errorMsg = "Unsupported image input tensor type: ${imageInfo.type}.")
        }

        val imgShape = imageInfo.shape
        val isNchw = !(imgShape[3] == 3L && imgShape[1] != 3L)
        val rawH = if (isNchw) imgShape[2] else imgShape[1]
        val rawW = if (isNchw) imgShape[3] else imgShape[2]
        val isDynamicSpatial = (rawH <= 0L || rawW <= 0L)
        val inputH = if (rawH in 16L..2048L) rawH.toInt() else 512
        val inputW = if (rawW in 16L..2048L) rawW.toInt() else 512

        var coordsName: String? = null
        var coordsType: OnnxJavaType? = null
        var labelsName: String? = null
        var labelsType: OnnxJavaType? = null
        var boxesName: String? = null
        var boxesType: OnnxJavaType? = null
        var boxesRank = 0
        var maskInName: String? = null
        var maskInType: OnnxJavaType? = null
        var maskInH = 256
        var maskInW = 256
        var hasMaskName: String? = null
        var hasMaskType: OnnxJavaType? = null
        var hasMaskRank = 1
        var origSizeName: String? = null
        var origSizeType: OnnxJavaType? = null
        var origSizeRank = 1

        val unrecognizedInputs = mutableListOf<String>()
        for ((name, ti) in inputTensors) {
            if (name == imageName) continue
            val lower = name.lowercase(Locale.US)
            when {
                lower in setOf("point_coords", "coords", "points", "input_points") -> {
                    coordsName = name
                    coordsType = ti.type
                }
                lower in setOf("point_labels", "labels", "input_labels") -> {
                    labelsName = name
                    labelsType = ti.type
                }
                lower in setOf("boxes", "box_coords", "bboxes", "input_boxes") -> {
                    boxesName = name
                    boxesType = ti.type
                    boxesRank = ti.shape.size
                }
                lower in setOf("mask_input", "prev_mask", "low_res_mask_input") -> {
                    maskInName = name
                    maskInType = ti.type
                    if (ti.shape.size == 4) {
                        maskInH = if (ti.shape[2] in 16L..2048L) ti.shape[2].toInt() else 256
                        maskInW = if (ti.shape[3] in 16L..2048L) ti.shape[3].toInt() else 256
                    }
                }
                lower == "has_mask_input" -> {
                    hasMaskName = name
                    hasMaskType = ti.type
                    hasMaskRank = ti.shape.size
                }
                lower in setOf("orig_im_size", "im_size", "original_size", "image_size", "orig_size") -> {
                    origSizeName = name
                    origSizeType = ti.type
                    origSizeRank = ti.shape.size
                }
                else -> unrecognizedInputs.add(name)
            }
        }

        if (unrecognizedInputs.isNotEmpty()) {
            return SingleInspectOutcome(
                errorMsg = "Unsupported ONNX input tensor(s): ${unrecognizedInputs.joinToString(", ")}."
            )
        }

        val maskCandidates = mutableListOf<Pair<String, Int>>()
        var scoreOutName: String? = null

        for ((name, node) in outputMap) {
            val ti = node.info as? TensorInfo ?: continue
            val shape = ti.shape
            val lower = name.lowercase(Locale.US)
            if ((shape.size == 2 && shape[1] in 1L..8L && (lower.contains("iou") || lower.contains("score"))) ||
                (shape.size == 1 && shape[0] in 1L..8L && (lower.contains("iou") || lower.contains("score")))
            ) {
                if (scoreOutName == null) scoreOutName = name
                continue
            }

            val isValidMaskTensor = when (shape.size) {
                4 -> (shape[1] in 1L..16L || shape[3] in 1L..16L || (shape[1] <= 0L && shape[3] <= 0L))
                3 -> (shape[0] in 1L..16L || shape[2] in 1L..16L)
                2 -> (shape[0] >= 16L || shape[0] <= 0L) && (shape[1] >= 16L || shape[1] <= 0L)
                else -> false
            }
            if (isValidMaskTensor) {
                var priority = 1
                if (lower.contains("mask") || lower.contains("alpha") || lower.contains("matte") || lower.contains("pred")) priority += 5
                if (lower.contains("high_res") || lower == "masks" || lower == "output" || lower == "output_image") priority += 3
                if (shape.size == 4) priority += 2
                maskCandidates.add(name to priority)
            }
        }

        if (maskCandidates.isEmpty()) {
            return SingleInspectOutcome(
                errorMsg = "Standalone encoder ONNX detected (no mask output tensor). Import the .zip containing both encoder + decoder ONNX files."
            )
        }

        val hasPromptInputs = coordsName != null || boxesName != null
        val orderedNames = maskCandidates.map { it.first }
        val defaultProfile = detectDefaultSingleProfile(
            fileNameHint = fileNameHint.orEmpty(),
            hasPromptInputs = hasPromptInputs,
            isNchw = isNchw,
            isDynamicSpatial = isDynamicSpatial,
            inputW = inputW,
            inputH = inputH,
            imageInputType = imageInfo.type,
            outputCount = orderedNames.size
        )

        return SingleInspectOutcome(
            spec = SingleModelSpec(
                imageInputName = imageName,
                imageInputType = imageInfo.type,
                isNchw = isNchw,
                isDynamicSpatial = isDynamicSpatial,
                inputW = inputW,
                inputH = inputH,
                coordsInputName = coordsName,
                coordsInputType = coordsType,
                labelsInputName = labelsName,
                labelsInputType = labelsType,
                boxesInputName = boxesName,
                boxesInputType = boxesType,
                boxesRank = boxesRank,
                maskInputName = maskInName,
                maskInputType = maskInType,
                maskInputH = maskInH,
                maskInputW = maskInW,
                hasMaskInputName = hasMaskName,
                hasMaskInputType = hasMaskType,
                hasMaskInputRank = hasMaskRank,
                origSizeInputName = origSizeName,
                origSizeInputType = origSizeType,
                origSizeRank = origSizeRank,
                maskOutputCandidates = orderedNames,
                scoreOutputName = scoreOutputName,
                defaultProfile = defaultProfile
            )
        )
    }

    fun inspectPairSessions(
        s1: OrtSession,
        path1: String,
        s2: OrtSession,
        path2: String,
        originalNameHint: String? = null
    ): PairInspectOutcome {
        val enc1 = inspectAsEncoder(s1, path1)
        val dec2 = inspectAsDecoder(s2)
        if (enc1 != null && dec2 != null) {
            val map = matchEncoderOutputsToDecoder(s1, dec2)
            if (map != null) {
                val prof = detectDefaultPairProfile(enc1, dec2, originalNameHint ?: File(path1).name)
                return PairInspectOutcome(path1, path2, enc1, dec2, map, prof, null)
            }
        }
        val enc2 = inspectAsEncoder(s2, path2)
        val dec1 = inspectAsDecoder(s1)
        if (enc2 != null && dec1 != null) {
            val map = matchEncoderOutputsToDecoder(s2, dec1)
            if (map != null) {
                val prof = detectDefaultPairProfile(enc2, dec1, originalNameHint ?: File(path2).name)
                return PairInspectOutcome(path2, path1, enc2, dec1, map, prof, null)
            }
        }

        val sig1 = describeSessionSignature(File(path1).name, s1)
        val sig2 = describeSessionSignature(File(path2).name, s2)
        return PairInspectOutcome(
            errorMsg = "Could not match encoder + decoder ONNX pair ($sig1 vs $sig2)."
        )
    }

    private fun describeSessionSignature(name: String, session: OrtSession): String {
        val ins = session.inputInfo.entries.joinToString(", ") { (k, v) ->
            val ti = v.info as? TensorInfo
            "$k:${ti?.shape?.contentToString() ?: "?"}"
        }
        val outs = session.outputInfo.entries.joinToString(", ") { (k, v) ->
            val ti = v.info as? TensorInfo
            "$k:${ti?.shape?.contentToString() ?: "?"}"
        }
        return "$name[in=($ins), out=($outs)]"
    }

    private fun inspectAsEncoder(session: OrtSession, path: String? = null): EncoderSpec? {
        val inputs = session.inputInfo
        val outputs = session.outputInfo
        if (inputs.isEmpty() || outputs.isEmpty()) return null

        val hasDecoderInputs = inputs.keys.any { k ->
            val l = k.lowercase(Locale.US)
            l in setOf("point_coords", "coords", "points", "point_labels", "labels", "image_embeddings", "image_embed", "mask_input")
        }
        if (hasDecoderInputs) return null

        var imageInputName: String? = null
        var imageInfo: TensorInfo? = null
        var origSizeName: String? = null
        var origSizeType: OnnxJavaType? = null
        var origSizeRank = 1

        for ((name, node) in inputs) {
            val ti = node.info as? TensorInfo ?: return null
            val lower = name.lowercase(Locale.US)
            if (lower in setOf("orig_im_size", "im_size", "original_size", "image_size", "orig_size")) {
                origSizeName = name
                origSizeType = ti.type
                origSizeRank = ti.shape.size
            } else if ((ti.shape.size == 4 || ti.shape.size == 3) && imageInputName == null) {
                imageInputName = name
                imageInfo = ti
            } else {
                return null
            }
        }

        val imgName = imageInputName ?: return null
        val ti = imageInfo ?: return null
        if (ti.type != OnnxJavaType.FLOAT && ti.type != OnnxJavaType.FLOAT16 && ti.type != OnnxJavaType.UINT8) return null

        val s = ti.shape
        val isNchw: Boolean
        val rawH: Long
        val rawW: Long
        when (s.size) {
            4 -> {
                isNchw = !(s[3] == 3L && s[1] != 3L)
                rawH = if (isNchw) s[2] else s[1]
                rawW = if (isNchw) s[3] else s[2]
            }
            3 -> {
                isNchw = (s[0] == 3L && s[2] != 3L)
                rawH = if (isNchw) s[1] else s[0]
                rawW = if (isNchw) s[2] else s[1]
            }
            else -> return null
        }

        val isDynamicSpatial = (rawH <= 0L || rawW <= 0L)
        val inputH = if (rawH in 16L..2048L) rawH.toInt() else 1024
        val inputW = if (rawW in 16L..2048L) rawW.toInt() else 1024

        val isPreprocessWrapper = (path?.let { p ->
            val l = File(p).name.lowercase(Locale.US)
            l.contains("preprocess") || l.contains("prep")
        } ?: false) || session.inputInfo.keys.any {
            val l = it.lowercase(Locale.US)
            l.contains("preprocess") || l.contains("prep")
        }

        return EncoderSpec(
            imageInputName = imgName,
            imageInputType = ti.type,
            imageRank = s.size,
            isDynamicSpatial = isDynamicSpatial,
            isNchw = isNchw,
            inputW = inputW,
            inputH = inputH,
            origSizeInputName = origSizeName,
            origSizeInputType = origSizeType,
            origSizeRank = origSizeRank,
            outputNames = outputs.keys.toList(),
            isPreprocessWrapper = isPreprocessWrapper
        )
    }

    private fun inspectAsDecoder(session: OrtSession): DecoderSpec? {
        val inputs = session.inputInfo
        val outputs = session.outputInfo
        if (inputs.isEmpty() || outputs.isEmpty()) return null

        val embeddingInputs = mutableMapOf<String, TensorInfo>()
        var coordsName: String? = null
        var coordsType: OnnxJavaType? = null
        var labelsName: String? = null
        var labelsType: OnnxJavaType? = null
        var boxesName: String? = null
        var boxesType: OnnxJavaType? = null
        var boxesRank = 0
        var maskInName: String? = null
        var maskInType: OnnxJavaType? = null
        var maskInH = 256
        var maskInW = 256
        var hasMaskName: String? = null
        var hasMaskType: OnnxJavaType? = null
        var hasMaskRank = 1
        var origSizeName: String? = null
        var origSizeType: OnnxJavaType? = null
        var origSizeRank = 1

        for ((name, node) in inputs) {
            val ti = node.info as? TensorInfo ?: return null
            val lower = name.lowercase(Locale.US)
            when {
                lower in setOf("point_coords", "coords", "points", "input_points", "points_coord") -> {
                    coordsName = name
                    coordsType = ti.type
                }
                lower in setOf("point_labels", "labels", "input_labels", "point_label") -> {
                    labelsName = name
                    labelsType = ti.type
                }
                lower in setOf("boxes", "box_coords", "bboxes", "input_boxes", "box") -> {
                    boxesName = name
                    boxesType = ti.type
                    boxesRank = ti.shape.size
                }
                lower in setOf("mask_input", "prev_mask", "low_res_mask_input", "masks_input") -> {
                    maskInName = name
                    maskInType = ti.type
                    if (ti.shape.size == 4) {
                        maskInH = if (ti.shape[2] in 16L..2048L) ti.shape[2].toInt() else 256
                        maskInW = if (ti.shape[3] in 16L..2048L) ti.shape[3].toInt() else 256
                    }
                }
                lower in setOf("has_mask_input", "has_mask") -> {
                    hasMaskName = name
                    hasMaskType = ti.type
                    hasMaskRank = ti.shape.size
                }
                lower in setOf("orig_im_size", "im_size", "original_size", "image_size", "orig_size") -> {
                    origSizeName = name
                    origSizeType = ti.type
                    origSizeRank = ti.shape.size
                }
                else -> {
                    embeddingInputs[name] = ti
                }
            }
        }

        if (embeddingInputs.isEmpty() || (coordsName == null && boxesName == null)) {
            return null
        }

        val maskCandidates = mutableListOf<Pair<String, Int>>()
        var scoreOutName: String? = null

        for ((name, node) in outputs) {
            val ti = node.info as? TensorInfo ?: continue
            val shape = ti.shape
            val lower = name.lowercase(Locale.US)
            if ((shape.size == 2 && (shape[1] <= 8L) && (lower.contains("iou") || lower.contains("score"))) ||
                (shape.size == 1 && (shape[0] <= 8L) && (lower.contains("iou") || lower.contains("score")))
            ) {
                if (scoreOutName == null) scoreOutName = name
                continue
            }

            val isValidMaskTensor = when (shape.size) {
                4 -> shape[1] <= 16L || shape[3] <= 16L
                3 -> shape[0] <= 16L || shape[2] <= 16L
                2 -> (shape[0] >= 16L || shape[0] <= 0L) && (shape[1] >= 16L || shape[1] <= 0L)
                else -> false
            }
            if (isValidMaskTensor) {
                var priority = 1
                if (lower.contains("mask") || lower.contains("alpha") || lower.contains("matte") || lower.contains("pred")) priority += 5
                if (lower.contains("high_res") || lower == "masks") priority += 3
                if (shape.size == 4) priority += 2
                maskCandidates.add(name to priority)
            }
        }

        if (maskCandidates.isEmpty()) return null

        val sortedCandidates = maskCandidates.sortedByDescending { it.second }.map { it.first }
        return DecoderSpec(
            embeddingInputs = embeddingInputs,
            coordsInputName = coordsName,
            coordsInputType = coordsType,
            labelsInputName = labelsName,
            labelsInputType = labelsType,
            boxesInputName = boxesName,
            boxesInputType = boxesType,
            boxesRank = boxesRank,
            maskInputName = maskInName,
            maskInputType = maskInType,
            maskInputH = maskInH,
            maskInputW = maskInW,
            hasMaskInputName = hasMaskName,
            hasMaskInputType = hasMaskType,
            hasMaskInputRank = hasMaskRank,
            origSizeInputName = origSizeName,
            origSizeInputType = origSizeType,
            origSizeRank = origSizeRank,
            maskOutputCandidates = sortedCandidates,
            scoreOutputName = scoreOutName
        )
    }

    private fun shapesCompatible(encShape: LongArray, decShape: LongArray): Boolean {
        if (encShape.size != decShape.size) return false
        for (i in encShape.indices) {
            val e = encShape[i]
            val d = decShape[i]
            if (e > 0L && d > 0L && e != d) return false
        }
        return true
    }

    private fun matchEncoderOutputsToDecoder(
        encoder: OrtSession,
        decoderSpec: DecoderSpec
    ): Map<String, String>? {
        val encOutputInfo = encoder.outputInfo
        val encOutputs = encOutputInfo.keys.toList()
        val decEmbKeys = decoderSpec.embeddingInputs.keys.toList()
        if (encOutputs.isEmpty() || decEmbKeys.isEmpty()) return null

        val result = mutableMapOf<String, String>()
        val usedEncOutputs = mutableSetOf<String>()

        for (decName in decEmbKeys) {
            val decLower = decName.lowercase(Locale.US)
            val matched = encOutputs.firstOrNull { it == decName && it !in usedEncOutputs }
                ?: encOutputs.firstOrNull { it.equals(decName, ignoreCase = true) && it !in usedEncOutputs }
                ?: when {
                    decLower in setOf("image_embeddings", "image_embed", "embeddings", "img_embed", "image_embedding") ->
                        encOutputs.firstOrNull {
                            it !in usedEncOutputs && it.lowercase(Locale.US) in setOf(
                                "image_embeddings", "image_embed", "embeddings", "img_embed", "image_embedding"
                            )
                        }
                    decLower in setOf("interm_embeddings", "early_embeddings", "interm_embeds", "hq_feats", "interm_embedding") ->
                        encOutputs.firstOrNull {
                            it !in usedEncOutputs && it.lowercase(Locale.US) in setOf(
                                "interm_embeddings", "early_embeddings", "interm_embeds", "hq_feats", "interm_embedding"
                            )
                        }
                    decLower.contains("high_res") ->
                        encOutputs.firstOrNull {
                            it !in usedEncOutputs && it.lowercase(Locale.US).contains("high_res") &&
                                shapesCompatible(
                                    (encOutputInfo[it]?.info as? TensorInfo)?.shape ?: longArrayOf(),
                                    decoderSpec.embeddingInputs[decName]?.shape ?: longArrayOf()
                                )
                        }
                    else -> null
                }
            if (matched != null) {
                result[decName] = matched
                usedEncOutputs.add(matched)
            }
        }

        val remainingDec = decEmbKeys.filter { it !in result }
        if (remainingDec.isNotEmpty()) {
            for (decName in remainingDec) {
                val decShape = decoderSpec.embeddingInputs[decName]?.shape ?: continue
                val shapeMatch = encOutputs.firstOrNull { encName ->
                    if (encName in usedEncOutputs) return@firstOrNull false
                    val encShape = (encOutputInfo[encName]?.info as? TensorInfo)?.shape ?: return@firstOrNull false
                    shapesCompatible(encShape, decShape)
                }
                if (shapeMatch != null) {
                    result[decName] = shapeMatch
                    usedEncOutputs.add(shapeMatch)
                }
            }
        }

        val finalUnmatchedDec = decEmbKeys.filter { it !in result }
        val finalUnmatchedEnc = encOutputs.filter { it !in usedEncOutputs }
        if (finalUnmatchedDec.size == 1 && finalUnmatchedEnc.size == 1) {
            result[finalUnmatchedDec[0]] = finalUnmatchedEnc[0]
            usedEncOutputs.add(finalUnmatchedEnc[0])
        }

        return if (result.size == decEmbKeys.size) result else null
    }

    fun runSingleModel(
        env: OrtEnvironment,
        session: OrtSession,
        spec: SingleModelSpec,
        profile: CustomVisionSlotProfile,
        sourceBmp: Bitmap,
        finalPrompts: SamPromptOptions,
        trackedPins: List<TrackedPinState>,
        outW: Int,
        outH: Int,
        temporalState: TemporalMaskState?,
        tSec: Float,
        isImage: Boolean,
        selectWholeObjectIdx: (FloatArray, Int, Int, Int, Int, Int, FloatArray?, List<List<Float>>) -> Int,
        resizeMaskFn: (FloatArray, Int, Int, Int, Int) -> FloatArray
    ): InferOutput? {
        val (inW, inH) = resolveTargetInputDims(
            baseW = spec.inputW,
            baseH = spec.inputH,
            isDynamicSpatial = spec.isDynamicSpatial,
            cap = profile.inputSizeCap
        )
        val useAspectPadding = true
        val (validW, validH) = computeLetterboxSize(sourceBmp.width, sourceBmp.height, inW, inH)

        val prepBmp = Bitmap.createBitmap(inW, inH, Bitmap.Config.ARGB_8888)
        val createdTensors = mutableListOf<OnnxTensor>()
        try {
            val canvas = Canvas(prepBmp)
            canvas.drawColor(Color.BLACK)
            canvas.drawBitmap(
                sourceBmp,
                Rect(0, 0, sourceBmp.width, sourceBmp.height),
                Rect(0, 0, validW, validH),
                scalePaint
            )

            val plane = inW * inH
            val pixels = IntArray(plane)
            prepBmp.getPixels(pixels, 0, inW, 0, 0, inW, inH)

            val effectiveNorm = resolveEffectiveNorm(
                profile = profile,
                defaultNorm = spec.defaultProfile.normPreset,
                raw255Default = false
            )
            val inputs = mutableMapOf<String, OnnxTensor>()
            val imgTensor = createImageTensor(
                env = env,
                pixels = pixels,
                inW = inW,
                inH = inH,
                validW = validW,
                validH = validH,
                isNchw = spec.isNchw,
                type = spec.imageInputType,
                rank = 4,
                normPreset = effectiveNorm,
                raw255Float = false
            )
            inputs[spec.imageInputName] = imgTensor
            createdTensors.add(imgTensor)

            if (spec.coordsInputName != null || spec.labelsInputName != null || spec.boxesInputName != null) {
                attachPromptTensors(
                    env = env,
                    inputs = inputs,
                    createdTensors = createdTensors,
                    coordsInputName = spec.coordsInputName,
                    coordsInputType = spec.coordsInputType,
                    labelsInputName = spec.labelsInputName,
                    labelsInputType = spec.labelsInputType,
                    boxesInputName = spec.boxesInputName,
                    boxesInputType = spec.boxesInputType,
                    boxesRank = spec.boxesRank,
                    maskInputName = spec.maskInputName,
                    maskInputType = spec.maskInputType,
                    maskInputH = spec.maskInputH,
                    maskInputW = spec.maskInputW,
                    hasMaskInputName = spec.hasMaskInputName,
                    hasMaskInputType = spec.hasMaskInputType,
                    hasMaskInputRank = spec.hasMaskInputRank,
                    origSizeInputName = spec.origSizeInputName,
                    origSizeInputType = spec.origSizeInputType,
                    origSizeRank = spec.origSizeRank,
                    finalPrompts = finalPrompts,
                    trackedPins = trackedPins,
                    promptSpaceW = validW,
                    promptSpaceH = validH,
                    origOutW = outW,
                    origOutH = outH,
                    temporalState = temporalState,
                    tSec = tSec,
                    isImage = isImage,
                    resizeMaskFn = resizeMaskFn
                )
            } else if (spec.origSizeInputName != null && spec.origSizeInputType != null) {
                val sizeShape = if (spec.origSizeRank == 2) longArrayOf(1, 2) else longArrayOf(2)
                val sTensor = createNumericTensor(
                    env = env,
                    values = floatArrayOf(outH.toFloat(), outW.toFloat()),
                    shape = sizeShape,
                    type = spec.origSizeInputType
                )
                inputs[spec.origSizeInputName] = sTensor
                createdTensors.add(sTensor)
            }

            val chosenMaskOutName = pickOutputHeadName(
                candidates = spec.maskOutputCandidates,
                profile = profile,
                defaultHeadMode = spec.defaultProfile.outputHeadMode
            )

            session.run(inputs).use { results ->
                return extractMaskFromOrtResults(
                    results = results,
                    maskOutputName = chosenMaskOutName,
                    scoreOutputName = spec.scoreOutputName,
                    finalPrompts = finalPrompts,
                    validW = validW,
                    validH = validH,
                    inW = inW,
                    inH = inH,
                    outW = outW,
                    outH = outH,
                    useAspectPadding = useAspectPadding,
                    persistVideoMask = (!isImage && spec.maskInputName != null),
                    tSec = tSec,
                    activationMode = resolveEffectiveActivation(profile, spec.defaultProfile.activationMode),
                    invertMask = profile.invertMask,
                    selectWholeObjectIdx = selectWholeObjectIdx,
                    resizeMaskFn = resizeMaskFn
                )
            }
        } finally {
            createdTensors.forEach { runCatching { it.close() } }
            if (!prepBmp.isRecycled) prepBmp.recycle()
        }
    }

    fun runPairModel(
        env: OrtEnvironment,
        bundle: PairModelBundle,
        profile: CustomVisionSlotProfile,
        workBmp: Bitmap,
        cachedPairOutputs: Map<String, Pair<FloatArray, LongArray>>?,
        finalPrompts: SamPromptOptions,
        trackedPins: List<TrackedPinState>,
        outW: Int,
        outH: Int,
        temporalState: TemporalMaskState?,
        tSec: Float,
        isImage: Boolean,
        selectWholeObjectIdx: (FloatArray, Int, Int, Int, Int, Int, FloatArray?, List<List<Float>>) -> Int,
        resizeMaskFn: (FloatArray, Int, Int, Int, Int) -> FloatArray
    ): InferOutput? {
        val encSpec = bundle.encoderSpec
        val decSpec = bundle.decoderSpec

        val isRank3Preprocess = (encSpec.imageRank == 3 && encSpec.isDynamicSpatial)
        val isPreprocess = encSpec.isPreprocessWrapper || isRank3Preprocess
        val (inW, inH) = if (isRank3Preprocess) {
            workBmp.width to workBmp.height
        } else {
            resolveTargetInputDims(
                baseW = encSpec.inputW,
                baseH = encSpec.inputH,
                isDynamicSpatial = encSpec.isDynamicSpatial,
                cap = profile.inputSizeCap
            )
        }

        val scale1024 = 1024f / max(workBmp.width, workBmp.height).coerceAtLeast(1).toFloat()
        val (validW, validH) = if (isRank3Preprocess) {
            workBmp.width to workBmp.height
        } else {
            computeLetterboxSize(workBmp.width, workBmp.height, inW, inH)
        }
        val promptSpaceW = if (isRank3Preprocess) {
            (workBmp.width * scale1024).roundToInt().coerceIn(1, 1024)
        } else {
            validW
        }
        val promptSpaceH = if (isRank3Preprocess) {
            (workBmp.height * scale1024).roundToInt().coerceIn(1, 1024)
        } else {
            validH
        }

        var newlyComputedEnc: Map<String, Pair<FloatArray, LongArray>>? = null
        val encOutputs: Map<String, Pair<FloatArray, LongArray>> = if (cachedPairOutputs != null) {
            cachedPairOutputs
        } else {
            val prepBmp: Bitmap
            val shouldRecyclePrep: Boolean
            if (isRank3Preprocess) {
                prepBmp = workBmp
                shouldRecyclePrep = false
            } else {
                val bmp = Bitmap.createBitmap(inW, inH, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(bmp)
                canvas.drawBitmap(
                    workBmp,
                    Rect(0, 0, workBmp.width, workBmp.height),
                    Rect(0, 0, validW, validH),
                    scalePaint
                )
                prepBmp = bmp
                shouldRecyclePrep = true
            }

            val plane = inW * inH
            val pixels = IntArray(plane)
            prepBmp.getPixels(pixels, 0, inW, 0, 0, inW, inH)
            if (shouldRecyclePrep && !prepBmp.isRecycled) prepBmp.recycle()

            val effectiveNorm = resolveEffectiveNorm(
                profile = profile,
                defaultNorm = bundle.defaultProfile.normPreset,
                raw255Default = isPreprocess
            )
            val imgTensor = createImageTensor(
                env = env,
                pixels = pixels,
                inW = inW,
                inH = inH,
                validW = validW,
                validH = validH,
                isNchw = encSpec.isNchw,
                type = encSpec.imageInputType,
                rank = encSpec.imageRank,
                normPreset = effectiveNorm,
                raw255Float = isPreprocess && profile.normPreset == CustomNormPreset.AUTO
            )
            val encCreated = mutableListOf<OnnxTensor>(imgTensor)
            val encInputs = mutableMapOf<String, OnnxTensor>(encSpec.imageInputName to imgTensor)
            if (encSpec.origSizeInputName != null && encSpec.origSizeInputType != null) {
                val sizeShape = if (encSpec.origSizeRank == 2) longArrayOf(1, 2) else longArrayOf(2)
                val sTensor = createNumericTensor(
                    env = env,
                    values = floatArrayOf(outH.toFloat(), outW.toFloat()),
                    shape = sizeShape,
                    type = encSpec.origSizeInputType
                )
                encInputs[encSpec.origSizeInputName] = sTensor
                encCreated.add(sTensor)
            }

            val collected = mutableMapOf<String, Pair<FloatArray, LongArray>>()
            try {
                bundle.encoderSession.run(encInputs).use { encRes ->
                    for (entry in encRes) {
                        val outName = entry.key
                        val t = entry.value as? OnnxTensor ?: continue
                        val arr = extractTensorAsFloatArray(t) ?: continue
                        collected[outName] = arr to t.info.shape
                    }
                }
            } finally {
                encCreated.forEach { runCatching { it.close() } }
            }
            if (collected.isEmpty()) return null
            newlyComputedEnc = collected
            collected
        }

        val decInputs = mutableMapOf<String, OnnxTensor>()
        val createdTensors = mutableListOf<OnnxTensor>()
        try {
            for ((decName, ti) in decSpec.embeddingInputs) {
                val encOutName = bundle.encoderToDecoderMap[decName] ?: continue
                val (arr, shape) = encOutputs[encOutName] ?: return null
                val tensor = createNumericTensor(env, arr, shape, ti.type)
                decInputs[decName] = tensor
                createdTensors.add(tensor)
            }

            val coordsList = mutableListOf<Float>()
            val labelsList = mutableListOf<Float>()
            if (decSpec.boxesInputName == null) {
                for (box in finalPrompts.boxes) {
                    if (box.size >= 4) {
                        coordsList.add(box[0].coerceIn(0f, 1f) * promptSpaceW.toFloat())
                        coordsList.add(box[1].coerceIn(0f, 1f) * promptSpaceH.toFloat())
                        labelsList.add(2.0f)
                        coordsList.add((box[0] + box[2]).coerceIn(0f, 1f) * promptSpaceW.toFloat())
                        coordsList.add((box[1] + box[3]).coerceIn(0f, 1f) * promptSpaceH.toFloat())
                        labelsList.add(3.0f)
                    }
                }
            }
            for (pt in finalPrompts.points) {
                coordsList.add(pt.x.coerceIn(0f, 1f) * promptSpaceW.toFloat())
                coordsList.add(pt.y.coerceIn(0f, 1f) * promptSpaceH.toFloat())
                labelsList.add(pt.label.toFloat())
            }
            if (decSpec.boxesInputName == null && finalPrompts.boxes.isEmpty() && finalPrompts.points.isNotEmpty()) {
                coordsList.add(0f); coordsList.add(0f); labelsList.add(-1f)
            }
            if (labelsList.isEmpty()) {
                coordsList.add(promptSpaceW * 0.5f); coordsList.add(promptSpaceH * 0.5f); labelsList.add(1f)
            }

            val numPts = labelsList.size.coerceAtLeast(1)
            if (decSpec.coordsInputName != null && decSpec.coordsInputType != null) {
                val t = createFloatLikeTensor(env, coordsList.toFloatArray(), longArrayOf(1, numPts.toLong(), 2), decSpec.coordsInputType)
                decInputs[decSpec.coordsInputName] = t
                createdTensors.add(t)
            }
            if (decSpec.labelsInputName != null && decSpec.labelsInputType != null) {
                val t = createNumericTensor(env, labelsList.toFloatArray(), longArrayOf(1, numPts.toLong()), decSpec.labelsInputType)
                decInputs[decSpec.labelsInputName] = t
                createdTensors.add(t)
            }
            if (decSpec.boxesInputName != null && decSpec.boxesInputType != null) {
                val boxVals = if (finalPrompts.boxes.isNotEmpty() && finalPrompts.boxes[0].size >= 4) {
                    val b = finalPrompts.boxes[0]
                    floatArrayOf(
                        b[0].coerceIn(0f, 1f) * promptSpaceW.toFloat(),
                        b[1].coerceIn(0f, 1f) * promptSpaceH.toFloat(),
                        (b[0] + b[2]).coerceIn(0f, 1f) * promptSpaceW.toFloat(),
                        (b[1] + b[3]).coerceIn(0f, 1f) * promptSpaceH.toFloat()
                    )
                } else {
                    floatArrayOf(0f, 0f, promptSpaceW.toFloat(), promptSpaceH.toFloat())
                }
                val bShape = if (decSpec.boxesRank == 2) longArrayOf(1, 4) else longArrayOf(1, 1, 4)
                val t = createFloatLikeTensor(env, boxVals, bShape, decSpec.boxesInputType)
                decInputs[decSpec.boxesInputName] = t
                createdTensors.add(t)
            }

            if (decSpec.maskInputName != null && decSpec.maskInputType != null) {
                val mhIn = decSpec.maskInputH
                val mwIn = decSpec.maskInputW
                val canReusePrevVideoMask = !isImage &&
                    trackedPins.isEmpty() &&
                    temporalState != null &&
                    temporalState.outW == outW &&
                    temporalState.outH == outH &&
                    temporalState.frameTimeSec >= 0f &&
                    tSec >= temporalState.frameTimeSec &&
                    (tSec - temporalState.frameTimeSec) <= 0.35f

                val maskArr = if (canReusePrevVideoMask && temporalState != null) {
                    if (temporalState.lowResW == mwIn &&
                        temporalState.lowResH == mhIn &&
                        temporalState.lowResMask.size == mwIn * mhIn
                    ) {
                        temporalState.lowResMask
                    } else {
                        resizeMaskFn(
                            temporalState.lowResMask,
                            temporalState.lowResW,
                            temporalState.lowResH,
                            mwIn,
                            mhIn
                        )
                    }
                } else {
                    FloatArray(mwIn * mhIn)
                }

                val mTensor = createFloatLikeTensor(env, maskArr, longArrayOf(1, 1, mhIn.toLong(), mwIn.toLong()), decSpec.maskInputType)
                decInputs[decSpec.maskInputName] = mTensor
                createdTensors.add(mTensor)

                if (decSpec.hasMaskInputName != null && decSpec.hasMaskInputType != null) {
                    val flagVal = if (canReusePrevVideoMask) 1f else 0f
                    val flagShape = if (decSpec.hasMaskInputRank == 0) longArrayOf() else longArrayOf(1)
                    val hTensor = createNumericTensor(env, floatArrayOf(flagVal), flagShape, decSpec.hasMaskInputType)
                    decInputs[decSpec.hasMaskInputName] = hTensor
                    createdTensors.add(hTensor)
                }
            } else if (decSpec.hasMaskInputName != null && decSpec.hasMaskInputType != null) {
                val flagShape = if (decSpec.hasMaskInputRank == 0) longArrayOf() else longArrayOf(1)
                val hTensor = createNumericTensor(env, floatArrayOf(0f), flagShape, decSpec.hasMaskInputType)
                decInputs[decSpec.hasMaskInputName] = hTensor
                createdTensors.add(hTensor)
            }

            if (decSpec.origSizeInputName != null && decSpec.origSizeInputType != null) {
                val sizeShape = if (decSpec.origSizeRank == 2) longArrayOf(1, 2) else longArrayOf(2)
                val origH = if (isPreprocess && !isRank3Preprocess) inH.toFloat() else outH.toFloat()
                val origW = if (isPreprocess && !isRank3Preprocess) inW.toFloat() else outW.toFloat()
                val sTensor = createNumericTensor(env, floatArrayOf(origH, origW), sizeShape, decSpec.origSizeInputType)
                decInputs[decSpec.origSizeInputName] = sTensor
                createdTensors.add(sTensor)
            }

            val refGridW = if (isRank3Preprocess) 1024 else inW
            val refGridH = if (isRank3Preprocess) 1024 else inH
            val chosenMaskOut = pickOutputHeadName(
                candidates = decSpec.maskOutputCandidates,
                profile = profile,
                defaultHeadMode = bundle.defaultProfile.outputHeadMode
            )

            bundle.decoderSession.run(decInputs).use { decRes ->
                val out = extractMaskFromOrtResults(
                    results = decRes,
                    maskOutputName = chosenMaskOut,
                    scoreOutputName = decSpec.scoreOutputName,
                    finalPrompts = finalPrompts,
                    validW = promptSpaceW,
                    validH = promptSpaceH,
                    inW = refGridW,
                    inH = refGridH,
                    outW = outW,
                    outH = outH,
                    useAspectPadding = !isPreprocess,
                    persistVideoMask = (!isImage && decSpec.maskInputName != null),
                    tSec = tSec,
                    activationMode = resolveEffectiveActivation(profile, bundle.defaultProfile.activationMode),
                    invertMask = profile.invertMask,
                    selectWholeObjectIdx = selectWholeObjectIdx,
                    resizeMaskFn = resizeMaskFn
                ) ?: return null

                return out.copy(updatedPairOutputs = newlyComputedEnc)
            }
        } finally {
            createdTensors.forEach { runCatching { it.close() } }
        }
    }

    private fun attachPromptTensors(
        env: OrtEnvironment,
        inputs: MutableMap<String, OnnxTensor>,
        createdTensors: MutableList<OnnxTensor>,
        coordsInputName: String?,
        coordsInputType: OnnxJavaType?,
        labelsInputName: String?,
        labelsInputType: OnnxJavaType?,
        boxesInputName: String?,
        boxesInputType: OnnxJavaType?,
        boxesRank: Int,
        maskInputName: String?,
        maskInputType: OnnxJavaType?,
        maskInputH: Int,
        maskInputW: Int,
        hasMaskInputName: String?,
        hasMaskInputType: OnnxJavaType?,
        hasMaskInputRank: Int,
        origSizeInputName: String?,
        origSizeInputType: OnnxJavaType?,
        origSizeRank: Int,
        finalPrompts: SamPromptOptions,
        trackedPins: List<TrackedPinState>,
        promptSpaceW: Int,
        promptSpaceH: Int,
        origOutW: Int,
        origOutH: Int,
        temporalState: TemporalMaskState?,
        tSec: Float,
        isImage: Boolean,
        resizeMaskFn: (FloatArray, Int, Int, Int, Int) -> FloatArray
    ) {
        val coordsList = mutableListOf<Float>()
        val labelsList = mutableListOf<Float>()
        if (boxesInputName == null) {
            for (box in finalPrompts.boxes) {
                if (box.size >= 4) {
                    coordsList.add(box[0].coerceIn(0f, 1f) * promptSpaceW.toFloat())
                    coordsList.add(box[1].coerceIn(0f, 1f) * promptSpaceH.toFloat())
                    labelsList.add(2.0f)
                    coordsList.add((box[0] + box[2]).coerceIn(0f, 1f) * promptSpaceW.toFloat())
                    coordsList.add((box[1] + box[3]).coerceIn(0f, 1f) * promptSpaceH.toFloat())
                    labelsList.add(3.0f)
                }
            }
        }
        for (pt in finalPrompts.points) {
            coordsList.add(pt.x.coerceIn(0f, 1f) * promptSpaceW.toFloat())
            coordsList.add(pt.y.coerceIn(0f, 1f) * promptSpaceH.toFloat())
            labelsList.add(pt.label.toFloat())
        }
        if (boxesInputName == null && finalPrompts.boxes.isEmpty() && finalPrompts.points.isNotEmpty()) {
            coordsList.add(0f)
            coordsList.add(0f)
            labelsList.add(-1f)
        }
        if (labelsList.isEmpty()) {
            coordsList.add(promptSpaceW * 0.5f)
            coordsList.add(promptSpaceH * 0.5f)
            labelsList.add(1f)
        }

        val numPts = labelsList.size.coerceAtLeast(1)
        if (coordsInputName != null && coordsInputType != null) {
            val t = createFloatLikeTensor(env, coordsList.toFloatArray(), longArrayOf(1, numPts.toLong(), 2), coordsInputType)
            inputs[coordsInputName] = t
            createdTensors.add(t)
        }
        if (labelsInputName != null && labelsInputType != null) {
            val t = createNumericTensor(env, labelsList.toFloatArray(), longArrayOf(1, numPts.toLong()), labelsInputType)
            inputs[labelsInputName] = t
            createdTensors.add(t)
        }
        if (boxesInputName != null && boxesInputType != null) {
            val boxVals = if (finalPrompts.boxes.isNotEmpty() && finalPrompts.boxes[0].size >= 4) {
                val b = finalPrompts.boxes[0]
                floatArrayOf(
                    b[0].coerceIn(0f, 1f) * promptSpaceW.toFloat(),
                    b[1].coerceIn(0f, 1f) * promptSpaceH.toFloat(),
                    (b[0] + b[2]).coerceIn(0f, 1f) * promptSpaceW.toFloat(),
                    (b[1] + b[3]).coerceIn(0f, 1f) * promptSpaceH.toFloat()
                )
            } else {
                floatArrayOf(0f, 0f, promptSpaceW.toFloat(), promptSpaceH.toFloat())
            }
            val bShape = if (boxesRank == 2) longArrayOf(1, 4) else longArrayOf(1, 1, 4)
            val t = createFloatLikeTensor(env, boxVals, bShape, boxesInputType)
            inputs[boxesInputName] = t
            createdTensors.add(t)
        }

        if (maskInputName != null && maskInputType != null) {
            val mhIn = maskInputH
            val mwIn = maskInputW
            val canReusePrevVideoMask = !isImage &&
                trackedPins.isEmpty() &&
                temporalState != null &&
                temporalState.outW == origOutW &&
                temporalState.outH == origOutH &&
                temporalState.frameTimeSec >= 0f &&
                tSec >= temporalState.frameTimeSec &&
                (tSec - temporalState.frameTimeSec) <= 0.35f

            val maskArr = if (canReusePrevVideoMask && temporalState != null) {
                if (temporalState.lowResW == mwIn &&
                    temporalState.lowResH == mhIn &&
                    temporalState.lowResMask.size == mwIn * mhIn
                ) {
                    temporalState.lowResMask
                } else {
                    resizeMaskBilinear(
                        temporalState.lowResMask,
                        temporalState.lowResW,
                        temporalState.lowResH,
                        mwIn,
                        mhIn
                    )
                }
            } else {
                FloatArray(mwIn * mhIn)
            }

            val mTensor = createFloatLikeTensor(
                env,
                maskArr,
                longArrayOf(1, 1, maskInputH.toLong(), maskInputW.toLong()),
                maskInputType
            )
            inputs[maskInputName] = mTensor
            createdTensors.add(mTensor)

            if (hasMaskInputName != null && hasMaskInputType != null) {
                val flagVal = if (canReusePrevVideoMask) 1f else 0f
                val flagShape = if (hasMaskInputRank == 0) longArrayOf() else longArrayOf(1)
                val hTensor = createNumericTensor(env, floatArrayOf(flagVal), flagShape, hasMaskInputType)
                inputs[hasMaskInputName] = hTensor
                createdTensors.add(hTensor)
            }
        } else if (hasMaskInputName != null && hasMaskInputType != null) {
            val flagShape = if (hasMaskInputRank == 0) longArrayOf() else longArrayOf(1)
            val hTensor = createNumericTensor(env, floatArrayOf(0f), flagShape, hasMaskInputType)
            inputs[hasMaskInputName] = hTensor
            createdTensors.add(hTensor)
        }

        if (origSizeInputName != null && origSizeInputType != null) {
            val sizeShape = if (origSizeRank == 2) longArrayOf(1, 2) else longArrayOf(2)
            val sTensor = createNumericTensor(
                env,
                floatArrayOf(origOutH.toFloat(), origOutW.toFloat()),
                sizeShape,
                origSizeInputType
            )
            inputs[origSizeInputName] = sTensor
            createdTensors.add(sTensor)
        }
    }

    private fun extractMaskFromOrtResults(
        results: OrtSession.Result,
        maskOutputName: String,
        scoreOutputName: String?,
        finalPrompts: SamPromptOptions,
        validW: Int,
        validH: Int,
        inW: Int,
        inH: Int,
        outW: Int,
        outH: Int,
        useAspectPadding: Boolean,
        persistVideoMask: Boolean,
        tSec: Float,
        activationMode: CustomActivationMode = CustomActivationMode.AUTO,
        invertMask: Boolean = false,
        selectWholeObjectIdx: (FloatArray, Int, Int, Int, Int, Int, FloatArray?, List<List<Float>>) -> Int = ::selectBestWholeObjectMaskIdx,
        resizeMaskFn: (FloatArray, Int, Int, Int, Int) -> FloatArray = ::resizeMaskBilinear
    ): InferOutput? {
        val outRaw = results.get(maskOutputName).orElse(null) as? OnnxTensor
            ?: (results[0] as? OnnxTensor)
            ?: return null

        var scoresArr: FloatArray? = null
        if (scoreOutputName != null) {
            val scTensor = results.get(scoreOutputName).orElse(null) as? OnnxTensor
            if (scTensor != null) {
                scoresArr = extractTensorAsFloatArray(scTensor)
            }
        }

        val outShape = outRaw.info.shape
        val numMasks: Int
        val mh: Int
        val mw: Int
        when (outShape.size) {
            4 -> {
                if (outShape[3] <= 16L && outShape[1] > 16L) {
                    numMasks = outShape[3].toInt().coerceAtLeast(1)
                    mh = outShape[1].toInt().coerceAtLeast(1)
                    mw = outShape[2].toInt().coerceAtLeast(1)
                } else {
                    numMasks = outShape[1].toInt().coerceAtLeast(1)
                    mh = outShape[2].toInt().coerceAtLeast(1)
                    mw = outShape[3].toInt().coerceAtLeast(1)
                }
            }
            3 -> {
                numMasks = outShape[0].toInt().coerceAtLeast(1)
                mh = outShape[1].toInt().coerceAtLeast(1)
                mw = outShape[2].toInt().coerceAtLeast(1)
            }
            2 -> {
                numMasks = 1
                mh = outShape[0].toInt().coerceAtLeast(1)
                mw = outShape[1].toInt().coerceAtLeast(1)
            }
            else -> return null
        }

        val rawFloats = extractTensorAsFloatArray(outRaw) ?: return null
        val planeSize = mh * mw
        if (rawFloats.size < planeSize) return null

        val alreadyOutputSize = (mw == outW && mh == outH && validW == inW && validH == inH)
        val mwValid = if (alreadyOutputSize || !useAspectPadding) {
            mw
        } else {
            ((mw.toFloat() * validW) / inW.coerceAtLeast(1).toFloat()).roundToInt().coerceIn(1, mw)
        }
        val mhValid = if (alreadyOutputSize || !useAspectPadding) {
            mh
        } else {
            ((mh.toFloat() * validH) / inH.coerceAtLeast(1).toFloat()).roundToInt().coerceIn(1, mh)
        }

        val treatAsLogits = when (activationMode) {
            CustomActivationMode.FORCE_SIGMOID -> true
            CustomActivationMode.ALREADY_PROBABILITY -> false
            CustomActivationMode.AUTO -> CustomOnnxModelAdapter.shouldTreatAsLogits(rawFloats, planeSize)
        }

        val pickedIdx = if (numMasks > 1) {
            if (treatAsLogits) {
                selectWholeObjectIdx(
                    rawFloats,
                    numMasks,
                    mw,
                    mh,
                    mwValid,
                    mhValid,
                    scoresArr,
                    finalPrompts.boxes
                )
            } else {
                scoresArr?.indices?.maxByOrNull { scoresArr[it] }?.coerceIn(0, numMasks - 1) ?: 0
            }
        } else {
            0
        }

        val croppedProb = FloatArray(mwValid * mhValid)
        val offset = pickedIdx * planeSize
        for (cy in 0 until mhValid) {
            val srcRow = offset + cy * mw
            val dstRow = cy * mwValid
            for (cx in 0 until mwValid) {
                val v = rawFloats.getOrElse(srcRow + cx) { -10f }
                val prob = if (treatAsLogits) {
                    (1.0f / (1.0f + exp(-v))).coerceIn(0f, 1f)
                } else {
                    v.coerceIn(0f, 1f)
                }
                croppedProb[dstRow + cx] = if (invertMask) (1.0f - prob) else prob
            }
        }

        val nextTemporal = if (persistVideoMask && treatAsLogits) {
            val lowResCopy = FloatArray(planeSize)
            System.arraycopy(rawFloats, offset, lowResCopy, 0, min(planeSize, rawFloats.size - offset))
            TemporalMaskState(
                lowResMask = lowResCopy,
                lowResW = mw,
                lowResH = mh,
                frameTimeSec = tSec,
                outW = outW,
                outH = outH
            )
        } else {
            null
        }

        val finalData = if (mwValid == outW && mhValid == outH) {
            croppedProb
        } else {
            resizeMaskFn(croppedProb, mwValid, mhValid, outW, outH)
        }
        return InferOutput(mask = MaskResult(outW, outH, finalData), nextTemporalState = nextTemporal)
    }

    private fun createImageTensor(
        env: OrtEnvironment,
        pixels: IntArray,
        inW: Int,
        inH: Int,
        validW: Int,
        validH: Int,
        isNchw: Boolean,
        type: OnnxJavaType,
        rank: Int = 4,
        normPreset: CustomNormPreset = CustomNormPreset.IMAGENET,
        raw255Float: Boolean = false
    ): OnnxTensor {
        val plane = inW * inH
        val shape = if (rank == 3) {
            if (isNchw) longArrayOf(3, inH.toLong(), inW.toLong()) else longArrayOf(inH.toLong(), inW.toLong(), 3)
        } else {
            if (isNchw) longArrayOf(1, 3, inH.toLong(), inW.toLong()) else longArrayOf(1, inH.toLong(), inW.toLong(), 3)
        }

        if (type == OnnxJavaType.UINT8) {
            val bb = ByteBuffer.allocateDirect(3 * plane).order(ByteOrder.nativeOrder())
            val arr = ByteArray(3 * plane)
            if (isNchw) {
                for (py in 0 until inH) {
                    val row = py * inW
                    val validY = py < validH
                    for (pxIdx in 0 until inW) {
                        val i = row + pxIdx
                        if (validY && pxIdx < validW) {
                            val px = pixels[i]
                            arr[i] = ((px shr 16) and 0xFF).toByte()
                            arr[plane + i] = ((px shr 8) and 0xFF).toByte()
                            arr[2 * plane + i] = (px and 0xFF).toByte()
                        }
                    }
                }
            } else {
                for (py in 0 until inH) {
                    val row = py * inW
                    val validY = py < validH
                    for (pxIdx in 0 until inW) {
                        val i = row + pxIdx
                        if (validY && pxIdx < validW) {
                            val px = pixels[i]
                            val base = i * 3
                            arr[base] = ((px shr 16) and 0xFF).toByte()
                            arr[base + 1] = ((px shr 8) and 0xFF).toByte()
                            arr[base + 2] = (px and 0xFF).toByte()
                        }
                    }
                }
            }
            bb.put(arr)
            bb.rewind()
            return OnnxTensor.createTensor(env, bb, shape, OnnxJavaType.UINT8)
        }

        val floatData = FloatArray(3 * plane)
        val params = CustomOnnxModelAdapter.normConstants(if (raw255Float) CustomNormPreset.SAM_RAW_255 else normPreset, raw255Float)
        val meanR = params[0]
        val meanG = params[1]
        val meanB = params[2]
        val invR = params[3]
        val invG = params[4]
        val invB = params[5]

        if (isNchw) {
            for (py in 0 until inH) {
                val row = py * inW
                if (py >= validH) {
                    for (pxIdx in 0 until inW) {
                        val i = row + pxIdx
                        floatData[i] = 0f
                        floatData[plane + i] = 0f
                        floatData[2 * plane + i] = 0f
                    }
                } else {
                    for (pxIdx in 0 until inW) {
                        val i = row + pxIdx
                        if (pxIdx >= validW) {
                            floatData[i] = 0f
                            floatData[plane + i] = 0f
                            floatData[2 * plane + i] = 0f
                        } else {
                            val px = pixels[i]
                            val r = ((px shr 16) and 0xFF).toFloat()
                            val g = ((px shr 8) and 0xFF).toFloat()
                            val b = (px and 0xFF).toFloat()
                            floatData[i] = (r - meanR) * invR
                            floatData[plane + i] = (g - meanG) * invG
                            floatData[2 * plane + i] = (b - meanB) * invB
                        }
                    }
                }
            }
        } else {
            for (py in 0 until inH) {
                val row = py * inW
                val validY = py < validH
                for (pxIdx in 0 until inW) {
                    val i = row + pxIdx
                    val base = i * 3
                    if (!validY || pxIdx >= validW) {
                        floatData[base] = 0f
                        floatData[base + 1] = 0f
                        floatData[base + 2] = 0f
                    } else {
                        val px = pixels[i]
                        val r = ((px shr 16) and 0xFF).toFloat()
                        val g = ((px shr 8) and 0xFF).toFloat()
                        val b = (px and 0xFF).toFloat()
                        floatData[base] = (r - meanR) * invR
                        floatData[base + 1] = (g - meanG) * invG
                        floatData[base + 2] = (b - meanB) * invB
                    }
                }
            }
        }

        return createFloatLikeTensor(env, floatData, shape, type)
    }

    private fun createFloatLikeTensor(
        env: OrtEnvironment,
        values: FloatArray,
        shape: LongArray,
        type: OnnxJavaType
    ): OnnxTensor {
        return if (type == OnnxJavaType.FLOAT16) {
            val sb = ByteBuffer.allocateDirect(values.size * 2)
                .order(ByteOrder.nativeOrder())
                .asShortBuffer()
            for (v in values) {
                sb.put(floatToFloat16(v))
            }
            sb.rewind()
            OnnxTensor.createTensor(env, sb, shape, OnnxJavaType.FLOAT16)
        } else {
            OnnxTensor.createTensor(env, FloatBuffer.wrap(values), shape)
        }
    }

    private fun createNumericTensor(
        env: OrtEnvironment,
        values: FloatArray,
        shape: LongArray,
        type: OnnxJavaType
    ): OnnxTensor {
        return when (type) {
            OnnxJavaType.INT64 -> {
                val arr = LongArray(values.size) { values[it].roundToInt().toLong() }
                OnnxTensor.createTensor(env, LongBuffer.wrap(arr), shape)
            }
            OnnxJavaType.INT32 -> {
                val arr = IntArray(values.size) { values[it].roundToInt() }
                OnnxTensor.createTensor(env, IntBuffer.wrap(arr), shape)
            }
            OnnxJavaType.BOOL -> {
                val arr = BooleanArray(values.size) { values[it] != 0f }
                OnnxTensor.createTensor(env, arr)
            }
            OnnxJavaType.FLOAT16 -> createFloatLikeTensor(env, values, shape, OnnxJavaType.FLOAT16)
            else -> OnnxTensor.createTensor(env, FloatBuffer.wrap(values), shape)
        }
    }

    private fun extractTensorAsFloatArray(tensor: OnnxTensor): FloatArray? {
        return when (tensor.info.type) {
            OnnxJavaType.UINT8 -> {
                val bb = tensor.byteBuffer ?: return null
                val out = FloatArray(bb.remaining())
                var idx = 0
                while (bb.hasRemaining()) {
                    out[idx++] = (bb.get().toInt() and 0xFF) / 255f
                }
                out
            }
            OnnxJavaType.FLOAT16 -> {
                val sb = tensor.shortBuffer
                    ?: tensor.byteBuffer?.order(ByteOrder.nativeOrder())?.asShortBuffer()
                    ?: return null
                val out = FloatArray(sb.remaining())
                var idx = 0
                while (sb.hasRemaining()) {
                    out[idx++] = CustomOnnxModelAdapter.float16ToFloat(sb.get())
                }
                out
            }
            else -> {
                val fb = tensor.floatBuffer ?: return null
                val out = FloatArray(fb.remaining())
                fb.get(out)
                out
            }
        }
    }

    private fun floatToFloat16(value: Float): Short = CustomOnnxModelAdapter.floatToFloat16(value)

    private fun computeCustomModelSignature(path: String?, decoderPath: String?, isImage: Boolean): Int {
        if (path.isNullOrBlank()) return 0
        val file = File(path)
        if (!file.exists()) return 0
        var h = if (isImage) 101 else 203
        h = h * 31 + path.hashCode()
        h = h * 31 + file.length().hashCode()
        h = h * 31 + file.lastModified().hashCode()
        if (!decoderPath.isNullOrBlank()) {
            val decFile = File(decoderPath)
            if (!decFile.exists()) return 0
            h = h * 31 + decoderPath.hashCode()
            h = h * 31 + decFile.length().hashCode()
            h = h * 31 + decFile.lastModified().hashCode()
        }
        return if (h == 0) 1 else h
    }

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
            if (boxFill > 0.90f) {
                rank -= (boxFill - 0.90f) * 1.4f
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
        threshold: Float = 0.5f,
        preserveSoftAlpha: Boolean = false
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
            val alpha = when {
                hardEdge || feather <= 0f -> if (conf >= threshold) 1f else 0f
                preserveSoftAlpha -> if (conf <= 0.015f) 0f else conf.coerceIn(0f, 1f)
                else -> if (conf > feather) min(1f, (conf - feather) / denom) else 0f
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
        lastCustomPairEmbedding = null
        resetTemporalVideoStateLocked()
        maskCache.clear()
    }

    fun release() {
        runCatching { deepLabSegmenter?.close() }
        runCatching { multiclassSegmenter?.close() }
        runCatching { objectDetector?.close() }
        runCatching { samEncoderSession?.close() }
        runCatching { samDecoderSession?.close() }
        runCatching { customPhotoSession?.close() }
        runCatching { customPhotoPairBundle?.encoderSession?.close() }
        runCatching { customPhotoPairBundle?.decoderSession?.close() }
        runCatching { customVideoSession?.close() }
        runCatching { customVideoPairBundle?.encoderSession?.close() }
        runCatching { customVideoPairBundle?.decoderSession?.close() }
        runCatching {
            if (samScaled1024Bmp?.isRecycled == false) samScaled1024Bmp?.recycle()
        }
        deepLabSegmenter = null
        multiclassSegmenter = null
        objectDetector = null
        samEncoderSession = null
        samDecoderSession = null
        customPhotoSession = null
        customPhotoSpec = null
        customPhotoPairBundle = null
        customVideoSession = null
        customVideoSpec = null
        customVideoPairBundle = null
        lastCustomPairEmbedding = null
        resetTemporalVideoStateLocked()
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