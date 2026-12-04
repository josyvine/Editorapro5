package com.vineyard.editoraPRO.app.data.remote

/**
 * Exact prompt engineering contracts, RUNTIME_DOC_STRING, and 5-model Engine Selection Rules
 * uniting Instruction Set 1, Instruction Set 3, and the reference web architecture.
 */
object GeminiPrompts {

    val RUNTIME_DOC_STRING: String = listOf(
        "EXACT HOST RUNTIME API (passed as 'runtime' — raw primitives & GPU shader execution, ONLY use these exact methods):",
        "- clips metadata in init(clips) & renderFrame(..., clips): array of { index, id, name, mimeType, isImage, durationSec, width, height, hasAudio, audioDurationSec }.",
        "- runtime.getCanvas(key, w, h) -> returns reusable offscreen canvas of size w x h (ALWAYS perform masking/tinting/`source-in` compositing on an isolated offscreen canvas — NEVER run `source-in`/`destination-in` directly on main `ctx` after drawing background!).",
        "- await runtime.seekClip(mediaEl, timeSec) -> seeks video (safe instant no-op for images).",
        "- await runtime.getFrame(mediaEl, timeSec) -> works for BOTH videos AND images! Returns readable snapshot.",
        "- runtime.drawCover(ctx, media, x, y, w, h, zoom=1) -> draws media covering rect (x,y,w,h) without stretching/squashing aspect ratio (prefer `runtime.drawCover` or 5-arg `ctx.drawImage(surf, dx, dy, dw, dh)` over 9-arg crop `drawImage`).",
        "- await runtime.runShader(key, outW, outH, fragmentGlsl, texturesMap={}, uniformsMap={}) -> async raw WebGL2/OpenGL ES 3.0 GPU fragment shader runner! Always `await` it. Supports GLSL ES 1.00 and `#version 300 es`, auto-provides `v_uv` (0..1) and `u_resolution` (vec2(outW, outH)), binds textures and uniforms, returns canvas ready for `ctx.drawImage()`.",
        "  * GLSL ORIENTATION & TYPES (CRITICAL): Inside fragmentGlsl, `v_uv.y = 1.0` is TOP and `v_uv.y = 0.0` is BOTTOM (opposite of Canvas2D & `detectBoxes`, where `y = 0` is TOP; convert screen Y via `glY = 1.0 - screenY`). In `#version 300 es`, explicitly declare `precision highp float;`, `in vec2 v_uv;`, `out vec4 fragColor;`, `uniform vec2 u_resolution;` (if used), and matching `uniform sampler2D` for every key in `texturesMap`. `uniformsMap` supports `number`, `boolean`, `number[2..4]` (vec2-4), `number[4|9|16]` (mat2-4), and flat `number[]` arrays.",
        "  * PREMULTIPLIED ALPHA GLSL RULE (CRITICAL): On transparent shader outputs (`gl_FragColor = vec4(rgb, a)`), RGB MUST NEVER exceed Alpha (`rgb <= vec3(a)`). If RGB > A on mobile GPU/Skia compositing, channels wrap and turn bright red glow or sand erosion holes into TEAL-GREEN glitches! Always ensure `outRgb = clamp(rgb, 0.0, 1.0) * a; gl_FragColor = vec4(outRgb, a);`.",
        "- await runtime.detectBoxes(mediaEl, timeSec=0) -> returns [{ label: string, score: number, box: [x,y,w,h] }] (0..1 normalized) for 80 object classes. Always read coordinates from `b.box[0..3]` (x, y, w, h), NOT `b.x`/`b.width`.",
        "- await runtime.getMediaPipeMask(mediaEl, w, h) -> returns raw { width, height, data: Float32Array } (0.0..1.0) of ALL humans (front, back, side & crowds).",
        "- await runtime.segmentMediaPipe(mediaEl, w, h, featherOrOpts=0.45) -> transparent cutout canvas of ALL humans.",
        "- await runtime.getSamMask(mediaEl, w, h, promptOpts={}) -> promptOpts = { boxes: [[x,y,w,h], ...], points: [{x,y,label:1|0}, ...] } (omit or pass {} for native zero-click auto-detection + auto-center click on the dominant foreground subject; do NOT hardcode arbitrary points). Returns { width, height, data: Float32Array } (0.0..1.0).",
        "- await runtime.segmentSam(mediaEl, w, h, promptOpts={}, featherOrOpts=0.45) -> transparent HD cutout canvas of prompted or auto-detected subject (omit promptOpts or pass {} for native zero-click auto-click; for still images, the app automatically routes through the universal Slot 1 vision engine with instant caching). Always reuse a single consistent (w, h) per clip so mask caching is 100% instantaneous!",
        "- runtime.chromaKey(mediaEl, w, h, targetRGB=[0,200,0], tolerance=90, feather=35) -> chroma-key cutout canvas.",
        "- runtime.extractAudio(clip) -> synchronous (do NOT chain .catch() on it); returns pre-decoded AudioBuffer of clip (or null).",
        "- runtime.setAudioBuffer(audioBuffer) -> registers active audio track.",
        "- SHIMMED WEB AUDIO (`OfflineAudioContext` ONLY): `new OfflineAudioContext(channels, length, sampleRate)` is supported with `createOscillator()` (sine/triangle/square/sawtooth), `createGain()`, `createBiquadFilter()`, `createBuffer()`, `createBufferSource()`, `AudioParam` ramps (`setValueAtTime`, `linearRampToValueAtTime`, `exponentialRampToValueAtTime`), and `await oac.startRendering()`. `new Audio()` and `decodeAudioData()` are NOT supported.",
        "- QUICKJS SANDBOX & CANVAS2D BOUNDARIES (CRITICAL — NOT A BROWSER): `window`, `document`, `OffscreenCanvas`, `new Image()`, `fetch()`, `requestAnimationFrame()`, `Path2D`, `createConicGradient()`, and `ctx.filter` (`blur(...)`, `brightness(...)`) DO NOT EXIST! Use `runtime.getCanvas(...)` for offscreen surfaces and `await runtime.runShader(...)` for blurs/bloom/color grading. Supported Canvas2D APIs: `save/restore`, `translate/rotate/scale/transform/setTransform/resetTransform`, `fillRect/strokeRect/clearRect`, `beginPath/closePath/moveTo/lineTo/quadraticCurveTo/bezierCurveTo/rect/roundRect/arc/ellipse/fill/stroke/clip`, `createLinearGradient/createRadialGradient/addColorStop`, `lineWidth/lineCap/lineJoin/miterLimit/setLineDash/lineDashOffset`, `globalAlpha`, `globalCompositeOperation`, `shadowColor/shadowBlur/shadowOffsetX/Y`, `font/textAlign/textBaseline/measureText/fillText/strokeText`, `getImageData/putImageData`.",
        "- MOBILE PERFORMANCE & CACHE RULES: `segmentMediaPipe` is fast (~30ms/frame), whereas `segmentSam` takes ~2-3s per unique frame on mobile — NEVER call `segmentSam` across dozens of frames in `init(clips)` or every 30fps frame; keyframe/cache SAM masks (`~1 Hz` or per shot cut). Keep `detectBoxes` scans in `init()` <= 44 frames. For multi-image collages, cache pre-cropped thumbnails into compact `runtime.getCanvas(...)` surfaces (<= 400x400) rather than re-decoding >18 full-res frames per tick.",
        "- STATE & CANVAS CONTRACT: Draw directly onto passed 'ctx' (do NOT 'return canvas;'). Store persistent state in top-level variables. Compute all sizes and coordinates proportionally from (width, height). Time 't' is in seconds (0..duration); never multiply 't * duration'."
    ).joinToString("\n")

    val ENGINE_SELECTION_RULES: String = listOf(
        "SEGMENTATION ENGINE SELECTION RULES (ZERO-CLICK AUTO-SELECTION ACROSS ALL MODES):",
        "1. Choose MediaPipe (`runtime.segmentMediaPipe` / `runtime.getMediaPipeMask`) when:",
        "   - The cutout target is human (front view, back view, profile, dancers, crowds).",
        "   - Fast real-time multi-person segmentation or depth-behind-people is required.",
        "   - No external non-human accessories need to remain attached to the subject.",
        "2. Choose EdgeSAM (`runtime.segmentSam` / `runtime.getSamMask` with `{}` zero-click auto-prompt, or paired with `runtime.detectBoxes` for targeted multi-object scenes) when:",
        "   - The cutout target is NON-HUMAN (cars, motorcycles, pianos, guitars, pets, shoes, anime characters, products).",
        "   - The scene contains multiple people, but ONLY ONE specific individual must be isolated.",
        "   - A person is holding a complex accessory (guitar, skateboard, handbag) that MediaPipe would clip.",
        "   - Edge refinement is required for fine curly hair, transparent clothing, or high-definition silhouette cutouts.",
        "3. Log your chosen engine (`maskEngine: mediapipe` or `maskEngine: edgesam`) clearly in `[LOG]` lines and execute the matching primitive on the very first generation pass!"
    ).joinToString("\n")
}