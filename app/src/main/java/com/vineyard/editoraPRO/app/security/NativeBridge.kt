package com.vineyard.editoraPRO.app.security

object NativeBridge {

    private var loaded = false

    init {
        try {
            System.loadLibrary("editorapro_native")
            loaded = true
        } catch (_: UnsatisfiedLinkError) {
            loaded = false
        }
    }

    private external fun nativeGetContactEndpoint(): String

    fun getContactEndpoint(): String {
        return if (loaded) {
            try {
                nativeGetContactEndpoint()
            } catch (_: UnsatisfiedLinkError) {
                ""
            }
        } else {
            ""
        }
    }
}