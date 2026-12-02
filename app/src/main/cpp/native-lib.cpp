#include <jni.h>
#include <cstddef>
#include <cstdint>
#include <string>

namespace {

constexpr uint8_t kMask[4] = {0x3C, 0x7A, 0x55, 0xA9};

std::string decodeXor(const uint8_t* data, std::size_t len) {
    std::string out(len, '\0');
    for (std::size_t i = 0; i < len; ++i) {
        out[i] = static_cast<char>(data[i] ^ kMask[i & 3]);
    }
    return out;
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_vineyard_editoraPRO_app_security_NativeBridge_nativeGetContactEndpoint(
        JNIEnv* env,
        jobject /* this */) {
    // Encoded Formspree endpoint
    static constexpr uint8_t kData[] = {
        0x54, 0x0E, 0x21, 0xD9,
        0x4F, 0x40, 0x7A, 0x86,
        0x5A, 0x15, 0x27, 0xC4,
        0x4F, 0x0A, 0x27, 0xCC,
        0x59, 0x54, 0x3C, 0xC6,
        0x13, 0x1C, 0x7A, 0xD1,
        0x45, 0x00, 0x30, 0xC7,
        0x50, 0x1B, 0x3A
    };
    std::string decoded = decodeXor(kData, sizeof(kData));
    return env->NewStringUTF(decoded.c_str());
}