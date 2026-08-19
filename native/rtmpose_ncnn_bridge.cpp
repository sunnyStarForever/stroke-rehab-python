#include <ncnn/net.h>

#include <omp.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <string>

namespace {

constexpr int kInputChannels = 3;
constexpr int kInputHeight = 256;
constexpr int kInputWidth = 192;
constexpr int kJointCount = 26;
constexpr int kSimccXWidth = 384;
constexpr int kSimccYWidth = 512;
constexpr int kThreads = 2;

thread_local std::string g_last_error;

struct PoseHandle {
    ncnn::Net net;
    std::string error;
};

void set_error(PoseHandle* handle, const std::string& message) {
    g_last_error = message;
    if (handle != nullptr) {
        handle->error = message;
    }
}

bool bind_inference_team(PoseHandle* handle) {
    int failures = 0;
    omp_set_dynamic(0);
#pragma omp parallel num_threads(kThreads) reduction(+ : failures)
    {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(2 + omp_get_thread_num(), &mask);
        if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) != 0) {
            failures += 1;
        }
    }
    if (failures != 0) {
        set_error(handle, "Failed to bind RTMPose NCNN team to CPU2/CPU3");
        return false;
    }
    return true;
}

bool all_finite(const ncnn::Mat& value) {
    for (int row = 0; row < value.h; ++row) {
        const float* data = value.row(row);
        for (int column = 0; column < value.w; ++column) {
            if (!std::isfinite(data[column])) {
                return false;
            }
        }
    }
    return true;
}

void copy_rows(const ncnn::Mat& source, float* destination) {
    for (int row = 0; row < source.h; ++row) {
        std::memcpy(destination + row * source.w, source.row(row),
                    static_cast<size_t>(source.w) * sizeof(float));
    }
}

}  // namespace

extern "C" {

void* stroke_rtmpose_ncnn_create(const char* param_path, const char* bin_path,
                                  int threads) {
    g_last_error.clear();
    if (param_path == nullptr || bin_path == nullptr) {
        g_last_error = "RTMPose NCNN model paths must not be null";
        return nullptr;
    }
    if (threads != kThreads) {
        g_last_error = "RTMPose NCNN requires exactly two threads";
        return nullptr;
    }
    try {
        PoseHandle* handle = new PoseHandle();
        handle->net.opt.num_threads = kThreads;
        handle->net.opt.use_vulkan_compute = false;
        handle->net.opt.use_fp16_packed = false;
        handle->net.opt.use_fp16_storage = false;
        handle->net.opt.use_fp16_arithmetic = false;
        if (handle->net.load_param(param_path) != 0) {
            set_error(handle, std::string("Failed to load RTMPose NCNN param: ") + param_path);
            delete handle;
            return nullptr;
        }
        if (handle->net.load_model(bin_path) != 0) {
            set_error(handle, std::string("Failed to load RTMPose NCNN bin: ") + bin_path);
            delete handle;
            return nullptr;
        }
        return handle;
    } catch (const std::exception& error) {
        g_last_error = error.what();
        return nullptr;
    } catch (...) {
        g_last_error = "Unknown RTMPose NCNN initialization error";
        return nullptr;
    }
}

const char* stroke_rtmpose_ncnn_last_error(void* opaque) {
    PoseHandle* handle = static_cast<PoseHandle*>(opaque);
    return handle != nullptr ? handle->error.c_str() : g_last_error.c_str();
}

int stroke_rtmpose_ncnn_infer(void* opaque, const float* input,
                              int channels, int height, int width,
                              float* simcc_x, int simcc_x_capacity,
                              float* simcc_y, int simcc_y_capacity) {
    PoseHandle* handle = static_cast<PoseHandle*>(opaque);
    if (handle == nullptr || input == nullptr || simcc_x == nullptr || simcc_y == nullptr) {
        set_error(handle, "RTMPose NCNN inference received a null argument");
        return -1;
    }
    if (channels != kInputChannels || height != kInputHeight || width != kInputWidth) {
        set_error(handle, "RTMPose NCNN input must be NCHW float32 (1,3,256,192)");
        return -2;
    }
    if (simcc_x_capacity < kJointCount * kSimccXWidth ||
        simcc_y_capacity < kJointCount * kSimccYWidth) {
        set_error(handle, "RTMPose NCNN output buffer is too small");
        return -3;
    }

    try {
        if (!bind_inference_team(handle)) {
            return -10;
        }
        ncnn::Mat input_mat(kInputWidth, kInputHeight, kInputChannels);
        const size_t plane = static_cast<size_t>(kInputWidth) * kInputHeight;
        for (int channel = 0; channel < kInputChannels; ++channel) {
            std::memcpy(input_mat.channel(channel), input + channel * plane,
                        plane * sizeof(float));
        }
        ncnn::Extractor extractor = handle->net.create_extractor();
        if (extractor.input("in0", input_mat) != 0) {
            set_error(handle, "RTMPose NCNN failed to bind input blob in0");
            return -4;
        }
        ncnn::Mat output_x;
        ncnn::Mat output_y;
        if (extractor.extract("out0", output_x) != 0 ||
            extractor.extract("out1", output_y) != 0) {
            set_error(handle, "RTMPose NCNN failed to extract out0/out1");
            return -5;
        }
        if (output_x.dims != 2 || output_x.w != kSimccXWidth ||
            output_x.h != kJointCount ||
            output_y.dims != 2 || output_y.w != kSimccYWidth ||
            output_y.h != kJointCount) {
            set_error(handle, "Unexpected RTMPose NCNN outputs; expected (26,384) and (26,512)");
            return -6;
        }
        if (!all_finite(output_x) || !all_finite(output_y)) {
            set_error(handle, "RTMPose NCNN produced non-finite output");
            return -7;
        }
        copy_rows(output_x, simcc_x);
        copy_rows(output_y, simcc_y);
        handle->error.clear();
        return 0;
    } catch (const std::exception& error) {
        set_error(handle, error.what());
        return -8;
    } catch (...) {
        set_error(handle, "Unknown RTMPose NCNN inference error");
        return -9;
    }
}

void stroke_rtmpose_ncnn_destroy(void* opaque) {
    delete static_cast<PoseHandle*>(opaque);
}

int stroke_rtmpose_ncnn_threads() { return kThreads; }
int stroke_rtmpose_ncnn_input_width() { return kInputWidth; }
int stroke_rtmpose_ncnn_input_height() { return kInputHeight; }
int stroke_rtmpose_ncnn_joint_count() { return kJointCount; }

}  // extern "C"
