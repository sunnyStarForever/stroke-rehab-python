#include <ncnn/net.h>

#include <omp.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <string>

namespace {

constexpr int kInputSize = 256;
constexpr int kInputChannels = 3;
constexpr int kOutputAttributes = 5;
constexpr int kOutputCandidates = 1344;
constexpr int kThreads = 2;

thread_local std::string g_last_error;

struct DetectorHandle {
    ncnn::Net net;
    std::string error;
};

void set_error(DetectorHandle* handle, const std::string& message) {
    g_last_error = message;
    if (handle != nullptr) {
        handle->error = message;
    }
}

bool bind_inference_team(DetectorHandle* handle) {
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
        set_error(handle, "Failed to bind NCNN detector team to CPU2/CPU3");
        return false;
    }
    return true;
}

}  // namespace

extern "C" {

void* stroke_ncnn_create(const char* param_path, const char* bin_path, int threads) {
    g_last_error.clear();
    if (param_path == nullptr || bin_path == nullptr) {
        g_last_error = "NCNN model paths must not be null";
        return nullptr;
    }
    if (threads != kThreads) {
        g_last_error = "This deployment requires exactly two NCNN threads";
        return nullptr;
    }
    try {
        DetectorHandle* handle = new DetectorHandle();
        handle->net.opt.num_threads = kThreads;
        handle->net.opt.use_vulkan_compute = false;
        handle->net.opt.use_fp16_packed = false;
        handle->net.opt.use_fp16_storage = false;
        handle->net.opt.use_fp16_arithmetic = false;
        if (handle->net.load_param(param_path) != 0) {
            set_error(handle, std::string("Failed to load NCNN param: ") + param_path);
            delete handle;
            return nullptr;
        }
        if (handle->net.load_model(bin_path) != 0) {
            set_error(handle, std::string("Failed to load NCNN bin: ") + bin_path);
            delete handle;
            return nullptr;
        }
        return handle;
    } catch (const std::exception& error) {
        g_last_error = error.what();
        return nullptr;
    } catch (...) {
        g_last_error = "Unknown NCNN initialization error";
        return nullptr;
    }
}

const char* stroke_ncnn_last_error(void* opaque) {
    DetectorHandle* handle = static_cast<DetectorHandle*>(opaque);
    return handle != nullptr ? handle->error.c_str() : g_last_error.c_str();
}

int stroke_ncnn_infer(void* opaque, const float* input, int channels, int height,
                      int width, float* output, int output_capacity) {
    DetectorHandle* handle = static_cast<DetectorHandle*>(opaque);
    if (handle == nullptr || input == nullptr || output == nullptr) {
        set_error(handle, "NCNN inference received a null argument");
        return -1;
    }
    if (channels != kInputChannels || height != kInputSize || width != kInputSize) {
        set_error(handle, "NCNN detector input must be NCHW float32 (1,3,256,256)");
        return -2;
    }
    if (output_capacity < kOutputAttributes * kOutputCandidates) {
        set_error(handle, "NCNN detector output buffer is too small");
        return -3;
    }

    try {
        if (!bind_inference_team(handle)) {
            return -9;
        }
        ncnn::Mat input_mat(width, height, channels, const_cast<float*>(input), 4u, 1);
        ncnn::Extractor extractor = handle->net.create_extractor();
        if (extractor.input("in0", input_mat) != 0) {
            set_error(handle, "NCNN failed to bind input blob in0");
            return -4;
        }
        ncnn::Mat result;
        if (extractor.extract("out0", result) != 0) {
            set_error(handle, "NCNN failed to extract output blob out0");
            return -5;
        }
        if (result.dims != 2 || result.w != kOutputCandidates ||
            result.h != kOutputAttributes || result.total() != output_capacity) {
            set_error(handle, "Unexpected NCNN output; expected (1,5,1344)");
            return -6;
        }
        for (int row = 0; row < result.h; ++row) {
            std::memcpy(output + row * result.w, result.row(row),
                        static_cast<size_t>(result.w) * sizeof(float));
        }
        handle->error.clear();
        return 0;
    } catch (const std::exception& error) {
        set_error(handle, error.what());
        return -7;
    } catch (...) {
        set_error(handle, "Unknown NCNN inference error");
        return -8;
    }
}

void stroke_ncnn_destroy(void* opaque) {
    delete static_cast<DetectorHandle*>(opaque);
}

int stroke_ncnn_input_size() { return kInputSize; }
int stroke_ncnn_threads() { return kThreads; }
int stroke_ncnn_output_attributes() { return kOutputAttributes; }
int stroke_ncnn_output_candidates() { return kOutputCandidates; }

}  // extern "C"
