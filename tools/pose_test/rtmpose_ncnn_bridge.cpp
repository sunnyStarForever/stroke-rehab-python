#include <ncnn/net.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

namespace {
thread_local std::string last_error;

struct PoseNet {
    ncnn::Net net;
};

void set_error(const char* value) { last_error = value ? value : "unknown error"; }
}  // namespace

extern "C" {

const char* rtmpose_ncnn_last_error() { return last_error.c_str(); }

void* rtmpose_ncnn_create(const char* param_path, const char* bin_path, int threads) {
    try {
        last_error.clear();
        std::unique_ptr<PoseNet> handle(new PoseNet());
        handle->net.opt.num_threads = std::max(1, threads);
        handle->net.opt.use_fp16_packed = false;
        handle->net.opt.use_fp16_storage = false;
        handle->net.opt.use_fp16_arithmetic = false;
        if (handle->net.load_param(param_path) != 0) {
            set_error("failed to load NCNN param");
            return nullptr;
        }
        if (handle->net.load_model(bin_path) != 0) {
            set_error("failed to load NCNN bin");
            return nullptr;
        }
        return handle.release();
    } catch (const std::exception& error) {
        set_error(error.what());
        return nullptr;
    }
}

int rtmpose_ncnn_infer(void* opaque, const float* input,
                       float* simcc_x, float* simcc_y) {
    try {
        last_error.clear();
        if (!opaque || !input || !simcc_x || !simcc_y) {
            set_error("null argument");
            return -1;
        }
        PoseNet* handle = static_cast<PoseNet*>(opaque);
        ncnn::Mat tensor(192, 256, 3);
        const size_t plane = 192u * 256u;
        for (int channel = 0; channel < 3; ++channel) {
            std::memcpy(tensor.channel(channel), input + channel * plane,
                        plane * sizeof(float));
        }
        ncnn::Extractor extractor = handle->net.create_extractor();
        if (extractor.input("in0", tensor) != 0) {
            set_error("failed to bind NCNN input in0");
            return -2;
        }
        ncnn::Mat out0, out1;
        if (extractor.extract("out0", out0) != 0 ||
            extractor.extract("out1", out1) != 0) {
            set_error("failed to extract NCNN outputs");
            return -3;
        }
        if (out0.total() != 26u * 384u || out1.total() != 26u * 512u) {
            set_error("unexpected NCNN output size");
            return -4;
        }
        std::memcpy(simcc_x, static_cast<const float*>(out0),
                    out0.total() * sizeof(float));
        std::memcpy(simcc_y, static_cast<const float*>(out1),
                    out1.total() * sizeof(float));
        return 0;
    } catch (const std::exception& error) {
        set_error(error.what());
        return -5;
    }
}

void rtmpose_ncnn_destroy(void* opaque) {
    delete static_cast<PoseNet*>(opaque);
}

}  // extern "C"
