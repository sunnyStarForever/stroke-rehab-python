#include <ncnn/net.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <sched.h>

namespace {

struct NpyArray {
    std::vector<float> values;
    size_t samples = 0;
};

NpyArray load_npy(const std::string& path) {
    std::ifstream stream(path.c_str(), std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open input npy: " + path);

    char magic[6];
    stream.read(magic, 6);
    if (stream.gcount() != 6 || std::memcmp(magic, "\x93NUMPY", 6) != 0)
        throw std::runtime_error("invalid npy magic");

    unsigned char major = 0, minor = 0;
    stream.read(reinterpret_cast<char*>(&major), 1);
    stream.read(reinterpret_cast<char*>(&minor), 1);
    (void)minor;
    unsigned int header_len = 0;
    if (major == 1) {
        unsigned char bytes[2];
        stream.read(reinterpret_cast<char*>(bytes), 2);
        header_len = static_cast<unsigned int>(bytes[0]) | (static_cast<unsigned int>(bytes[1]) << 8);
    } else if (major == 2 || major == 3) {
        unsigned char bytes[4];
        stream.read(reinterpret_cast<char*>(bytes), 4);
        header_len = static_cast<unsigned int>(bytes[0]) |
                     (static_cast<unsigned int>(bytes[1]) << 8) |
                     (static_cast<unsigned int>(bytes[2]) << 16) |
                     (static_cast<unsigned int>(bytes[3]) << 24);
    } else {
        throw std::runtime_error("unsupported npy version");
    }

    std::string header(header_len, '\0');
    stream.read(&header[0], static_cast<std::streamsize>(header_len));
    if (header.find("<f4") == std::string::npos && header.find("'|f4'") == std::string::npos)
        throw std::runtime_error("npy must contain little-endian float32");
    if (header.find("False") == std::string::npos)
        throw std::runtime_error("Fortran-order npy is unsupported");
    if (header.find("200, 3, 256, 192") == std::string::npos)
        throw std::runtime_error("npy shape must be (200, 3, 256, 192)");

    const size_t elements_per_sample = 3u * 256u * 192u;
    NpyArray result;
    result.samples = 200;
    result.values.resize(result.samples * elements_per_sample);
    stream.read(reinterpret_cast<char*>(result.values.data()),
                static_cast<std::streamsize>(result.values.size() * sizeof(float)));
    if (static_cast<size_t>(stream.gcount()) != result.values.size() * sizeof(float))
        throw std::runtime_error("truncated npy payload");
    return result;
}

std::vector<int> affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0)
        throw std::runtime_error("sched_getaffinity failed");
    std::vector<int> cpus;
    for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &set)) cpus.push_back(i);
    return cpus;
}

double percentile(std::vector<double> values, double q) {
    std::sort(values.begin(), values.end());
    const double index = (values.size() - 1) * q / 100.0;
    const size_t low = static_cast<size_t>(std::floor(index));
    const size_t high = static_cast<size_t>(std::ceil(index));
    if (low == high) return values[low];
    return values[low] + (values[high] - values[low]) * (index - low);
}

void write_json(const std::string& path, const std::string& model_param,
                const std::string& model_bin, const std::string& input_path,
                int warmup, int repeat, const std::vector<int>& cpus,
                const std::vector<double>& ms, double checksum) {
    const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
    std::ofstream out(path.c_str());
    if (!out) throw std::runtime_error("cannot write output json: " + path);
    out << "{\n"
        << "  \"engine\": \"ncnn-phygcc-fp32\",\n"
        << "  \"model_param\": \"" << model_param << "\",\n"
        << "  \"model_bin\": \"" << model_bin << "\",\n"
        << "  \"input\": \"" << input_path << "\",\n"
        << "  \"input_shape\": [3, 256, 192],\n"
        << "  \"samples\": 200,\n"
        << "  \"repeat\": " << repeat << ",\n"
        << "  \"measurements\": " << ms.size() << ",\n"
        << "  \"warmup\": " << warmup << ",\n"
        << "  \"threads\": 2,\n"
        << "  \"cpu_affinity\": [";
    for (size_t i = 0; i < cpus.size(); ++i) out << (i ? ", " : "") << cpus[i];
    out << "],\n"
        << "  \"mean_ms\": " << mean << ",\n"
        << "  \"p50_ms\": " << percentile(ms, 50) << ",\n"
        << "  \"p95_ms\": " << percentile(ms, 95) << ",\n"
        << "  \"min_ms\": " << *std::min_element(ms.begin(), ms.end()) << ",\n"
        << "  \"max_ms\": " << *std::max_element(ms.begin(), ms.end()) << ",\n"
        << "  \"fps\": " << 1000.0 / mean << ",\n"
        << "  \"checksum\": " << checksum << ",\n"
        << "  \"scope\": \"model inference only; preprocessed NCHW input; model load excluded\"\n"
        << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 7) {
        std::fprintf(stderr, "Usage: %s MODEL.param MODEL.bin INPUT.npy OUTPUT.json [warmup=10] [repeat=5]\n", argv[0]);
        return 2;
    }
    try {
        const int warmup = argc >= 6 ? std::stoi(argv[5]) : 10;
        const int repeat = argc >= 7 ? std::stoi(argv[6]) : 5;
        const std::vector<int> cpus = affinity();
        if (cpus != std::vector<int>({2, 3}))
            throw std::runtime_error("CPU affinity must be exactly [2, 3]");

        const NpyArray data = load_npy(argv[3]);
        ncnn::Net net;
        net.opt.num_threads = 2;
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
        if (net.load_param(argv[1]) != 0 || net.load_model(argv[2]) != 0)
            throw std::runtime_error("failed to load NCNN model");

        const size_t plane = 256u * 192u;
        const size_t sample_elements = 3u * plane;
        auto infer = [&](size_t sample, double* checksum) {
            ncnn::Mat input(192, 256, 3);
            const float* source = data.values.data() + sample * sample_elements;
            for (int channel = 0; channel < 3; ++channel)
                std::memcpy(input.channel(channel), source + channel * plane, plane * sizeof(float));
            ncnn::Extractor extractor = net.create_extractor();
            if (extractor.input("in0", input) != 0) throw std::runtime_error("failed to bind in0");
            ncnn::Mat out0, out1;
            if (extractor.extract("out0", out0) != 0 || extractor.extract("out1", out1) != 0)
                throw std::runtime_error("failed to extract out0/out1");
            if (out0.total() != 26u * 384u || out1.total() != 26u * 512u)
                throw std::runtime_error("unexpected NCNN output shape");
            if (checksum) *checksum += static_cast<const float*>(out0)[0] + static_cast<const float*>(out1)[0];
        };

        for (int i = 0; i < warmup; ++i) infer(static_cast<size_t>(i) % data.samples, nullptr);
        std::vector<double> ms;
        ms.reserve(data.samples * static_cast<size_t>(repeat));
        double checksum = 0.0;
        for (int r = 0; r < repeat; ++r) {
            for (size_t i = 0; i < data.samples; ++i) {
                const auto start = std::chrono::steady_clock::now();
                infer(i, &checksum);
                const auto end = std::chrono::steady_clock::now();
                ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            }
        }
        write_json(argv[4], argv[1], argv[2], argv[3], warmup, repeat, cpus, ms, checksum);
        std::printf("NCNN PhyGCC: mean %.3f ms, p95 %.3f ms, FPS %.2f, n=%zu\n",
                    std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size(),
                    percentile(ms, 95), 1000.0 / (std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size()), ms.size());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
}
