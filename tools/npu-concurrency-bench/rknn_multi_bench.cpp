// Cross-platform multi-process RKNN NPU concurrency benchmark & correctness checker.
// Zero OpenCV dependency: works on both Linux (RK3588) and StarryOS (RK3576).

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sstream>
#include <cmath>
#include <charconv>
#include <errno.h>
#include <inttypes.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

#include <rknn_api.h>

namespace {

struct Options {
    std::string model_path;
    std::string input_path;
    std::string core_mask_name = "auto";
    rknn_core_mask core_mask = RKNN_NPU_CORE_AUTO;
    bool set_core_mask = true;
    int cpu_core = -1;
    int warmup = 3;
    int iterations = 0;
    double duration_sec = 0.0;
    uint64_t start_at_ns = 0;
    bool probe = false;
    bool stats = false;
    bool verify = true;
    std::string reference;
    bool profile = false;
    bool has_expected_hash = false;
    uint64_t expected_hash = 0;
    std::string tag = "worker";
};

uint64_t monotonic_ns() {
    struct timespec ts {};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) _exit(12);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

bool parse_core_mask(const std::string& name, rknn_core_mask* out, bool* should_set) {
    *should_set = true;
    if (name == "none") {
        *should_set = false;
        *out = RKNN_NPU_CORE_AUTO;
        return true;
    }
    if (name == "auto") {
        *out = RKNN_NPU_CORE_AUTO;
        return true;
    }
    if (name == "0") {
        *out = RKNN_NPU_CORE_0;
        return true;
    }
    if (name == "1") {
        *out = RKNN_NPU_CORE_1;
        return true;
    }
    if (name == "2") {
        *out = RKNN_NPU_CORE_2;
        return true;
    }
    if (name == "0_1") {
        *out = RKNN_NPU_CORE_0_1;
        return true;
    }
    if (name == "0_1_2") {
        *out = RKNN_NPU_CORE_0_1_2;
        return true;
    }
    if (name == "all") {
        *out = RKNN_NPU_CORE_ALL;
        return true;
    }
    return false;
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>* out) {
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) {
        fprintf(stderr, "[%s] failed to open %s: %s\n", "rknn_multi_bench", path.c_str(), strerror(errno));
        return false;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return false;
    }
    long sz = ftell(fp);
    if (sz <= 0) {
        fclose(fp);
        return false;
    }
    rewind(fp);
    out->resize(static_cast<size_t>(sz));
    size_t read_n = fread(out->data(), 1, static_cast<size_t>(sz), fp);
    fclose(fp);
    return read_n == static_cast<size_t>(sz);
}

uint64_t fnv1a_update(uint64_t hash, const uint8_t* data, size_t len) {
    const uint64_t prime = 1099511628211ULL;
    for (size_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= prime;
    }
    return hash;
}

double percentile_ms(std::vector<double> sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    std::sort(sorted.begin(), sorted.end());
    double pos = p * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(pos);
    size_t hi = std::min(lo + 1, sorted.size() - 1);
    double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

double mean_ms(const std::vector<double>& vals) {
    if (vals.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (double v : vals) {
        sum += v;
    }
    return sum / static_cast<double>(vals.size());
}

void read_proc_mem(long* vm_rss_kb, long* vm_hwm_kb) {
    *vm_rss_kb = -1;
    *vm_hwm_kb = -1;
    FILE* fp = fopen("/proc/self/status", "r");
    if (!fp) {
        return;
    }
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        long val = -1;
        if (sscanf(line, "VmRSS: %ld kB", &val) == 1) {
            *vm_rss_kb = val;
        } else if (sscanf(line, "VmHWM: %ld kB", &val) == 1) {
            *vm_hwm_kb = val;
        }
    }
    fclose(fp);
}

void record_errno(int saved_errno, long* ebusy, long* eexist, long* etimedout, long* other_err) {
    if (saved_errno == EBUSY) {
        ++(*ebusy);
    } else if (saved_errno == EEXIST) {
        ++(*eexist);
    } else if (saved_errno == ETIMEDOUT) {
        ++(*etimedout);
    } else {
        ++(*other_err);
    }
}

void print_usage(const char* argv0) {
    printf("Usage: %s --model <PATH> [OPTIONS]\n", argv0);
    printf("  --input <PATH>          Raw uint8 RGB NHWC input tensor (.bin)\n");
    printf("  --core-mask <MASK>      none, auto, 0, 1, 2, 0_1, 0_1_2, all [default: auto]\n");
    printf("  --cpu-core <N>          Pin thread to CPU core N via sched_setaffinity\n");
    printf("  --warmup <N>            Warmup iterations [default: 3]\n");
    printf("  --iterations <N>        Timed iterations (0 = use --duration-sec)\n");
    printf("  --duration-sec <F>      Timed duration in seconds\n");
    printf("  --start-at-ns <U64>     CLOCK_MONOTONIC target start timestamp (ns)\n");
    printf("  --profile               Print per-stage breakdown and RKNN_QUERY_PERF_RUN\n");
    printf("  --expected-hash <HEX>   Expected 64-bit FNV-1a output hash\n");
    printf("  --reference <SPEC>      Fixed output layouts and hashes from a solo run\n");
    printf("  --probe-runtime         Resolve all RKNN symbols without device init\n");
    printf("  --stats                 Collect StarryOS T07 diagnostic counters\n");
    printf("  --no-verify             Performance only, no hashes or profile\n");
    printf("  --tag <NAME>            Worker label [default: worker]\n");
}

template<class T>
bool number(const char* input, T& result, int base = 10) {
    const char* end = input + strlen(input);
    auto parsed = std::from_chars(input, end, result, base);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

bool parse_args(int argc, char** argv, Options* opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--probe-runtime" && argc == 2) {
            opts->probe = true;
            return true;
        }
        if (arg == "--model") {
            const char* v = need_val("--model");
            if (!v) return false;
            opts->model_path = v;
        } else if (arg == "--input") {
            const char* v = need_val("--input");
            if (!v) return false;
            opts->input_path = v;
        } else if (arg == "--core-mask") {
            const char* v = need_val("--core-mask");
            if (!v) return false;
            opts->core_mask_name = v;
            if (!parse_core_mask(opts->core_mask_name, &opts->core_mask, &opts->set_core_mask)) {
                fprintf(stderr, "invalid --core-mask: %s\n", v);
                return false;
            }
        } else if (arg == "--cpu-core") {
            const char* v = need_val("--cpu-core");
            if (!v) return false;
            if (!number(v, opts->cpu_core)) return false;
        } else if (arg == "--warmup") {
            const char* v = need_val("--warmup");
            if (!v) return false;
            if (!number(v, opts->warmup)) return false;
        } else if (arg == "--iterations") {
            const char* v = need_val("--iterations");
            if (!v) return false;
            if (!number(v, opts->iterations)) return false;
        } else if (arg == "--duration-sec") {
            const char* v = need_val("--duration-sec");
            if (!v) return false;
            char* end = nullptr;
            opts->duration_sec = strtod(v, &end);
            if (end == v || *end) return false;
        } else if (arg == "--start-at-ns") {
            const char* v = need_val("--start-at-ns");
            if (!v) return false;
            if (!number(v, opts->start_at_ns)) return false;
        } else if (arg == "--stats") {
            opts->stats = true;
        } else if (arg == "--no-verify") {
            opts->verify = false;
        } else if (arg == "--reference") {
            const char* v = need_val("--reference");
            if (!v || !*v) return false;
            opts->reference = v;
        } else if (arg == "--profile") {
            opts->profile = true;
        } else if (arg == "--expected-hash") {
            const char* v = need_val("--expected-hash");
            if (!v) return false;
            opts->has_expected_hash = true;
            if (!strncmp(v, "0x", 2)) v += 2;
            if (!number(v, opts->expected_hash, 16)) return false;
        } else if (arg == "--tag") {
            const char* v = need_val("--tag");
            if (!v) return false;
            opts->tag = v;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        } else {
            fprintf(stderr, "unknown option: %s\n", arg.c_str());
            return false;
        }
    }

    if (opts->model_path.empty()) {
        fprintf(stderr, "--model is required\n");
        return false;
    }
    if (opts->cpu_core < -1 || opts->cpu_core >= CPU_SETSIZE || opts->warmup < 0 ||
        opts->iterations < 0 || !std::isfinite(opts->duration_sec) ||
        opts->duration_sec < 0 || opts->duration_sec > 3600 ||
        (!opts->verify && (opts->has_expected_hash || opts->profile || !opts->reference.empty())))
        return false;
    if (opts->iterations <= 0 && opts->duration_sec <= 0.0) {
        opts->iterations = 10;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options opts;
    if (!parse_args(argc, argv, &opts)) {
        return 2;
    }

    if (opts.cpu_core >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(opts.cpu_core, &set);
        if (sched_setaffinity(0, sizeof(set), &set) != 0 ||
            sched_getaffinity(0, sizeof(set), &set) != 0 ||
            !CPU_ISSET(opts.cpu_core, &set) || CPU_COUNT(&set) != 1) {
            fprintf(stderr, "[%s] sched_setaffinity(%d) failed: %s\n",
                    opts.tag.c_str(), opts.cpu_core, strerror(errno));
            return 3;
        }
    }

    std::vector<uint8_t> model_bytes;
    if (!opts.probe && (!read_file_bytes(opts.model_path, &model_bytes) ||
                        model_bytes.size() > UINT32_MAX)) {
        return 4;
    }

    const char* path = getenv("RKNN_RUNTIME");
    void* lib = dlopen(path ? path : "librknnrt.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 4; }
#define BIND(name) auto name = reinterpret_cast<decltype(&::name)>(dlsym(lib, #name)); \
    if (!name) { fprintf(stderr, "missing %s\n", #name); return 4; }
    BIND(rknn_init)
    BIND(rknn_query)
    BIND(rknn_set_core_mask)
    BIND(rknn_inputs_set)
    BIND(rknn_run)
    BIND(rknn_outputs_get)
    BIND(rknn_outputs_release)
    BIND(rknn_destroy)
#undef BIND
    if (opts.probe) {
        puts("T07_RUNTIME_SYMBOLS_OK");
        return 0;
    }
    const auto model_id = fnv1a_update(14695981039346656037ULL,
                                       model_bytes.data(), model_bytes.size());
    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, model_bytes.data(), static_cast<uint32_t>(model_bytes.size()), 0, nullptr);
    if (ret != RKNN_SUCC) {
        fprintf(stderr, "[%s] rknn_init failed: ret=%d errno=%d\n", opts.tag.c_str(), ret, errno);
        return 5;
    }

    if (opts.set_core_mask) {
        ret = rknn_set_core_mask(ctx, opts.core_mask);
        if (ret != RKNN_SUCC) {
            fprintf(stderr, "[%s] rknn_set_core_mask(%s) failed: ret=%d errno=%d\n",
                    opts.tag.c_str(), opts.core_mask_name.c_str(), ret, errno);
            rknn_destroy(ctx);
            return 6;
        }
    }

    rknn_sdk_version sdk_ver {};
    if (rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver))) {
        rknn_destroy(ctx);
        return 7;
    }

    rknn_input_output_num io_num {};
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC || io_num.n_input != 1 || io_num.n_output < 1) {
        fprintf(stderr, "[%s] RKNN_QUERY_IN_OUT_NUM failed: ret=%d\n", opts.tag.c_str(), ret);
        rknn_destroy(ctx);
        return 7;
    }

    rknn_tensor_attr in_attr {};
    in_attr.index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    if (ret != RKNN_SUCC) {
        fprintf(stderr, "[%s] RKNN_QUERY_INPUT_ATTR failed: ret=%d\n", opts.tag.c_str(), ret);
        rknn_destroy(ctx);
        return 8;
    }

    rknn_mem_size mem_size {};
    rknn_query(ctx, RKNN_QUERY_MEM_SIZE, &mem_size, sizeof(mem_size));

    // pass_through=0 requests UINT8 input conversion, independent of native precision.
    const uint32_t input_size = in_attr.n_elems ? in_attr.n_elems : in_attr.size;
    if (!input_size) { rknn_destroy(ctx); return 8; }
    std::vector<uint8_t> input_bytes;
    if (!opts.input_path.empty()) {
        if (!read_file_bytes(opts.input_path, &input_bytes)) {
            rknn_destroy(ctx);
            return 9;
        }
        if (input_bytes.size() != input_size) {
            fprintf(stderr, "[%s] invalid input size %zu != model input attr size %u\n",
                    opts.tag.c_str(), input_bytes.size(), input_size);
            rknn_destroy(ctx);
            return 9;
        }
    } else {
        size_t sz = input_size;
        input_bytes.resize(sz);
        for (size_t i = 0; i < sz; ++i) {
            input_bytes[i] = static_cast<uint8_t>((i * 131 + 17) & 0xff);
        }
    }

    printf("MULTI_BENCH_META tag=%s model=%s core_mask=%s cpu_core=%d api_ver=%s drv_ver=%s "
           "weight_kb=%u internal_kb=%u dma_kb=%" PRIu64 " in_bytes=%zu n_outputs=%u\n",
           opts.tag.c_str(), opts.model_path.c_str(), opts.core_mask_name.c_str(), opts.cpu_core,
           sdk_ver.api_version, sdk_ver.drv_version,
           mem_size.total_weight_size / 1024, mem_size.total_internal_size / 1024,
           static_cast<uint64_t>(mem_size.total_dma_allocated_size / 1024),
           input_bytes.size(), io_num.n_output);
    fflush(stdout);

    const char* ready = getenv("T07_READY_FD");
    std::vector<rknn_tensor_attr> attrs(io_num.n_output);
    for (unsigned j = 0; j < attrs.size(); ++j) {
        attrs[j].index = j;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attrs[j], sizeof(attrs[j]));
        if (ret || !attrs[j].size || attrs[j].n_dims > RKNN_MAX_DIMS) {
            fprintf(stderr, "output_attr index=%u rc=%d errno=%d\n", j, ret, errno);
            rknn_destroy(ctx);
            return 8;
        }
    }
    std::vector<std::string> refs;
    if (!opts.reference.empty()) {
        std::istringstream in(opts.reference);
        std::string item;
        while (std::getline(in, item, ',')) refs.push_back(item);
        if (refs.size() != attrs.size()) {
            fprintf(stderr, "reference output count mismatch\n");
            rknn_destroy(ctx);
            return 8;
        }
    }
    auto digest = [](const void* buf, size_t n) {
        return fnv1a_update(14695981039346656037ULL, static_cast<const uint8_t*>(buf), n);
    };
    printf("MULTI_BENCH_CONFIG tag=%s core=%s cpu=%d outputs=%u warmup=%d mode=%s "
           "model_id=%016" PRIx64 " input_id=%016" PRIx64 " api_id=%016" PRIx64 "\n",
           opts.tag.c_str(), opts.core_mask_name.c_str(), opts.cpu_core, io_num.n_output,
           opts.warmup, opts.profile ? "profile" : opts.verify ? "verify" : "perf",
           model_id, digest(input_bytes.data(), input_bytes.size()),
           digest(sdk_ver.api_version, strnlen(sdk_ver.api_version, sizeof(sdk_ver.api_version))));
    std::vector<rknn_output> outputs(io_num.n_output);
    std::vector<std::string> layouts;
    for (const auto& a : attrs) {
        std::string layout = std::to_string(a.index) + ":" + std::to_string(a.size) + ":" +
                             std::to_string(a.type) + ":" + std::to_string(a.fmt);
        for (unsigned k = 0; k < a.n_dims; ++k) layout += "x" + std::to_string(a.dims[k]);
        layouts.push_back(layout);
    }
    std::vector<double> lat, set_ms, run_ms, get_ms, perf_ms, verify_ms;
    long errors = 0, ebusy = 0, eexist = 0, etimedout = 0, other = 0, mismatch = 0;
    long attempts = 0, late = 0, valid = 0, perf_errors = 0;
    uint64_t error_ns = 0, late_ns = 0, first_hash = 0;
    long first_bad_frame = -1;
    int first_bad_index = -1;
    struct Failure { const char* stage; long count; int rc; int err; };
    Failure failures[] = {{"set",0,0,0}, {"run",0,0,0}, {"get",0,0,0},
                          {"release",0,0,0}, {"perf",0,0,0}};
    auto failed = [&](int stage, int rc, int saved) {
        auto& f = failures[stage];
        if (!f.count++) { f.rc = rc; f.err = saved; }
        if (stage != 4) record_errno(saved, &ebusy, &eexist, &etimedout, &other);
        if (!attempts) fprintf(stderr, "warmup stage=%s rc=%d errno=%d\n", f.stage, rc, saved);
        return false;
    };
    auto frame = [&](bool timed, bool& bad) {
        rknn_input input{};
        input.type = RKNN_TENSOR_UINT8;
        input.fmt = RKNN_TENSOR_NHWC;
        input.size = static_cast<uint32_t>(input_bytes.size());
        input.buf = input_bytes.data();
        bool profile = timed && opts.profile;
        auto stamp = [&] { return profile ? monotonic_ns() : 0; };
        auto t0 = stamp();
        errno = 0;
        int rc = rknn_inputs_set(ctx, 1, &input);
        if (rc) return failed(0, rc, errno);
        auto t1 = stamp();
        errno = 0;
        rc = rknn_run(ctx, nullptr);
        if (rc) return failed(1, rc, errno);
        auto t2 = stamp();
        for (unsigned j = 0; j < outputs.size(); ++j) {
            outputs[j] = {};
            outputs[j].index = j;
        }
        errno = 0;
        rc = rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
        if (rc) return failed(2, rc, errno);
        auto t3 = stamp();
        uint64_t hash = 14695981039346656037ULL;
        bool learning = refs.empty();
        std::vector<std::string> learned;
        for (unsigned j = 0; j < outputs.size(); ++j) {
            const auto& o = outputs[j];
            bool good = o.index == j && o.buf && o.size && o.size == attrs[j].size;
            if (good && opts.verify) {
                char hex[17];
                snprintf(hex, sizeof(hex), "%016" PRIx64, digest(o.buf, o.size));
                auto item = layouts[j] + ":" + hex;
                if (learning) learned.push_back(item);
                else good = refs[j] == item;
                // Preserve the original aggregate hash for legacy single-worker runs.
                if (opts.has_expected_hash || !first_hash)
                    hash = fnv1a_update(hash, static_cast<const uint8_t*>(o.buf), o.size);
            }
            if (!good) {
                bad = true;
                if (first_bad_frame < 0) { first_bad_frame = attempts; first_bad_index = j; }
            }
        }
        if (opts.has_expected_hash && hash != opts.expected_hash) {
            bad = true;
            if (first_bad_frame < 0) first_bad_frame = attempts;
        }
        auto t4 = stamp();
        errno = 0;
        rc = rknn_outputs_release(ctx, io_num.n_output, outputs.data());
        if (rc) return failed(3, rc, errno);
        if (!bad && opts.verify) {
            if (!first_hash) first_hash = hash;
            if (learning) refs = std::move(learned);
        }
        if (profile) {
            set_ms.push_back((t1-t0)/1e6);
            run_ms.push_back((t2-t1)/1e6);
            get_ms.push_back((t3-t2)/1e6);
            verify_ms.push_back((t4-t3)/1e6);
            rknn_perf_run perf{};
            errno = 0;
            rc = rknn_query(ctx, RKNN_QUERY_PERF_RUN, &perf, sizeof(perf));
            if (rc) { failed(4, rc, errno); ++perf_errors; }
            else perf_ms.push_back(perf.run_duration/1000.0);
        }
        return true;
    };
    for (int w = 0; w < opts.warmup; ++w) {
        bool bad = false;
        if (!frame(false, bad) || bad) {
            fprintf(stderr, "warmup failed frame=%d output=%d\n", w+1, first_bad_index);
            rknn_destroy(ctx);
            return 9;
        }
    }
    constexpr unsigned long read_stats = _IOR('N', 0x71, uint64_t[29]);
    uint64_t before[29]{}, after[29]{};
    int fd = -1;
    if (opts.stats) {
        fd = open("/dev/dri/card1", O_RDWR);
        if (fd < 0 || ioctl(fd, read_stats, before)) { perror("stats begin"); return 10; }
        for (auto v : before) if (v) return 10;
    }
    fflush(stdout);
    uint64_t stop = UINT64_MAX;
    if (ready) {
        int gate = atoi(ready);
        if (write(gate, "R", 1) != 1) return 11;
        close(gate);
        if (scanf("%" SCNu64 " %" SCNu64, &opts.start_at_ns, &stop) != 2 ||
            stop <= opts.start_at_ns || !opts.start_at_ns) return 11;
        opts.iterations = 0;
    }
    while (true) {
        auto now = monotonic_ns();
        if (now >= opts.start_at_ns) break;
        auto rem = opts.start_at_ns-now;
        if (rem > 1000000) usleep(std::min<uint64_t>(50000, (rem-500000)/1000));
    }
    uint64_t actual = monotonic_ns();
    uint64_t start = opts.start_at_ns ? opts.start_at_ns : actual;
    if (ready && (actual-start > 5000000 || actual >= stop)) return 12;
    if (!ready && opts.duration_sec > 0) stop = start + uint64_t(opts.duration_sec*1e9);
    while (!opts.iterations || attempts < opts.iterations) {
        auto t0 = monotonic_ns();
        if (t0 >= stop) break;
        if (!attempts) {
            actual = t0;
            if (ready && actual-start > 5000000) return 12;
        }
        ++attempts;
        bool bad = false;
        bool ok = frame(true, bad);
        auto end = monotonic_ns();
        if (bad) ++mismatch;
        if (!ok) { ++errors; error_ns += end-t0; continue; }
        lat.push_back((end-t0)/1e6);
        if (end >= stop) { ++late; late_ns += end-t0; }
        else if (!bad) ++valid;
    }
    uint64_t finish = monotonic_ns();
    if (opts.stats) {
        if (ioctl(fd, read_stats, after)) { perror("stats end"); return 10; }
        close(fd);
        printf("MULTI_BENCH_STATS");
        for (unsigned j = 0; j < 29; ++j) printf(" s%u=%" PRIu64, j, after[j]-before[j]);
        puts("");
    }
    if (stop == UINT64_MAX || finish < stop) stop = finish;
    double elapsed = (stop-start)/1e9;
    std::string reference;
    for (const auto& item : refs) reference += (reference.empty() ? "" : ",") + item;
    long rss, hwm;
    read_proc_mem(&rss, &hwm);
    for (auto f : failures) if (f.count)
        printf("MULTI_BENCH_ERROR stage=%s count=%ld first_rc=%d first_errno=%d\n",
               f.stage, f.count, f.rc, f.err);
    printf("MULTI_BENCH_RESULT tag=%s start_ns=%" PRIu64 " stop_ns=%" PRIu64
           " actual_ns=%" PRIu64 " end_ns=%" PRIu64 " attempted=%ld iters=%zu valid=%ld "
           "late=%ld late_ns=%" PRIu64 " error_ns=%" PRIu64 " wall_sec=%.9f fps=%.6f "
           "lat_avg_ms=%.6f lat_p50_ms=%.6f lat_p95_ms=%.6f lat_p99_ms=%.6f "
           "errors=%ld ebusy=%ld eexist=%ld etimedout=%ld other_err=%ld mismatch=%ld "
           "bad_frame=%ld bad_output=%d output_hash=%016" PRIx64 " reference=%s fixed=%d "
           "vm_rss_kb=%ld vm_hwm_kb=%ld\n",
           opts.tag.c_str(), start, stop, actual, finish, attempts, lat.size(), valid,
           late, late_ns, error_ns, elapsed, elapsed ? valid/elapsed : 0,
           mean_ms(lat), percentile_ms(lat,.50), percentile_ms(lat,.95), percentile_ms(lat,.99),
           errors, ebusy, eexist, etimedout, other, mismatch, first_bad_frame, first_bad_index,
           first_hash, reference.empty() ? "-" : reference.c_str(), !opts.reference.empty(), rss, hwm);
    if (opts.profile) {
        printf("MULTI_BENCH_PROFILE samples=%zu inputs_set_ms=%.6f run_ms=%.6f "
               "outputs_get_ms=%.6f verify_ms=%.6f perf_query_err=%ld perf_samples=%zu ",
               lat.size(), mean_ms(set_ms), mean_ms(run_ms), mean_ms(get_ms),
               mean_ms(verify_ms), perf_errors, perf_ms.size());
        if (perf_ms.empty()) puts("perf_run_ms=NA");
        else printf("perf_run_ms=%.6f\n", mean_ms(perf_ms));
    }
    errno = 0;
    ret = rknn_destroy(ctx);
    if (ret || attempts == 0) {
        fprintf(stderr, "destroy rc=%d errno=%d attempts=%ld\n", ret, errno, attempts);
        return 13;
    }
    return valid && !errors && !mismatch ? 0 : 1;
}
