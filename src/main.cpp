#include <iostream>
#include <fstream>
#include <csignal>
#include <chrono>
#include <atomic>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>

#include "frame_source.hpp"
#include "frame_buffer.hpp"
#include "ipc_client.hpp"

using json = nlohmann::json;

namespace {
std::atomic<bool> g_running{true};
void onSignal(int) { g_running = false; }

/** CLAHE: varsayilan olarak kapali. Yalnizca ablasyon calismasi icin acilir. */
cv::Mat applyCLAHE(const cv::Mat& in, double clip, int grid) {
    cv::Mat lab, out;
    cv::cvtColor(in, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> planes(3);
    cv::split(lab, planes);
    cv::createCLAHE(clip, cv::Size(grid, grid))->apply(planes[0], planes[0]);
    cv::merge(planes, lab);
    cv::cvtColor(lab, out, cv::COLOR_Lab2BGR);
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    std::string config_path = (argc > 1) ? argv[1] : "config/system.json";

    std::ifstream cf(config_path);
    if (!cf) {
        std::cerr << "Yapilandirma dosyasi okunamadi: " << config_path << std::endl;
        return 1;
    }
    json cfg;
    try {
        cf >> cfg;
    } catch (const std::exception& e) {
        std::cerr << "Yapilandirma JSON hatasi: " << e.what() << std::endl;
        return 1;
    }

    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    const size_t capacity   = cfg["buffer"]["capacity"];
    const int  nth          = cfg["sampling"]["process_every_nth_frame"];
    const size_t win_size   = cfg["window"]["size"];
    const size_t win_stride = cfg["window"]["stride"];
    const bool clahe_on     = cfg["preprocess"]["clahe_enabled"];
    const double clahe_clip = cfg["preprocess"]["clahe_clip_limit"];
    const int clahe_grid    = cfg["preprocess"]["clahe_grid_size"];

    if (nth <= 0 || win_size == 0 || win_stride == 0 || win_size > capacity) {
        std::cerr << "[EDGE] Gecersiz yapilandirma: process_every_nth_frame=" << nth
                  << ", window.size=" << win_size
                  << ", window.stride=" << win_stride
                  << ", buffer.capacity=" << capacity << std::endl;
        return 1;
    }

    const auto& src = cfg["source"];
    FrameSource source(src["type"], src["device"], src["file_path"],
                       src["width"], src["height"], src["loop_file"]);
    if (!source.open()) return 1;

    FrameBuffer buffer(cfg["buffer"]["dir"], capacity,
                       cfg["buffer"]["jpeg_quality"]);
    if (!buffer.init()) return 1;

    IpcClient ipc(cfg["ipc"]["socket_path"],
                  cfg["ipc"].value("connect_timeout_ms", 2000),
                  cfg["ipc"].value("io_timeout_ms", 15000));

    std::cout << "==================================================================\n"
              << "[C++ EDGE CORE] Otonom Vahsi Hayvan Algilama ve Akustik Caydirma\n"
              << "==================================================================\n"
              << "Kaynak        : " << source.describe() << "\n"
              << "Ornekleme     : her " << nth << " karede 1\n"
              << "Halka tampon  : " << cfg["buffer"]["dir"].get<std::string>()
              << " (" << cfg["buffer"]["capacity"].get<size_t>() << " yuva)\n"
              << "Analiz penc.  : " << win_size << " kare / " << win_stride << " adim\n"
              << "CLAHE         : " << (clahe_on ? "ACIK (ablasyon)" : "KAPALI") << "\n"
              << "Durdurmak icin Ctrl-C.\n" << std::endl;

    uint64_t captured = 0, sampled = 0, windows = 0;
    size_t since_dispatch = 0;
    cv::Mat frame;

    while (g_running) {
        if (!source.read(frame)) {
            std::cerr << "[EDGE] Kaynak tukendi veya okunamadi." << std::endl;
            break;
        }
        ++captured;

        // --- Isleme frekansinin dusurulmesi (frame skipping) ---
        if (captured % static_cast<uint64_t>(nth) != 0) continue;

        cv::Mat staged = clahe_on ? applyCLAHE(frame, clahe_clip, clahe_grid) : frame;
        if (!buffer.push(staged)) continue;
        ++sampled;
        ++since_dispatch;

        // --- Pencere tabanli analiz tetiklemesi ---
        if (buffer.size() < win_size || since_dispatch < win_stride) continue;
        since_dispatch = 0;

        auto win = buffer.window(win_size);
        json frames = json::array();
        for (const auto& f : win) {
            frames.push_back({{"seq", f.seq},
                              {"ts_mono_ms", f.ts_mono_ms},
                              {"ts_wall", f.ts_wall},
                              {"path", f.path}});
        }

        json req = {{"type", "ANALYZE_WINDOW"},
                    {"window_id", windows},
                    {"clahe_applied", clahe_on},
                    {"frames", frames}};

        auto t0 = std::chrono::steady_clock::now();
        std::string reply;
        if (!ipc.request(req.dump(), reply)) {
            std::cerr << "[EDGE] Pencere " << windows << " analiz edilemedi." << std::endl;
            ++windows;
            continue;
        }
        double rtt_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();

        try {
            json resp = json::parse(reply);
            resp["window_id"] = windows;
            resp["edge_round_trip_ms"] = std::round(rtt_ms * 100.0) / 100.0;
            resp["frames_captured"] = captured;
            resp["frames_sampled"] = sampled;
            std::cout << resp.dump(2) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "[EDGE] Yanit ayristirilamadi: " << e.what() << std::endl;
        }
        ++windows;
    }

    source.release();
    std::cout << "\n[EDGE] Durduruldu. Yakalanan: " << captured
              << " kare, orneklenen: " << sampled
              << ", analiz edilen pencere: " << windows << std::endl;
    return 0;
}
