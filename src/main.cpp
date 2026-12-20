#include <iostream>
#include <fstream>
#include <csignal>
#include <chrono>
#include <atomic>
#include <cmath>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <thread>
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

struct PendingWindow {
    std::vector<BufferedFrame> frames;
    uint64_t captured_snapshot = 0;
    uint64_t sampled_snapshot = 0;
};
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
    const std::string src_type = src["type"];
    const bool is_live_camera  = (src_type == "v4l2");

    FrameSource source(src_type, src["device"], src["file_path"],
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
              << "Kaynak        : " << source.describe()
              << (is_live_camera ? " (canli, bloklamasiz)" : " (dosya, kayipsiz)") << "\n"
              << "Mimari        : Cok is parcacikli (Producer-Consumer)\n"
              << "Ornekleme     : her " << nth << " karede 1\n"
              << "Halka tampon  : " << cfg["buffer"]["dir"].get<std::string>()
              << " (" << capacity << " yuva)\n"
              << "Analiz penc.  : " << win_size << " kare / " << win_stride << " adim\n"
              << "CLAHE         : " << (clahe_on ? "ACIK (ablasyon)" : "KAPALI") << "\n"
              << "Durdurmak icin Ctrl-C.\n" << std::endl;

    // --- Producer-Consumer paylasilan durum ---
    constexpr size_t kMaxQueuedWindows = 2;
    std::mutex mtx;
    std::condition_variable cv_has_work;
    std::condition_variable cv_has_space;
    std::deque<PendingWindow> queue;
    bool producer_done = false;
    std::atomic<uint64_t> total_captured{0};
    std::atomic<uint64_t> total_sampled{0};
    std::atomic<uint64_t> dropped_windows{0};

    // --- Uretici (Producer) is parcacigi: kamerayi / videoyu kesintisiz okur ---
    std::thread producer([&]() {
        uint64_t captured = 0, sampled = 0;
        size_t since_dispatch = 0;
        cv::Mat frame;

        while (g_running) {
            if (!source.read(frame)) {
                std::cerr << "[EDGE] Kaynak tukendi veya okunamadi." << std::endl;
                break;
            }
            ++captured;
            total_captured.store(captured, std::memory_order_relaxed);

            // Isleme frekansinin dusurulmesi (frame skipping)
            if (captured % static_cast<uint64_t>(nth) != 0) continue;

            cv::Mat staged = clahe_on ? applyCLAHE(frame, clahe_clip, clahe_grid) : frame;

            // Dosya modunda (tekrarlanabilir test) kuyruk doluysa tuketiciyi bekle;
            // canli V4L2 kamerada ASLA bloklama (bayat kare birikmesini onler).
            if (!is_live_camera) {
                std::unique_lock<std::mutex> lk(mtx);
                cv_has_space.wait(lk, [&]() {
                    return !g_running || queue.size() < kMaxQueuedWindows;
                });
                if (!g_running) break;
            }

            if (!buffer.push(staged)) continue;
            ++sampled;
            total_sampled.store(sampled, std::memory_order_relaxed);
            ++since_dispatch;

            if (buffer.size() < win_size || since_dispatch < win_stride) continue;
            since_dispatch = 0;

            PendingWindow pw;
            pw.frames = buffer.window(win_size);
            pw.captured_snapshot = captured;
            pw.sampled_snapshot = sampled;

            {
                std::lock_guard<std::mutex> lk(mtx);
                if (is_live_camera && queue.size() >= kMaxQueuedWindows) {
                    // Canli kamerada en eski bekleyen pencereyi atip en tazeyi tut
                    queue.pop_front();
                    dropped_windows.fetch_add(1, std::memory_order_relaxed);
                }
                queue.push_back(std::move(pw));
            }
            cv_has_work.notify_one();
        }

        {
            std::lock_guard<std::mutex> lk(mtx);
            producer_done = true;
        }
        cv_has_work.notify_all();
    });

    // --- Tuketici (Consumer) dongusu: pencereleri UNIX soketten Python servisine gonderir ---
    uint64_t windows = 0;
    while (true) {
        PendingWindow pw;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_has_work.wait_for(lk, std::chrono::milliseconds(200), [&]() {
                return !queue.empty() || producer_done || !g_running;
            });
            if (queue.empty()) {
                if (producer_done || !g_running) break;
                continue;
            }
            pw = std::move(queue.front());
            queue.pop_front();
        }
        cv_has_space.notify_one();

        json frames = json::array();
        for (const auto& f : pw.frames) {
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
            resp["frames_captured"] = pw.captured_snapshot;
            resp["frames_sampled"] = pw.sampled_snapshot;
            std::cout << resp.dump(2) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "[EDGE] Yanit ayristirilamadi: " << e.what() << std::endl;
        }
        ++windows;
    }

    g_running = false;
    cv_has_space.notify_all();
    if (producer.joinable()) producer.join();
    source.release();

    std::cout << "\n[EDGE] Durduruldu. Yakalanan: " << total_captured.load()
              << " kare, orneklenen: " << total_sampled.load()
              << ", analiz edilen pencere: " << windows
              << ", atlanan bayat pencere: " << dropped_windows.load() << std::endl;
    return 0;
}
