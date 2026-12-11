#include <iostream>
#include <chrono>
#include <cmath>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include "hardware_interface.hpp"

using json = nlohmann::json;
const char* SOCKET_PATH = "/tmp/edge_ai.sock";

cv::Mat applyCLAHE(const cv::Mat& inputFrame) {
    cv::Mat labImg, result;
    cv::cvtColor(inputFrame, labImg, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> labPlanes(3);
    cv::split(labImg, labPlanes);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    clahe->apply(labPlanes[0], labPlanes[0]);

    cv::merge(labPlanes, labImg);
    cv::cvtColor(labImg, result, cv::COLOR_Lab2BGR);
    return result;
}

int main() {
    // Simulasyon modu: false | Hazir donanima (Raspberry Pi) gecildiginde: true
    HardwareInterface hal(false, 17);

    std::cout << "==================================================================" << std::endl;
    std::cout << "[C++ EDGE CORE] Otonom Vahsi Hayvan Algilama ve Akustik Caydirma" << std::endl;
    std::cout << "==================================================================" << std::endl;

    std::string input;
    while (true) {
        std::cout << "\n[IDLE MODU] PIR Kesmesi Simulasyonu Secin:" << std::endl;
        std::cout << "  [1] Yaban Domuzu - Sus scrofa (data/wild_boar.jpg)" << std::endl;
        std::cout << "  [2] Kizil Tilki - Vulpes vulpes (data/fox.jpg)" << std::endl;
        std::cout << "  [3] Sahte Alarm / Insan-Arac (data/test_frame.jpg)" << std::endl;
        std::cout << "  [4] Test Videosundan Kare Yakala (data/test_videos/*.mp4)" << std::endl;
        std::cout << "  [q] Cikis" << std::endl;
        std::cout << "Seciminiz: ";
        if (!std::getline(std::cin, input) || input == "q") break;

        if (!hal.waitForPIRInterrupt(input)) continue;

        cv::Mat raw_frame = hal.captureFrame(input);
        if (raw_frame.empty()) {
            std::cerr << "Hata: Kaynak okunamadi!" << std::endl;
            continue;
        }

        cv::Mat frame;
        cv::resize(raw_frame, frame, cv::Size(640, 480));

        auto t_start = std::chrono::high_resolution_clock::now();
        std::cout << "\n[PIR INTERRUPT] Hareket Algilandi. CLAHE ve Cikarim Baslatiliyor..." << std::endl;

        cv::Mat enhanced = applyCLAHE(frame);
        cv::imwrite("data/clahe_output.jpg", enhanced);
        auto t_clahe = std::chrono::high_resolution_clock::now();

        int sock = socket(AF_UNIX, SOCK_STREAM, 0);
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        strncpy(addr.sun_path, SOCKET_PATH, sizeof(addr.sun_path) - 1);

        if (connect(sock, (struct sockaddr*)&addr, sizeof(addr)) == -1) {
            std::cerr << "[HATA] Python servisi calismiyor." << std::endl;
            close(sock);
            continue;
        }

        json req = {{"event", "PIR_INTERRUPT"}, {"image_path", "data/clahe_output.jpg"}, {"scenario", input}};
        std::string req_str = req.dump();
        send(sock, req_str.c_str(), req_str.size(), 0);

        char buffer[1024] = {0};
        int bytes = recv(sock, buffer, sizeof(buffer) - 1, 0);
        close(sock);

        auto t_end = std::chrono::high_resolution_clock::now();
        double clahe_ms = std::chrono::duration<double, std::milli>(t_clahe - t_start).count();
        double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        if (bytes > 0) {
            json resp = json::parse(buffer);
            resp["cpp_clahe_ms"] = std::round(clahe_ms * 100.0) / 100.0;
            resp["total_end_to_end_latency_ms"] = std::round(total_ms * 100.0) / 100.0;
            resp["meets_800ms_target"] = (total_ms <= 800.0);

            std::cout << "[TELEMETRI & AKUSTIK KARAR CIKTISI]:\n" << resp.dump(4) << std::endl;
        }
    }
    return 0;
}
