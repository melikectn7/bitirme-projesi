#pragma once
#include <string>
#include <iostream>
#include <filesystem>
#include <opencv2/opencv.hpp>

/**
 * @brief Donanim Soyutlama Katmani (Hardware Abstraction Layer - HAL)
 * Hazir donanim (Raspberry Pi 4/5 + PIR + NoIR Kamera) entegrasyonu icin
 * simülasyon ve fiziksel donanim modlarini tek arayuzde birlestirir.
 */
class HardwareInterface {
private:
    bool hardware_mode;
    int pir_gpio_pin;

public:
    explicit HardwareInterface(bool enable_rpi_hardware = false, int gpio_pin = 17)
        : hardware_mode(enable_rpi_hardware), pir_gpio_pin(gpio_pin) {}

    bool waitForPIRInterrupt(const std::string& user_input) const {
        if (hardware_mode) {
            std::cout << "[HAL - GPIO] Raspberry Pi GPIO-" << pir_gpio_pin
                      << " (PIR Rising Edge) kesmesi bekleniyor..." << std::endl;
            return true;
        }
        return !user_input.empty();
    }

    cv::Mat captureFrame(const std::string& choice) const {
        cv::Mat raw_frame;
        if (hardware_mode) {
            // Fiziksel NoIR Kamera Akisi (V4L2 / Libcamera)
            cv::VideoCapture cam(0, cv::CAP_V4L2);
            cam.set(cv::CAP_PROP_FRAME_WIDTH, 640);
            cam.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
            cam >> raw_frame;
            return raw_frame;
        }

        // Simulasyon / Test Modu
        std::string src_path = "data/wild_boar.jpg";
        if (choice == "2") src_path = "data/fox.jpg";
        else if (choice == "3") src_path = "data/test_frame.jpg";
        else if (choice == "4") {
            for (const auto& entry : std::filesystem::directory_iterator("data/test_videos")) {
                src_path = entry.path().string();
                break;
            }
            cv::VideoCapture cap(src_path);
            cap.set(cv::CAP_PROP_POS_FRAMES, 30);
            cap >> raw_frame;
            return raw_frame;
        }

        raw_frame = cv::imread(src_path);
        return raw_frame;
    }
};
