#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <iostream>
#include <opencv2/opencv.hpp>

/**
 * @brief Gercek kare kaynagi (Real frame source).
 *
 * Bu sinif bir "simulasyon modu" icermez. Her iki arka uc de gercek
 * yakalama yapar; laptop UVC kamerasi ile Raspberry Pi kamera modulu
 * ayni V4L2 kod yolunu kullanir. Donanim degisimi yalnizca
 * config/system.json icindeki "source" bolumunu etkiler.
 *
 * type = "v4l2" -> /dev/videoN (laptop webcam veya RPi kamera)
 * type = "file" -> tekrarlanabilir gelistirme/olcum icin video dosyasi
 */
class FrameSource {
public:
    FrameSource(std::string type, std::string device, std::string file_path,
                int width, int height, bool loop_file)
        : type_(std::move(type)), device_(std::move(device)),
          file_path_(std::move(file_path)), width_(width), height_(height),
          loop_file_(loop_file) {}

    ~FrameSource() { release(); }

    bool open() {
        if (type_ == "v4l2") {
            cap_.open(device_, cv::CAP_V4L2);
            if (!cap_.isOpened()) {
                std::cerr << "[FrameSource] V4L2 cihazi acilamadi: " << device_ << std::endl;
                return false;
            }
            cap_.set(cv::CAP_PROP_FRAME_WIDTH, width_);
            cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height_);
            // Sensor stabilizasyonu: ilk kareler karanlik/bozuk gelir, atilir.
            cv::Mat discard;
            for (int i = 0; i < kWarmupFrames; ++i) cap_ >> discard;
        } else if (type_ == "file") {
            cap_.open(file_path_);
            if (!cap_.isOpened()) {
                std::cerr << "[FrameSource] Video dosyasi acilamadi: " << file_path_ << std::endl;
                return false;
            }
        } else {
            std::cerr << "[FrameSource] Bilinmeyen kaynak tipi: " << type_ << std::endl;
            return false;
        }
        return true;
    }

    /** @return true if a frame was produced; false means the source is exhausted. */
    bool read(cv::Mat& out) {
        cv::Mat raw;
        if (!cap_.read(raw) || raw.empty()) {
            if (type_ == "file" && loop_file_) {
                cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
                if (!cap_.read(raw) || raw.empty()) return false;
            } else {
                return false;
            }
        }
        // En-boy oranini koruyarak kaynakta olcek kucultme:
        // 4K (16:9) videoyu 640x480 (4:3) icine sikistirip geometriyi bozmak yerine
        // en fazla (width_ x height_) siniri icinde oran koruyarak (orn. 640x360)
        // kucultur; YOLO letterbox kalan dolguyu bozulmasiz ekler.
        if (raw.cols > width_ || raw.rows > height_) {
            double scale = std::min(static_cast<double>(width_) / raw.cols,
                                    static_cast<double>(height_) / raw.rows);
            int nw = std::max(1, static_cast<int>(std::lround(raw.cols * scale)));
            int nh = std::max(1, static_cast<int>(std::lround(raw.rows * scale)));
            cv::resize(raw, out, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
        } else {
            out = raw;
        }
        return true;
    }

    void release() { if (cap_.isOpened()) cap_.release(); }

    std::string describe() const {
        return type_ == "v4l2" ? ("V4L2 " + device_) : ("FILE " + file_path_);
    }

private:
    static constexpr int kWarmupFrames = 5;
    std::string type_, device_, file_path_;
    int width_, height_;
    bool loop_file_;
    cv::VideoCapture cap_;
};
