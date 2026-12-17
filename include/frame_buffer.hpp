#pragma once
#include <string>
#include <vector>
#include <deque>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <filesystem>
#include <opencv2/opencv.hpp>

/**
 * @brief Zaman damgali halka tampon (Timestamped ring buffer).
 *
 * Kareler gercek zamanli olarak tek tek islenmez. Her ornek kare RAM
 * uzerindeki (tmpfs) sabit boyutlu bir halka tampona zaman damgasiyla
 * yazilir; analiz bu tampon uzerinde pencere halinde yapilir.
 *
 * Her kare iki zaman damgasi tasir:
 *   ts_mono_ms : olcum icin monotonik saat (sistem saati degisiminden etkilenmez)
 *   ts_wall    : raporlama/WhatsApp bildirimi icin ISO-8601 duvar saati
 */
struct BufferedFrame {
    uint64_t seq = 0;
    double   ts_mono_ms = 0.0;
    std::string ts_wall;
    std::string path;
};

class FrameBuffer {
public:
    FrameBuffer(std::string dir, size_t capacity, int jpeg_quality)
        : dir_(std::move(dir)), capacity_(capacity), jpeg_quality_(jpeg_quality) {}

    bool init() {
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            std::cerr << "[FrameBuffer] Dizin olusturulamadi: " << dir_
                      << " (" << ec.message() << ")" << std::endl;
            return false;
        }
        t0_ = std::chrono::steady_clock::now();
        return true;
    }

    /** Writes one sampled frame into the next ring slot, overwriting the oldest. */
    bool push(const cv::Mat& frame) {
        BufferedFrame bf;
        bf.seq = next_seq_++;
        bf.ts_mono_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0_).count();
        bf.ts_wall = isoNow();

        std::ostringstream slot;
        slot << dir_ << "/slot_" << std::setw(4) << std::setfill('0')
             << (bf.seq % capacity_) << ".jpg";
        bf.path = slot.str();

        std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, jpeg_quality_};
        if (!cv::imwrite(bf.path, frame, params)) {
            std::cerr << "[FrameBuffer] Kare yazilamadi: " << bf.path << std::endl;
            return false;
        }

        entries_.push_back(bf);
        while (entries_.size() > capacity_) entries_.pop_front();
        return true;
    }

    /** @return the most recent n entries, oldest first. Empty if fewer than n exist. */
    std::vector<BufferedFrame> window(size_t n) const {
        if (entries_.size() < n) return {};
        return std::vector<BufferedFrame>(entries_.end() - n, entries_.end());
    }

    size_t size() const { return entries_.size(); }
    uint64_t totalPushed() const { return next_seq_; }

private:
    static std::string isoNow() {
        auto now = std::chrono::system_clock::now();
        auto t = std::chrono::system_clock::to_time_t(now);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      now.time_since_epoch()).count() % 1000;
        std::tm tm_utc{};
        gmtime_r(&t, &tm_utc);
        std::ostringstream os;
        os << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%S")
           << '.' << std::setw(3) << std::setfill('0') << ms << 'Z';
        return os.str();
    }

    std::string dir_;
    size_t capacity_;
    int jpeg_quality_;
    uint64_t next_seq_ = 0;
    std::deque<BufferedFrame> entries_;
    std::chrono::steady_clock::time_point t0_;
};
