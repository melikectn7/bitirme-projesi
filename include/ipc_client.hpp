#pragma once
#include <string>
#include <vector>
#include <cstring>
#include <iostream>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <sys/time.h>

/**
 * @brief UNIX Domain Socket istemcisi, uzunluk onekli cerceveleme ile.
 *
 * Protokol: [4 bayt big-endian uzunluk][UTF-8 JSON govdesi]
 *
 * Onceki surum mesajin tek bir 1024 baytlik recv() cagrisina sigdigini
 * varsayiyordu. Pencere tabanli analizde istek ve yanit bu siniri asar;
 * cerceveleme olmadan JSON sessizce kirpilir.
 */
class IpcClient {
public:
    explicit IpcClient(std::string socket_path,
                       int connect_timeout_ms = 2000,
                       int io_timeout_ms = 15000)
        : path_(std::move(socket_path)),
          connect_timeout_ms_(connect_timeout_ms),
          io_timeout_ms_(io_timeout_ms) {}

    /** Sends one request and waits for one reply. Returns false on any I/O error. */
    bool request(const std::string& payload, std::string& reply) {
        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            std::cerr << "[IPC] socket() basarisiz: " << std::strerror(errno) << std::endl;
            return false;
        }

        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (path_.size() >= sizeof(addr.sun_path)) {
            std::cerr << "[IPC] Soket yolu cok uzun: " << path_ << std::endl;
            ::close(fd);
            return false;
        }
        std::strncpy(addr.sun_path, path_.c_str(), sizeof(addr.sun_path) - 1);

        // Baglanti asamasinda connect_timeout_ms uygula
        setSocketTimeout(fd, SO_SNDTIMEO, connect_timeout_ms_);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            std::cerr << "[IPC] Python servisine baglanilamadi (" << path_ << "): "
                      << std::strerror(errno) << std::endl;
            ::close(fd);
            return false;
        }

        // Istek/yanit beklemesinde io_timeout_ms uygula (sonsuz bloklanmayi onler)
        setSocketTimeout(fd, SO_SNDTIMEO, io_timeout_ms_);
        setSocketTimeout(fd, SO_RCVTIMEO, io_timeout_ms_);

        bool ok = sendFramed(fd, payload) && recvFramed(fd, reply);
        ::close(fd);
        return ok;
    }

private:
    static void setSocketTimeout(int fd, int opt, int timeout_ms) {
        if (timeout_ms <= 0) return;
        timeval tv{};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        ::setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof(tv));
    }
    static bool sendAll(int fd, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    static bool recvAll(int fd, char* data, size_t len) {
        size_t got = 0;
        while (got < len) {
            ssize_t n = ::recv(fd, data + got, len - got, 0);
            if (n <= 0) return false;
            got += static_cast<size_t>(n);
        }
        return true;
    }

    static bool sendFramed(int fd, const std::string& payload) {
        uint32_t len = htonl(static_cast<uint32_t>(payload.size()));
        return sendAll(fd, reinterpret_cast<const char*>(&len), 4) &&
               sendAll(fd, payload.data(), payload.size());
    }

    static bool recvFramed(int fd, std::string& out) {
        uint32_t net_len = 0;
        if (!recvAll(fd, reinterpret_cast<char*>(&net_len), 4)) return false;
        uint32_t len = ntohl(net_len);
        if (len > kMaxMessageBytes) {
            std::cerr << "[IPC] Yanit cok buyuk: " << len << " bayt" << std::endl;
            return false;
        }
        std::vector<char> buf(len);
        if (len && !recvAll(fd, buf.data(), len)) return false;
        out.assign(buf.begin(), buf.end());
        return true;
    }

    static constexpr uint32_t kMaxMessageBytes = 16u * 1024u * 1024u;
    std::string path_;
    int connect_timeout_ms_;
    int io_timeout_ms_;
};
