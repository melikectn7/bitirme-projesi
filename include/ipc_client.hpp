#pragma once
#include <string>
#include <vector>
#include <cstring>
#include <iostream>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <arpa/inet.h>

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
    explicit IpcClient(std::string socket_path) : path_(std::move(socket_path)) {}

    /** Sends one request and waits for one reply. Returns false on any I/O error. */
    bool request(const std::string& payload, std::string& reply) {
        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            std::cerr << "[IPC] socket() basarisiz: " << std::strerror(errno) << std::endl;
            return false;
        }

        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, path_.c_str(), sizeof(addr.sun_path) - 1);

        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            std::cerr << "[IPC] Python servisine baglanilamadi (" << path_ << "): "
                      << std::strerror(errno) << std::endl;
            ::close(fd);
            return false;
        }

        bool ok = sendFramed(fd, payload) && recvFramed(fd, reply);
        ::close(fd);
        return ok;
    }

private:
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
};
