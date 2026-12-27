#pragma once

#include "server/stream_server.hpp"
#include "test_macros.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace test_http {

// Reads until "\n\n" (the end of an SSE event) has arrived or the peer stops sending.
inline std::string recv_until_double_lf(int fd) {
    std::string out;
    char buf[2048];
    for (int i = 0; i < 16 && out.find("\n\n") == std::string::npos; ++i) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

// Number of descriptors this process has open, for leak checks.
inline size_t count_open_fds() {
    DIR* dp = ::opendir("/proc/self/fd");
    CHECK(dp != nullptr);
    size_t count = 0;
    while (dirent* ent = ::readdir(dp)) {
        if (std::strcmp(ent->d_name, ".") != 0 && std::strcmp(ent->d_name, "..") != 0) {
            ++count;
        }
    }
    ::closedir(dp);
    return count;
}

inline int connect_local(int port, int timeout_sec = 2) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    timeval tv{};
    tv.tv_sec = timeout_sec;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

inline std::string raw_http_request(int port, const std::string& raw_req,
                                    bool shutdown_write = false, int* last_recv_errno = nullptr) {
    int fd = connect_local(port);
    CHECK(fd >= 0);
    size_t sent = 0;
    while (sent < raw_req.size()) {
        const ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        sent += static_cast<size_t>(n);
    }
    if (shutdown_write) {
        ::shutdown(fd, SHUT_WR);
    }
    std::string resp;
    char buf[4096];
    int recv_err = 0;
    while (true) {
        errno = 0;
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            resp.append(buf, static_cast<size_t>(n));
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) recv_err = errno;
        break;
    }
    if (last_recv_errno) {
        *last_recv_errno = recv_err;
    }
    ::close(fd);
    return resp;
}

inline std::string http_request(int port, const std::string& method, const std::string& path,
                                const std::string& extra_headers = "") {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    req += extra_headers;
    req += "Connection: close\r\n\r\n";
    return raw_http_request(port, req);
}

inline int start_test_server(acam::StreamServer& srv, acam::ServerConfig scfg, int start_port) {
    std::string err;
    for (int i = 0; i < 60; ++i) {
        scfg.port = start_port + i;
        if (srv.start(scfg, err)) {
            return scfg.port;
        }
    }
    std::cerr << "Failed to bind test server: " << err << "\n";
    std::exit(1);
}

inline std::string read_file_all(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

} // namespace test_http

using test_http::connect_local;
using test_http::http_request;
using test_http::raw_http_request;
using test_http::read_file_all;
using test_http::start_test_server;
