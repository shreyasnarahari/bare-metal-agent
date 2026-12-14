// Telltale optional epoll open-loop probe (M9; never the default load path and never used for final M8).
//
// Issues HTTP/1.1 POSTs to a loopback llama-server/vLLM endpoint on a precomputed open-loop schedule: every request is
// started at its scheduled offset whether or not earlier responses have arrived, so client queueing is visible
// (scheduled vs sent) instead of silently omitted. Only 127.0.0.1 is accepted. The bearer value is read from the
// TELLTALE_OPEN_LOOP_AUTH environment variable, never argv. io_uring is not implemented (reported as unsupported).
//
// Usage: open_loop --port N --path /v1/chat/completions --body FILE --schedule FILE --timeout-ms T
// Output CSV: index,scheduled_ns,sent_ns,first_byte_ns,done_ns,status,bytes (nanoseconds from the probe start).

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

int64_t now_ns() {
    timespec value{};
    clock_gettime(CLOCK_MONOTONIC, &value);
    return int64_t(value.tv_sec) * 1000000000LL + value.tv_nsec;
}

struct Request {
    int fd = -1;
    int64_t scheduled = 0, sent = -1, first = -1, done = -1;
    size_t written = 0, bytes = 0;
    int status = 0;
    std::string head;
};

std::string read_file(const char *path) {
    std::ifstream stream(path, std::ios::binary);
    std::ostringstream data;
    data << stream.rdbuf();
    return data.str();
}

void finish(int epoll, Request &request, int status, int64_t at) {
    if (request.fd >= 0) {
        epoll_ctl(epoll, EPOLL_CTL_DEL, request.fd, nullptr);
        close(request.fd);
        request.fd = -1;
    }
    if (request.status == 0) {
        request.status = status;
    }
    request.done = at;
}

}  // namespace

int main(int argc, char **argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i + 1 < argc; i += 2) {
        args[argv[i]] = argv[i + 1];
    }
    for (const char *name : {"--port", "--path", "--body", "--schedule", "--timeout-ms"}) {
        if (!args.count(name)) {
            std::fprintf(stderr, "missing %s\n", name);
            return 2;
        }
    }
    const int port = std::atoi(args["--port"].c_str());
    const int64_t timeout = int64_t(std::atoll(args["--timeout-ms"].c_str())) * 1000000LL;
    if (port <= 0 || port > 65535 || timeout <= 0 || args["--path"].empty() || args["--path"][0] != '/') {
        std::fprintf(stderr, "invalid port, path or timeout\n");
        return 2;
    }
    const std::string body = read_file(args["--body"].c_str());
    std::vector<int64_t> offsets;
    std::istringstream schedule(read_file(args["--schedule"].c_str()));
    for (int64_t value; schedule >> value;) {
        if (value < 0 || (!offsets.empty() && value < offsets.back())) {
            std::fprintf(stderr, "schedule offsets are non-negative and sorted\n");
            return 2;
        }
        offsets.push_back(value);
    }
    const char *auth = std::getenv("TELLTALE_OPEN_LOOP_AUTH");
    std::string request_text = "POST " + args["--path"] + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                               "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                               "\r\n";
    if (auth != nullptr && *auth != '\0') {
        request_text += std::string("Authorization: Bearer ") + auth + "\r\n";
    }
    request_text += "\r\n" + body;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(uint16_t(port));
    inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    const int epoll = epoll_create1(0);
    std::vector<Request> requests(offsets.size());
    const int64_t start = now_ns();
    size_t next = 0, open = 0;
    while (next < offsets.size() || open > 0) {
        const int64_t now = now_ns();
        while (next < offsets.size() && now >= start + offsets[next]) {
            Request &request = requests[next];
            request.scheduled = offsets[next];
            request.fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
            epoll_event event{};
            event.events = EPOLLOUT;
            event.data.u64 = next;
            if (request.fd < 0 || (connect(request.fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0 &&
                                   errno != EINPROGRESS) ||
                epoll_ctl(epoll, EPOLL_CTL_ADD, request.fd, &event) < 0) {
                finish(epoll, request, -1, now_ns() - start);
            } else {
                ++open;
            }
            ++next;
        }
        int64_t wait = 10;
        if (next < offsets.size()) {
            wait = std::max<int64_t>(0, (start + offsets[next] - now_ns()) / 1000000);
        }
        epoll_event events[64];
        const int ready = epoll_wait(epoll, events, 64, int(std::min<int64_t>(wait, 10)));
        const int64_t at = now_ns() - start;
        for (int i = 0; i < ready; ++i) {
            Request &request = requests[events[i].data.u64];
            if (request.fd < 0) {
                continue;
            }
            if (events[i].events & (EPOLLERR | EPOLLHUP) && request.sent < 0) {
                finish(epoll, request, -1, at);
                --open;
                continue;
            }
            if (request.sent < 0 && (events[i].events & EPOLLOUT)) {
                const ssize_t n = send(request.fd, request_text.data() + request.written,
                                       request_text.size() - request.written, MSG_NOSIGNAL);
                if (n < 0 && errno != EAGAIN) {
                    finish(epoll, request, -1, at);
                    --open;
                    continue;
                }
                request.written += n > 0 ? size_t(n) : 0;
                if (request.written == request_text.size()) {
                    request.sent = at;
                    epoll_event event{};
                    event.events = EPOLLIN;
                    event.data.u64 = events[i].data.u64;
                    epoll_ctl(epoll, EPOLL_CTL_MOD, request.fd, &event);
                }
                continue;
            }
            char buffer[16384];
            const ssize_t n = recv(request.fd, buffer, sizeof(buffer), 0);
            if (n > 0) {
                if (request.first < 0) {
                    request.first = at;
                }
                request.bytes += size_t(n);
                if (request.head.size() < 32) {
                    request.head.append(buffer, size_t(std::min<ssize_t>(n, 32)));
                }
            } else if (n == 0 || errno != EAGAIN) {
                int status = -1;
                if (request.head.rfind("HTTP/1.", 0) == 0 && request.head.size() >= 12) {
                    status = std::atoi(request.head.substr(9, 3).c_str());
                }
                finish(epoll, request, status, at);
                --open;
            }
        }
        for (Request &request : requests) {
            if (request.fd >= 0 && at - request.scheduled > timeout) {
                finish(epoll, request, -2, at);
                --open;
            }
        }
    }
    close(epoll);
    std::printf("index,scheduled_ns,sent_ns,first_byte_ns,done_ns,status,bytes\n");
    for (size_t i = 0; i < requests.size(); ++i) {
        const Request &r = requests[i];
        std::printf("%zu,%lld,%lld,%lld,%lld,%d,%zu\n", i, (long long)r.scheduled, (long long)r.sent,
                    (long long)r.first, (long long)r.done, r.status, r.bytes);
    }
    return 0;
}
