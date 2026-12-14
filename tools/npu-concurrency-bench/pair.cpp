// Standalone board-side coordinator. No RKNN, shell, Python or network dependency.
// Run in a fresh directory: pair MS WORKER [args...] [-- WORKER [args...]]
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

namespace {
struct Child {
    pid_t pid = -1;
    int gate = -1;
    int rc = -1;
};
Child children[2];
volatile sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

long long now() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return -1;
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

void cleanup() {
    for (auto &child : children) {
        if (child.gate >= 0) close(child.gate);
        if (child.pid > 0) kill(child.pid, SIGKILL);
    }
    for (auto &child : children) {
        if (child.pid > 0)
            while (waitpid(child.pid, nullptr, 0) < 0 && errno == EINTR) {}
    }
}

int invalid(const char *reason) {
    for (auto &c : children) {
        if (c.pid <= 0) continue;
        int status = 0;
        if (waitpid(c.pid, &status, WNOHANG) == c.pid) {
            c.pid = -1;
            c.rc = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
        }
    }
    printf("PAIR_INVALID reason=%s rc_a=%d rc_b=%d\n", reason, children[0].rc, children[1].rc);
    return 2;
}

bool launch(int index, char **args) {
    int ready[2], gate[2];
    if (pipe(ready) || pipe(gate)) return false;
    auto &child = children[index];
    child.pid = fork();
    if (child.pid < 0) return false;
    if (child.pid == 0) {
        close(ready[0]);
        close(gate[1]);
        if (index) close(children[0].gate);
        int log = open(index ? "B.log" : "A.log", O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (log < 0 || dup2(log, STDOUT_FILENO) < 0 || dup2(log, STDERR_FILENO) < 0 ||
            dup2(gate[0], STDIN_FILENO) < 0) _exit(125);
        close(gate[0]);
        close(log);
        char fd[32];
        snprintf(fd, sizeof(fd), "%d", ready[1]);
        if (setenv("T07_READY_FD", fd, 1)) _exit(125);
        execvp(args[0], args);
        _exit(127);
    }
    close(ready[1]);
    close(gate[0]);
    child.gate = gate[1];
    pollfd p{ready[0], POLLIN, 0};
    char token = 0;
    bool ok = poll(&p, 1, 60000) > 0 && read(p.fd, &token, 1) == 1 && token == 'R';
    close(p.fd);
    return ok && !interrupted;
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) return invalid("usage");
    char *end = nullptr;
    long ms = strtol(argv[1], &end, 10);
    if (*end || ms < 10 || ms > 3600000) return invalid("duration");
    int count = 1;
    char **commands[2] = {argv + 2, nullptr};
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--")) continue;
        if (count == 2 || i == 2 || i + 1 == argc) return invalid("commands");
        argv[i] = nullptr;
        commands[count++] = argv + i + 1;
    }
    atexit(cleanup);
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = interrupt;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    // Serial initialization keeps model loading out of the contention window.
    for (int i = 0; i < count; ++i)
        if (!launch(i, commands[i])) return invalid("ready");
    long long clock = now();
    if (clock < 0) return invalid("clock");
    long long start = clock + 100000000LL, stop = start + ms * 1000000LL;
    char window[80];
    int length = snprintf(window, sizeof(window), "%lld %lld\n", start, stop);
    for (int i = 0; i < count; ++i) {
        if (write(children[i].gate, window, length) != length) return invalid("gate");
        close(children[i].gate);
        children[i].gate = -1;
    }
    int remaining = count;
    while (remaining) {
        long long t = now();
        if (interrupted || t < 0 || t > stop + 10000000000LL) return invalid("watchdog");
        for (int i = 0; i < count; ++i) {
            auto &c = children[i];
            if (c.pid < 0) continue;
            int status = 0;
            pid_t pid = waitpid(c.pid, &status, WNOHANG);
            if (!pid) continue;
            if (pid < 0) return invalid("wait");
            c.pid = -1;
            c.rc = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            if (!WIFEXITED(status) || now() < stop) return invalid("early_exit");
            if (c.rc > 1) return invalid("worker");
            --remaining;
        }
        if (remaining) usleep(1000);
    }
    printf("PAIR_RESULT count=%d start_ns=%lld stop_ns=%lld rc_a=%d rc_b=%d\n",
           count, start, stop, children[0].rc, children[1].rc);
    return children[0].rc || children[1].rc > 0 ? 1 : 0;
}
