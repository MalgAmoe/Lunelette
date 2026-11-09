/* Test-only syscall failure injection. The maintained transport is unchanged by
 * these macros; optional service-test already requires loopback sockets. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>

#include <unistd.h>
#include <fcntl.h>
#include <stdarg.h>

static int interrupt_read, interrupt_write, fail_pipe;
static unsigned fcntl_calls, fail_fcntl_at;
static int owned_pipe[2];
static ssize_t injected_read(int fd, void *buffer, size_t size)
{
    if (interrupt_read) {
        interrupt_read = 0;
        errno = EINTR;
        return -1;
    }
    return read(fd, buffer, size);
}
static ssize_t injected_write(int fd, const void *buffer, size_t size)
{
    if (interrupt_write) {
        interrupt_write = 0;
        errno = EINTR;
        return -1;
    }
    return write(fd, buffer, size);
}
static int injected_pipe(int descriptors[2])
{
    if (fail_pipe) {
        errno = EMFILE;
        return -1;
    }
    int result = pipe(descriptors);
    if (!result) {
        owned_pipe[0] = descriptors[0];
        owned_pipe[1] = descriptors[1];
    }
    return result;
}
static int injected_fcntl(int fd, int command, ...)
{
    if (++fcntl_calls == fail_fcntl_at) {
        errno = EIO;
        return -1;
    }
    int argument = 0;
    if (command == F_SETFD || command == F_SETFL) {
        va_list args;
        va_start(args, command);
        argument = va_arg(args, int);
        va_end(args);
    }
    return fcntl(fd, command, argument);
}

static unsigned poll_calls;
static int injected_poll(struct pollfd *fds, nfds_t count, int timeout)
{
    (void)fds;
    (void)count;
    (void)timeout;
    errno = ++poll_calls == 1 ? EINTR : EINVAL;
    return -1;
}

#define read injected_read
#define write injected_write
#define pipe injected_pipe
#define fcntl injected_fcntl
#define poll injected_poll
#define main service_http_main
#include "../service/http.c"
#undef main
#undef poll
#undef read
#undef write
#undef pipe
#undef fcntl
#include "metal_plan.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t wake;
    int entered, fd;
} poll_probe;
static void *wait_notice(void *context)
{
    poll_probe *probe = context;
    pthread_mutex_lock(&probe->lock);
    probe->entered = 1;
    pthread_cond_signal(&probe->wake);
    pthread_mutex_unlock(&probe->lock);
    struct pollfd ready = {probe->fd, POLLIN, 0};
    CHECK(poll(&ready, 1, 3000) == 1 && (ready.revents & POLLIN));
    return NULL;
}
static void wakeup_tests(void)
{
    int fds[2];
    CHECK(notice_open(fds));
    for (unsigned i = 0; i < 2; i++) {
        int flags = fcntl(fds[i], F_GETFL);
        CHECK(flags >= 0 && (flags & O_NONBLOCK));
        flags = fcntl(fds[i], F_GETFD);
        CHECK(flags >= 0 && (flags & FD_CLOEXEC));
    }
    struct pollfd ready = {fds[0], POLLIN, 0};
    errno = EDOM;
    notice_drain(fds[0]); /* Empty/EAGAIN is harmless and preserves errno. */
    CHECK(errno == EDOM);
    CHECK(poll(&ready, 1, 0) == 0);
    interrupt_write = 1;
    notice_write(&fds[1]); /* Arrival before poll must remain readable. */
    CHECK(errno == EDOM);
    CHECK(poll(&ready, 1, 0) == 1 && (ready.revents & POLLIN));
    CHECK(!interrupt_write);
    interrupt_read = 1;
    notice_drain(fds[0]);
    CHECK(!interrupt_read && errno == EDOM);
    CHECK(poll(&ready, 1, 0) == 0);
    char bytes[1024] = {0};
    while (write(fds[1], bytes, sizeof(bytes)) > 0) {}
    CHECK(errno == EAGAIN || errno == EWOULDBLOCK);
    errno = EDOM;
    notice_write(&fds[1]); /* Full pipe cannot block or lose readability. */
    CHECK(errno == EDOM);
    CHECK(poll(&ready, 1, 0) == 1);
    notice_drain(fds[0]);
    CHECK(poll(&ready, 1, 0) == 0);

    /* Rendezvous permits either ordering of write and kernel poll entry; it
     * does not prove both occurred or assert a scheduler-dependent duration. */
    poll_probe probe = {.fd = fds[0]};
    CHECK(!pthread_mutex_init(&probe.lock, NULL));
    CHECK(!pthread_cond_init(&probe.wake, NULL));
    pthread_t waiter;
    CHECK(!pthread_create(&waiter, NULL, wait_notice, &probe));
    pthread_mutex_lock(&probe.lock);
    while (!probe.entered) {
        pthread_cond_wait(&probe.wake, &probe.lock);
    }
    pthread_mutex_unlock(&probe.lock);
    notice_write(&fds[1]);
    CHECK(!pthread_join(waiter, NULL));
    notice_drain(fds[0]);
    CHECK(poll(&ready, 1, 0) == 0);
    CHECK(!pthread_cond_destroy(&probe.wake));
    CHECK(!pthread_mutex_destroy(&probe.lock));

    service_session *s = calloc(1, sizeof(*s));
    fixture_generator fixture = {0};
    service_generator generator = {.context = &fixture, .next = fixture_next,
        .materialize = fixture_materialize, .reset = fixture_reset, .destroy = fixture_destroy};
    CHECK(s && service_init(s, generator));
    /* Attach to a pending queue, then detach while the context is still alive. */
    pthread_mutex_lock(&s->lock);
    s->count = 1;
    strcpy(s->events[0], "pending");
    pthread_mutex_unlock(&s->lock);
    service_set_event_notice(s, notice_write, &fds[1]);
    CHECK(poll(&ready, 1, 0) == 1);
    notice_drain(fds[0]);
    char event[SERVICE_EVENT_BYTES];
    CHECK(service_event(s, event) && !strcmp(event, "pending"));
    CHECK(!service_event(s, event));
    service_set_event_notice(s, NULL, NULL);
    service_destroy(s); /* Join before closing either end. */
    free(s);
    close(fds[0]);
    close(fds[1]);
}

static void startup_failure_tests(void)
{
    int fds[2];
    fail_pipe = 1;
    CHECK(!notice_open(fds) && errno == EMFILE);
    CHECK(fds[0] == -1 && fds[1] == -1);
    fail_pipe = 0;
    /* Four configuration calls per end: fail each owned-descriptor stage. */
    for (unsigned stage = 1; stage <= 8; stage++) {
        fcntl_calls = 0;
        fail_fcntl_at = stage;
        CHECK(!notice_open(fds) && errno == EIO);
        CHECK(fds[0] == -1 && fds[1] == -1);
        for (unsigned i = 0; i < 2; i++) {
            errno = 0;
            CHECK(fcntl(owned_pipe[i], F_GETFD) == -1 && errno == EBADF);
        }
    }
    fail_fcntl_at = 0;
}

/* Component readiness test, not execution of the HTTP connection poll loop. */
static void blocked_output_test(void)
{
    int sockets[2], notices[2];
    CHECK(!socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
    CHECK(nonblocking(sockets[0]) && nonblocking(sockets[1]));
    CHECK(notice_open(notices));
    char bytes[4096] = {0};
    size_t sent = 0;
    ssize_t length;
    while ((length = write(sockets[0], bytes, sizeof(bytes))) > 0) {
        sent += (size_t)length;
    }
    CHECK(sent && length == -1 && (errno == EAGAIN || errno == EWOULDBLOCK));
    service_session *s = calloc(1, sizeof(*s));
    fixture_generator fixture = {0};
    service_generator generator = {.context = &fixture, .next = fixture_next,
        .materialize = fixture_materialize, .reset = fixture_reset, .destroy = fixture_destroy};
    CHECK(s && service_init(s, generator));
    service_set_event_notice(s, notice_write, &notices[1]);
    char reply[8192];
    int stream;
    CHECK(service_route(s, "POST", "/sessions", "{}", 2,
        reply, sizeof(reply), &stream) == 200);
    const char *body = "{\"id\":\"blocked-output\",\"budget\":10}";
    CHECK(service_route(s, "POST", "/sessions/1/generate", body, strlen(body),
        reply, sizeof(reply), &stream) == 200);
    int done = 0;
    struct timespec delay = {0, 1000000};
    for (unsigned tries = 0; tries < 3000; tries++) {
        pthread_mutex_lock(&s->lock);
        done = !s->job;
        pthread_mutex_unlock(&s->lock);
        if (done) {
            break;
        }
        nanosleep(&delay, NULL);
    }
    CHECK(done);
    pthread_mutex_lock(&s->lock);
    CHECK(s->count >= 3 && s->count < 16);
    pthread_mutex_unlock(&s->lock);
    struct pollfd ready[2] = {{sockets[0], POLLOUT, 0}, {notices[0], POLLIN, 0}};
    CHECK(poll(ready, 2, 0) == 1 && (ready[1].revents & POLLIN));
    notice_drain(notices[0]);
    /* Pending service events must not keep the drained notice readable. */
    for (unsigned i = 0; i < 32; i++) {
        CHECK(poll(ready, 2, 0) == 0);
        CHECK(!ready[0].revents && !ready[1].revents);
    }
    size_t received = 0;
    while ((length = read(sockets[1], bytes, sizeof(bytes))) > 0) {
        received += (size_t)length;
    }
    CHECK(received == sent && length == -1 && (errno == EAGAIN || errno == EWOULDBLOCK));
    CHECK(poll(ready, 2, 0) == 1 && (ready[0].revents & POLLOUT));
    char event[SERVICE_EVENT_BYTES], text[64] = "";
    unsigned started = 0, terminal = 0;
    while (service_event(s, event)) {
        CHECK(!terminal);
        if (strstr(event, "\"event\":\"started\"")) {
            started++;
        } else if (strstr(event, "\"event\":\"text_delta\"")) {
            tj_document document;
            CHECK(tj_read_memory_limits(event, strlen(event), &document,
                8192, 4096, TJ_MAX_NODES, 32));
            unsigned field = tj_field(&document, 1, "text");
            size_t old = strlen(text);
            CHECK(field && old + document.nodes[field].length < sizeof(text));
            memcpy(text + old, document.nodes[field].text, document.nodes[field].length);
            text[old + document.nodes[field].length] = 0;
            tj_free(&document);
        } else {
            CHECK(strstr(event, "\"event\":\"completed\""));
            terminal++;
        }
    }
    CHECK(started == 1 && terminal == 1 && !strcmp(text, "A€😀Z"));
    CHECK(service_route(s, "GET", "/requests/blocked-output", "", 0,
        reply, sizeof(reply), &stream) == 200);
    CHECK(strstr(reply, "\"status\":\"completed\"") && strstr(reply, "\"state\":\"ready\""));
    service_destroy(s); /* Callback descriptor and fixture survive worker join. */
    free(s);
    CHECK(!close(sockets[0]) && !close(sockets[1]));
    CHECK(!close(notices[0]) && !close(notices[1]));
}

int main(void)
{
    startup_failure_tests();
    wakeup_tests();
    blocked_output_test();
    /* Closing a terminal/old stream cannot target a newly admitted job. */
    service_session *session = calloc(1, sizeof(*session));
    if (!session || pthread_mutex_init(&session->lock, NULL)) {
        return 1;
    }
    int sockets[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets)) {
        return 1;
    }
    session->job = 1;
    strcpy(session->history[0].id, "new-control");
    strcpy(session->history[0].operation, "checkpoint");
    connection old = {.fd = sockets[0], .streaming = 1};
    strcpy(old.request_id, "old-generation");
    close_connection(&old, session);
    close(sockets[1]);
    if (session->cancel) {
        return 1;
    }
    strcpy(session->history[0].operation, "generate");
    strcpy(session->history[0].id, "new-generation");
    service_disconnect_request(session, "old-generation");
    if (session->cancel) {
        return 1;
    }
    service_disconnect_request(session, "new-generation");
    if (!session->cancel || strcmp(session->history[0].cancel_source, "disconnect")) {
        return 1;
    }
    pthread_mutex_destroy(&session->lock);
    free(session);
    char *arguments[] = {"test_service_server", "--port", "0", NULL};
    int status = service_http_main(3, arguments);
    if (status != 1 || poll_calls != 2) {
        fprintf(stderr, "poll failure regression: status=%d calls=%u\n", status, poll_calls);
        return 1;
    }
    /* Conservative incremental census: all 16 inputs, whole long tokenizer
     * workspace (not merely its delta), parser copy, generation/prefix work,
     * both pairs of ledgers, extra stack, plus 1 MiB rounding/allocator slack. */
    /* Also charge conservative padded bounds for native-tool history/controller
     * fields; the guard and its allowance remain unchanged. */
    size_t tool_control_allowance = SERVICE_IDS * (size_t)32 + 128;
    size_t incremental_host = tool_control_allowance + CLIENTS * (size_t)(262144 - BODY_LIMIT) +
        2293792 + 262145 + 2 * 34816 + 4 * (4352 - 256) * sizeof(unsigned) +
        100000 + 1048576;
    metal_allocation_plan plan;
    if (metal_plan_create((lunelette_metal_limits){4352, 256}, &plan) ||
        plan.guard_growth - (plan.scratch_bytes + plan.kv_bytes - 142345216) != 8388608 ||
        incremental_host > 8388608) {
        return 1;
    }
    printf("incremental_host_census_with_slack=%zu allowance=8388608\n", incremental_host);
    printf("connection=%zu connections16=%zu long_inputs16=%zu\n",
           sizeof(connection), 16 * sizeof(connection), (size_t)16 * 266241);
    puts("service transport EINTR/fatal-poll cleanup passed");
    return 0;
}
