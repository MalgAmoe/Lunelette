/* Internal bounded stdio diagnostics. No network listener or HTTP wire envelope.
 * One transport owner serializes replies/events; the existing worker owns inference. */
#define _POSIX_C_SOURCE 200809L
#include "session.h"
#ifdef SERVICE_NATIVE
#include "native.h"
#endif
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifndef SERVICE_NATIVE
#include "../tests/support/service_generator.h"
#endif

static volatile sig_atomic_t stopping;
static void stop(int sig)
{
    (void)sig;
    stopping = 1;
}
static int nonblock(int fd)
{
    int flags = fcntl(fd, F_GETFL);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}
static void notice(void *context)
{
    int saved = errno;
    char byte = 1;
    while (write(*(int *)context, &byte, 1) < 0 && errno == EINTR) {}
    errno = saved;
}
/* Output is bounded in bytes and wall time, including a stopped reader. */
static int emit(const char *text)
{
    size_t length = strlen(text), sent = 0;
    struct timespec start, current;
    clock_gettime(CLOCK_MONOTONIC, &start);
    while (sent < length && !stopping) {
        struct pollfd fd = {STDOUT_FILENO, POLLOUT, 0};
        int result = poll(&fd, 1, 50);
        if (result < 0 && errno != EINTR) {
            return 0;
        }
        if (result > 0) {
            ssize_t count = write(STDOUT_FILENO, text + sent, length - sent);
            if (count > 0) {
                sent += (size_t)count;
            } else if (count < 0 && errno != EAGAIN && errno != EINTR) {
                return 0;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &current);
        if (current.tv_sec - start.tv_sec >= 2) {
            return 0;
        }
    }
    return sent == length;
}
/* Never cancel a worker thread inside the runtime. If safe-boundary teardown
 * stalls, terminate this diagnostic process rather than free live worker state. */
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t wake;
    int finished;
} shutdown_guard;
static void *shutdown_deadline(void *context)
{
    shutdown_guard *guard = context;
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 3;
    pthread_mutex_lock(&guard->lock);
    while (!guard->finished) {
        int status = pthread_cond_timedwait(&guard->wake, &guard->lock, &deadline);
        if (status && !guard->finished) {
            _Exit(1);
        }
    }
    pthread_mutex_unlock(&guard->lock);
    return NULL;
}
static void destroy_bounded(service_session *session)
{
    shutdown_guard guard = {0};
    pthread_t thread;
    if (pthread_mutex_init(&guard.lock, NULL) || pthread_cond_init(&guard.wake, NULL) ||
        pthread_create(&thread, NULL, shutdown_deadline, &guard)) {
        _Exit(1);
    }
    service_destroy(session);
    pthread_mutex_lock(&guard.lock);
    guard.finished = 1;
    pthread_cond_signal(&guard.wake);
    pthread_mutex_unlock(&guard.lock);
    pthread_join(thread, NULL);
    pthread_cond_destroy(&guard.wake);
    pthread_mutex_destroy(&guard.lock);
}
static const char *string(tj_document *doc, const char *key, char *buffer, size_t size)
{
    unsigned node = tj_field(doc, 1, key);
    if (!node || doc->nodes[node].kind != '"' || doc->nodes[node].length >= size ||
        memchr(doc->nodes[node].text, 0, doc->nodes[node].length)) {
        return NULL;
    }
    memcpy(buffer, doc->nodes[node].text, doc->nodes[node].length);
    buffer[doc->nodes[node].length] = 0;
    return buffer;
}
static int command(service_session *session, const char *line, size_t length,
                   char active[65])
{
    tj_document doc = {0};
    char reply[64000], output[65536], path[256];
    char op_text[32], body_text[262145], request_text[65];
    unsigned id = 0, sid = 0;
    int stream = 0, status = 400;
    const char *method = "POST", *operation = NULL, *body = NULL, *request = NULL;
    if (!tj_read_memory_limits(line, length, &doc, 524288, 524288, 64, 4) ||
        !tj_integer(&doc, tj_field(&doc, 1, "id"), &id) || !id ||
        !(operation = string(&doc, "command", op_text, sizeof(op_text)))) {
        snprintf(reply, sizeof(reply), "{\"error\":\"invalid_command\"}");
        goto done;
    }
    if (doc.nodes[1].kind != '{') {
        snprintf(reply, sizeof(reply), "{\"error\":\"invalid_command\"}");
        goto done;
    }
    unsigned seen = 0;
    for (unsigned node = doc.nodes[1].child; node; node = doc.nodes[doc.nodes[node].next].next) {
        static const char *fields[] = {"command", "id", "session", "request", "body"};
        unsigned field;
        for (field = 0; field < 5; field++) {
            if (doc.nodes[node].length == strlen(fields[field]) &&
                !memcmp(doc.nodes[node].text, fields[field], doc.nodes[node].length)) {
                break;
            }
        }
        if (field == 5 || (seen & (1u << field))) {
            snprintf(reply, sizeof(reply), "{\"error\":\"invalid_command\"}");
            goto done;
        }
        seen |= 1u << field;
    }
    body = string(&doc, "body", body_text, sizeof(body_text));
    if ((tj_field(&doc, 1, "body") && !body) ||
        (tj_field(&doc, 1, "session") && !tj_integer(&doc, tj_field(&doc, 1, "session"), &sid))) {
        snprintf(reply, sizeof(reply), "{\"error\":\"invalid_command\"}");
        goto done;
    }
    request = string(&doc, "request", request_text, sizeof(request_text));
    tj_integer(&doc, tj_field(&doc, 1, "session"), &sid);
    path[0] = 0;
    if (!strcmp(operation, "health") || !strcmp(operation, "info")) {
        method = "GET";
        snprintf(path, sizeof(path), "/%s", operation);
    } else if (!strcmp(operation, "session_create")) {
        strcpy(path, "/sessions");
    } else if (!strcmp(operation, "request_get") || !strcmp(operation, "cancel")) {
        if (request && strlen(request) <= 64 && *request &&
            strspn(request, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == strlen(request)) {
            method = !strcmp(operation, "request_get") ? "GET" : "POST";
            snprintf(path, sizeof(path), "/requests/%s%s", request,
                !strcmp(operation, "cancel") ? "/cancel" : "");
        }
    } else if (sid) {
        const char *suffix = NULL;
        if (!strcmp(operation, "session_get")) {
            method = "GET";
            suffix = "";
        } else if (!strcmp(operation, "session_close")) {
            method = "DELETE";
            suffix = "";
        } else if (!strcmp(operation, "message")) {
            suffix = "/messages";
        } else if (!strcmp(operation, "generate")) {
            suffix = "/generate";
        } else if (!strcmp(operation, "reset")) {
            suffix = "/reset";
        } else if (!strcmp(operation, "checkpoint")) {
            suffix = "/checkpoint";
        } else if (!strcmp(operation, "restore")) {
            suffix = "/restore";
        }
        if (suffix) {
            snprintf(path, sizeof(path), "/sessions/%u%s", sid, suffix);
        }
    }
    if (!*path) {
        snprintf(reply, sizeof(reply), "{\"error\":\"unknown_command\"}");
    } else if (*active && !strcmp(operation, "generate")) {
        status = 409;
        snprintf(reply, sizeof(reply), "{\"error\":\"busy_stream\"}");
    } else {
        status = service_route(session, method, path, body ? body : "", body ? strlen(body) : 0,
            reply, sizeof(reply), &stream);
        if (stream) {
            pthread_mutex_lock(&session->lock);
            strcpy(active, session->history[session->active].id);
            pthread_mutex_unlock(&session->lock);
        }
    }
done:
    snprintf(output, sizeof(output), "{\"id\":%u,\"status\":%d,\"stream\":%s,\"body\":%s}\n",
        id, status, stream ? "true" : "false", reply);
    tj_free(&doc);
    return emit(output);
}
int main(int argc, char **argv)
{
    service_generator generator = {0};
#ifdef SERVICE_NATIVE
    /* Native parser retains one ownership path; the internal adapter supplies
     * its required port argument, never exposes it to diagnostic callers. */
    char **args = calloc((size_t)argc + 3, sizeof(*args));
    if (!args) {
        return 1;
    }
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--port") || !strcmp(argv[i], "--api")) {
            free(args);
            return 2;
        }
        args[i] = argv[i];
    }
    args[argc] = "--port";
    args[argc + 1] = "0";
    unsigned ignored;
    int opened = service_native_open(argc + 2, args, &generator, &ignored);
    free(args);
    if (!opened) {
        return 2;
    }
#else
    unsigned tick = 10;
    if (argc != 1 && (argc != 3 || strcmp(argv[1], "--tick-ms"))) {
        return 2;
    }
    if (argc == 3) {
        char *end;
        unsigned long value = strtoul(argv[2], &end, 10);
        if (!*argv[2] || *end || value > 1000) {
            return 2;
        }
        tick = (unsigned)value;
    }
    fixture_generator fixture = {.delay_ms = tick};
    generator = (service_generator){.context = &fixture, .next = fixture_next,
        .materialize = fixture_materialize, .reset = fixture_reset, .destroy = fixture_destroy,
        .chat_frame = fixture_chat_frame, .chat_reset = fixture_chat_reset};
#endif
    struct sigaction action = {0};
    action.sa_handler = stop;
    sigemptyset(&action.sa_mask);
    sigaction(SIGTERM, &action, NULL);
    sigaction(SIGINT, &action, NULL);
    signal(SIGPIPE, SIG_IGN);
    service_session *session = calloc(1, sizeof(*session));
    if (!session || !service_init(session, generator)) {
        generator.destroy(generator.context);
        free(session);
        return 1;
    }
    int pipes[2];
    if (pipe(pipes)) {
        destroy_bounded(session);
        free(session);
        return 1;
    }
    int result = 1;
    if (!nonblock(pipes[0]) || !nonblock(pipes[1]) || !nonblock(STDIN_FILENO) ||
        !nonblock(STDOUT_FILENO)) {
        goto cleanup;
    }
    service_set_event_notice(session, notice, &pipes[1]);
    fprintf(stderr, "{\"event\":\"diagnostic_ready\"}\n");
    fflush(stderr);
    char input[524289], active[65] = "";
    size_t used = 0;
    result = 0;
    while (!stopping) {
        char discard[256];
        while (read(pipes[0], discard, sizeof(discard)) > 0) {}
        char event[SERVICE_EVENT_BYTES], output[SERVICE_EVENT_BYTES + 32];
        if (*active && service_event(session, event)) {
            event[strcspn(event, "\r\n")] = 0;
            snprintf(output, sizeof(output), "{\"event\":%s}\n", event);
            if (!emit(output)) {
                result = 1;
                break;
            }
            if (strstr(event, "\"event\":\"completed\"") ||
                strstr(event, "\"event\":\"cancelled\"") || strstr(event, "\"event\":\"error\"")) {
                active[0] = 0;
            }
            continue;
        }
        struct pollfd polls[2] = {{STDIN_FILENO, POLLIN, 0}, {pipes[0], POLLIN, 0}};
        int ready = poll(polls, 2, 50);
        if (ready < 0 && errno != EINTR) {
            result = 1;
            break;
        }
        if (polls[0].revents & (POLLIN | POLLHUP)) {
            char byte;
            ssize_t count = read(STDIN_FILENO, &byte, 1);
            if (!count) {
                result = used ? 1 : 0;
                break;
            }
            if (count < 0) {
                if (errno != EAGAIN && errno != EINTR) {
                    result = 1;
                    break;
                }
                continue;
            }
            if (used == sizeof(input) - 1 || !byte) {
                result = 1;
                break;
            }
            input[used++] = byte;
            if (byte == '\n') {
                if (!command(session, input, used, active)) {
                    result = 1;
                    break;
                }
                used = 0;
            }
        }
    }
    if (*active) {
        service_disconnect_request(session, active);
    }
cleanup:
    destroy_bounded(session);
    close(pipes[0]);
    close(pipes[1]);
    free(session);
    return result;
}
