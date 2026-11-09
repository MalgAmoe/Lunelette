#define _POSIX_C_SOURCE 200809L
#include "session.h"
#ifdef SERVICE_NATIVE
#include "native.h"
#endif
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define CLIENTS 16
#define HEADER_LIMIT 4096
#define BODY_LIMIT 8192
typedef struct {
    int fd, closing, parsed;
    int chat, chat_stream, chat_usage, chat_headers;
    uint64_t created;
    char chat_text[4097];
    char request_id[65];
    size_t received, header, body, sent, output_length;
    double deadline;
    char *input;
    size_t input_limit, body_limit;
    char output[65536];
} connection;
static volatile sig_atomic_t stopping;

static void signal_stop(int number)
{
    (void)number;
    stopping = 1;
}
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}
static int nonblocking(int fd)
{
    int flags = fcntl(fd, F_GETFL, 0);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}
/* Both ends belong to the HTTP thread; keep them alive until worker join. */
static int notice_open(int descriptors[2])
{
    descriptors[0] = descriptors[1] = -1;
    if (pipe(descriptors)) {
        return 0;
    }
    for (unsigned i = 0; i < 2; i++) {
        int flags = fcntl(descriptors[i], F_GETFD);
        if (flags < 0 || fcntl(descriptors[i], F_SETFD, flags | FD_CLOEXEC) < 0 ||
            !nonblocking(descriptors[i])) {
            int saved_errno = errno;
            close(descriptors[0]);
            close(descriptors[1]);
            descriptors[0] = descriptors[1] = -1;
            errno = saved_errno;
            return 0;
        }
    }
    return 1;
}
static void notice_write(void *context)
{
    int saved_errno = errno;
    int fd = *(int *)context;
    char byte = 1;
    /* EAGAIN means a notice is already readable. Other failures are harmless:
     * the queue remains authoritative and the 50 ms deadline poll remains. */
    while (write(fd, &byte, 1) < 0 && errno == EINTR) {}
    errno = saved_errno;
}
static void notice_drain(int fd)
{
    int saved_errno = errno;
    char bytes[256];
    ssize_t length;
    do {
        length = read(fd, bytes, sizeof(bytes));
    } while (length > 0 || (length < 0 && errno == EINTR));
    errno = saved_errno;
}
static void close_connection(connection *c, service_session *s)
{
    if (c->chat) {
        service_chat_release(s, c->request_id);
    }
    close(c->fd);
    free(c->input);
    memset(c, 0, sizeof(*c));
    c->fd = -1;
}
static void response(connection *c, int status, const char *body)
{
    c->closing = 1;
    c->sent = 0;
    c->output_length = (size_t)snprintf(c->output, sizeof(c->output),
        "HTTP/1.1 %d Result\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
        "Connection: close\r\n\r\n%s", status, strlen(body), body);
    c->deadline = now() + 2.0;
}
static void bad_request(service_session *session, connection *c)
{
    char reply[512];
    (void)session;
    service_openai_error(reply, sizeof(reply), "Invalid HTTP request", "invalid_http");
    response(c, 400, reply);
}
/* Parse only complete bounded headers. GET may omit Content-Length; all other
 * requests require it. Reject transfer coding, ambiguous lengths and pipelining. */
static int headers(connection *c, char *method, char *path)
{
    char *end = strstr(c->input, "\r\n\r\n");
    if (!end) {
        return c->received >= HEADER_LIMIT ? -1 : 0;
    }
    c->header = (size_t)(end - c->input) + 4;
    if (c->header > HEADER_LIMIT || memchr(c->input, 0, c->received)) {
        return -1;
    }
    char copy[HEADER_LIMIT + 1];
    memcpy(copy, c->input, c->header);
    copy[c->header] = 0;
    char *line = strstr(copy, "\r\n");
    if (!line) {
        return -1;
    }
    *line = 0;
    int used = 0;
    if (sscanf(copy, "%15s %255s HTTP/1.1%n", method, path, &used) != 2 ||
        !used || copy[used] || path[0] != '/') {
        return -1;
    }
    unsigned lengths = 0, hosts = 0;
    char *p = line + 2;
    while (*p != '\r') {
        char *next = strstr(p, "\r\n");
        if (!next || *p == ' ' || *p == '\t') {
            return -1;
        }
        *next = 0;
        char *colon = strchr(p, ':');
        if (!colon || colon == p) {
            return -1;
        }
        for (char *q = p; q < colon; q++) {
            if (!( (*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z') ||
                   (*q >= '0' && *q <= '9') || *q == '-')) {
                return -1;
            }
        }
        *colon++ = 0;
        while (*colon == ' ' || *colon == '\t') {
            colon++;
        }
        if (!strcasecmp(p, "Transfer-Encoding")) {
            return -1;
        }
        if (!strcasecmp(p, "Host")) {
            if (++hosts != 1 || !*colon) {
                return -1;
            }
        }
        if (!strcasecmp(p, "Content-Length")) {
            if (++lengths != 1 || !*colon) {
                return -1;
            }
            size_t length = 0;
            for (; *colon >= '0' && *colon <= '9'; colon++) {
                length = length * 10 + (unsigned)(*colon - '0');
                if (length > c->body_limit) {
                    return -1;
                }
            }
            while (*colon == ' ' || *colon == '\t') {
                colon++;
            }
            if (*colon) {
                return -1;
            }
            c->body = length;
        }
        p = next + 2;
    }
    return hosts == 1 && (lengths == 1 || !strcmp(method, "GET")) ? 1 : -1;
}

/* Consume typed events even for buffered JSON; never parse native NDJSON. */
static int chat_pump(connection *c, service_session *s)
{
    service_chat_event e;
    if (!service_chat_poll(s, c->request_id, &e)) {
        return 0;
    }
    if (e.type == 4) {
        char error[512];
        service_openai_error(error, sizeof(error), e.reason,
            e.status == 400 ? "invalid_request" : "execution_error");
        if (!c->chat_headers) {
            response(c, e.status, error);
        } else {
            c->output_length = (size_t)snprintf(c->output, sizeof(c->output), "data: %s\n\n", error);
            c->closing = 1;
        }
        return 1;
    }
    if (!c->chat_stream) {
        if (e.type == 2) {
            size_t old = strlen(c->chat_text), length = strlen(e.text);
            if (length > sizeof(c->chat_text) - old - 1) {
                service_openai_error(c->output, sizeof(c->output), "result overflow", "result_overflow");
                char error[512];
                strcpy(error, c->output);
                response(c, 500, error);
                return 1;
            }
            memcpy(c->chat_text + old, e.text, length + 1);
        } else if (e.type == 3) {
            char body[30000];
            strcpy(e.text, c->chat_text);
            if (!service_openai_render(body, sizeof(body), c->request_id, c->created, &e, 0, 1)) {
                service_openai_error(body, sizeof(body), "serialization overflow", "result_overflow");
                response(c, 500, body);
            } else {
                response(c, 200, body);
            }
        }
        return 1;
    }
    size_t prefix = 0;
    if (!c->chat_headers) {
        prefix = (size_t)snprintf(c->output, sizeof(c->output),
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
        c->chat_headers = 1;
    }
    if (!service_openai_render(c->output + prefix, sizeof(c->output) - prefix,
                               c->request_id, c->created, &e, 1, 0)) {
        goto serialization_error;
    }
    c->output_length = strlen(c->output);
    if (e.type == 3) {
        if (c->chat_usage) {
            e.type = 5;
            if (!service_openai_render(c->output + c->output_length,
                    sizeof(c->output) - c->output_length, c->request_id, c->created, &e, 1, 1)) {
                goto serialization_error;
            }
            c->output_length = strlen(c->output);
        }
        if (sizeof("data: [DONE]\n\n") > sizeof(c->output) - c->output_length) {
            goto serialization_error;
        }
        strcpy(c->output + c->output_length, "data: [DONE]\n\n");
        c->output_length += strlen("data: [DONE]\n\n");
        c->closing = 1;
    }
    return 1;
serialization_error: {
        char error[512];
        service_openai_error(error, sizeof(error), "Serialization overflow", "result_overflow");
        snprintf(c->output + prefix, sizeof(c->output) - prefix, "data: %s\n\n", error);
        c->output_length = strlen(c->output);
        c->closing = 1;
        return 1;
    }
}

#ifndef SERVICE_NATIVE
#include "../tests/support/service_generator.h"
#endif
int main(int argc, char **argv)
{
    unsigned port = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--api") || !strcmp(argv[i], "--tools") ||
            !strcmp(argv[i], "--evaluation-mode") || !strcmp(argv[i], "--replay-logits") ||
            !strcmp(argv[i], "--prefix-reuse")) {
            fprintf(stderr, "obsolete API selector or diagnostic-only flag\n");
            return 2;
        }
    }
#ifdef SERVICE_NATIVE
    service_generator generator = {0};
    if (!service_native_open(argc, argv, &generator, &port)) {
        fprintf(stderr, "native service requires explicit --model --tokenizer --strategy resident-fp32|compact-fp8-arithmetic|compact-fp8-lookup --prefill mps|custom --port N; optional --context 256|4352 --prefill-chunk 256|128 (128 requires4352); startup failed\n");
        return 2;
    }
#else
    unsigned delay = 10;
    int port_seen = 0;
    for (int i = 1; i < argc; i += 2) {
        char *end;
        if (i + 1 >= argc || !*argv[i + 1] || argv[i + 1][0] == '-') {
            return 2;
        }
        errno = 0;
        unsigned long value = strtoul(argv[i + 1], &end, 10);
        if (errno || *end) {
            return 2;
        }
        if (!strcmp(argv[i], "--port") && value <= 65535) {
            port = (unsigned)value;
            port_seen = 1;
        } else if (!strcmp(argv[i], "--tick-ms") && value <= 1000) {
            delay = (unsigned)value;
        } else {
            return 2;
        }
    }
    if (!port_seen) {
        fprintf(stderr, "test executable requires --port (0 selects ephemeral loopback port)\n");
        return 2;
    }
#endif
    struct sigaction action = {0};
    action.sa_handler = signal_stop;
    sigemptyset(&action.sa_mask);
    sigaction(SIGTERM, &action, NULL);
    sigaction(SIGINT, &action, NULL);
    signal(SIGPIPE, SIG_IGN);
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in address = {0};
    address.sin_family = AF_INET;
    inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    address.sin_port = htons((unsigned short)port);
    if (listener < 0 || !nonblocking(listener) ||
        bind(listener, (struct sockaddr *)&address, sizeof(address)) || listen(listener, CLIENTS)) {
        perror("loopback listen");
        if (listener >= 0) {
            close(listener);
        }
#ifdef SERVICE_NATIVE
        generator.destroy(generator.context);
#endif
        return 1;
    }
    socklen_t address_length = sizeof(address);
    if (getsockname(listener, (struct sockaddr *)&address, &address_length)) {
        close(listener);
#ifdef SERVICE_NATIVE
        generator.destroy(generator.context);
#endif
        return 1;
    }
#ifndef SERVICE_NATIVE
    fixture_generator fixture = {.delay_ms = delay};
    service_generator generator = {.context = &fixture, .next = fixture_next,
        .materialize = fixture_materialize, .reset = fixture_reset, .destroy = fixture_destroy,
        .chat_frame = fixture_chat_frame, .chat_reset = fixture_chat_reset};
#endif
    service_session *session = calloc(1, sizeof(*session));
    if (!session || !service_init(session, generator)) {
        if (generator.info) {
            generator.destroy(generator.context);
        }
        free(session);
        close(listener);
        return 1;
    }
    int notices[2];
    if (!notice_open(notices)) {
        perror("service notice pipe");
        service_destroy(session);
        free(session);
        close(listener);
        return 1;
    }
    service_set_event_notice(session, notice_write, &notices[1]);
    fprintf(stderr, "{\"event\":\"listening\",\"port\":%u,\"model_loaded\":%s}\n",
            ntohs(address.sin_port), generator.info ? "true" : "false");
    fflush(stderr);
    connection *clients = calloc(CLIENTS, sizeof(*clients));
    if (!clients) {
        service_destroy(session);
        close(notices[0]);
        close(notices[1]);
        free(session);
        close(listener);
        return 1;
    }
    size_t body_limit = generator.context_capacity > 256 ? 262144 : BODY_LIMIT;
    for (unsigned i = 0; i < CLIENTS; i++) {
        clients[i].fd = -1;
    }
    int exit_status = 0;
    while (!stopping) {
        /* Drain BEFORE checking the queue. An arrival after that check leaves
         * a readable byte for poll, including arrivals just before sleeping.
         * Do not retain readability when a slow client's output is full. */
        notice_drain(notices[0]);
        int immediate = 0;
        struct pollfd polls[CLIENTS + 2] = {{listener, POLLIN, 0}};
        polls[CLIENTS + 1] = (struct pollfd){notices[0], POLLIN, 0};
        for (unsigned i = 0; i < CLIENTS; i++) {
            connection *c = &clients[i];
            if (c->fd >= 0 && c->chat && !c->closing && c->sent == c->output_length) {
                c->sent = c->output_length = 0;
                /* Buffered JSON still consumes the authoritative queue promptly.
                 * A notice is coalesced, not one notification per queued event. */
                unsigned drained = 0;
                while (!c->closing && !c->output_length && drained < SERVICE_EVENTS && chat_pump(c, session)) {
                    drained++;
                }
                immediate = drained == SERVICE_EVENTS;
            }
            polls[i + 1].fd = c->fd;
            polls[i + 1].events = POLLIN;
            if (c->output_length > c->sent) {
                polls[i + 1].events |= POLLOUT;
            }
        }
        int result = poll(polls, CLIENTS + 2, immediate ? 0 : 50);
        if (result < 0) {
            if (errno == EINTR) {
                continue;
            }
            perror("service poll");
            exit_status = 1;
            break;
        }
        if (polls[0].revents & POLLIN) {
            int fd = accept(listener, NULL, NULL);
            if (fd >= 0) {
                unsigned slot;
                for (slot = 0; slot < CLIENTS && clients[slot].fd >= 0; slot++) {}
                if (slot == CLIENTS || !nonblocking(fd)) {
                    close(fd);
                } else {
                    clients[slot].input_limit = HEADER_LIMIT + body_limit;
                    clients[slot].body_limit = body_limit;
                    clients[slot].input = malloc(clients[slot].input_limit + 1);
                    if (!clients[slot].input) {
                        close(fd);
                        continue;
                    }
                    clients[slot].fd = fd;
                    clients[slot].deadline = now() + 2.0;
                }
            }
        }
        for (unsigned i = 0; i < CLIENTS; i++) {
            connection *c = &clients[i];
            if (c->fd < 0) {
                continue;
            }
            int revents = polls[i + 1].revents;
            int dead = (revents & (POLLERR | POLLHUP | POLLNVAL)) != 0;
            if (!dead && (revents & POLLIN)) {
                ssize_t n = recv(c->fd, c->input + c->received,
                                 c->input_limit - c->received, 0);
                if (n <= 0) {
                    dead = n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
                } else if (c->parsed || c->chat) {
                    dead = 1;
                } else {
                    c->received += (size_t)n;
                    c->input[c->received] = 0;
                    char method[16], path[256];
                    int parsed = headers(c, method, path);
                    if (parsed < 0) {
                        c->parsed = 1;
                        bad_request(session, c);
                    } else if (parsed > 0 && c->received >= c->header + c->body) {
                        c->parsed = 1;
                        if (c->received != c->header + c->body) {
                            bad_request(session, c);
                        } else {
                            char reply[64000];
                            /* A completed stream must finish transport delivery before
                             * another generation can consume the shared event ring. */
                            int status;
                            if (!strcmp(method, "GET") && !strcmp(path, "/v1/models") && !c->body) {
                                status = 200;
                                snprintf(reply, sizeof(reply), "%s", service_openai_models());
                            } else if (!strcmp(method, "POST") && !strcmp(path, "/v1/chat/completions")) {
                                service_chat_input input;
                                status = service_openai_parse(c->input + c->header, c->body,
                                    session->generator.context_capacity > 256, &input);
                                if (status == 200) {
                                    c->chat_stream = input.stream;
                                    c->chat_usage = input.usage;
                                    status = service_chat_submit(session, &input, c->request_id, &c->created);
                                    if (status == 200) {
                                        c->chat = 1;
                                    }
                                }
                                if (status == 400 || status == 404) {
                                    service_openai_input_error(reply, sizeof(reply), &input, status);
                                } else if (status != 200) {
                                    service_openai_error(reply, sizeof(reply),
                                        status == 429 ? "Worker busy; retry after response release" : "Admission failed",
                                        status == 429 ? "busy" : "execution_error");
                                }
                                tj_free(&input.document);
                            } else if ((strcmp(method, "GET") ||
                                       (strcmp(path, "/health") && strcmp(path, "/info")))) {
                                status = 404;
                                service_openai_error(reply, sizeof(reply), "Unknown route", "not_found");
                            } else if (!strcmp(path, "/health") && !c->body) {
                                status = 200;
                                pthread_mutex_lock(&session->lock);
                                snprintf(reply, sizeof(reply),
                                    "{\"api\":\"openai\",\"model_loaded\":%s,\"runtime_ready\":%s,"
                                    "\"worker_busy\":%s,\"requires_reset\":%s,\"test_only\":%s}",
                                    session->generator.info ? "true" : "false",
                                    session->generator.info && strcmp(session->state, "needs_reset") ? "true" : "false",
                                    session->chat ? "true" : "false",
                                    !strcmp(session->state, "needs_reset") ? "true" : "false",
                                    session->generator.info ? "false" : "true");
                                pthread_mutex_unlock(&session->lock);
                            } else if (!strcmp(path, "/info") && !strcmp(method, "GET") && !c->body) {
                                status = 200;
                                snprintf(reply, sizeof(reply),
                                    "{\"api\":\"openai\",\"model\":\"%s\",\"greedy_only\":true,"
                                    "\"temperature_default\":0,\"stateless_chat\":true,\"native_mutation_routes\":false,"
                                    "\"model_loaded\":%s,\"context_capacity\":%u,\"max_completion_tokens\":256,"
                                    "\"max_output_bytes\":4096,\"test_only\":%s,\"runtime\":%s}",
                                    SERVICE_OPENAI_MODEL, session->generator.info ? "true" : "false",
                                    session->generator.context_capacity ? session->generator.context_capacity : 256,
                                    session->generator.info ? "false" : "true",
                                    session->generator.info ? session->generator.info : "null");
                            } else if (c->body) {
                                status = 400;
                                service_openai_error(reply, sizeof(reply), "Unexpected GET body", "invalid_http");
                            } else {
                                status = 404;
                                service_openai_error(reply, sizeof(reply), "Unknown route", "not_found");
                            }
                            if (c->chat) {
                                c->deadline = now() + 120.0;
                            } else {
                                response(c, status, reply);
                            }
                        }
                    }
                }
            }
            if (!dead && (revents & POLLOUT) && c->sent < c->output_length) {
                ssize_t n = send(c->fd, c->output + c->sent, c->output_length - c->sent, 0);
                if (n > 0) {
                    c->sent += (size_t)n;
                    c->deadline = now() + (c->chat ? 120.0 : 2.0);
                } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    dead = 1;
                }
            }
            if (now() >= c->deadline ||
                (c->closing && c->sent == c->output_length)) {
                dead = 1;
            }
            if (dead) {
                close_connection(c, session);
            }
        }
    }
    close(listener);
    for (unsigned i = 0; i < CLIENTS; i++) {
        if (clients[i].fd >= 0) {
            close_connection(&clients[i], session);
        }
    }
    free(clients);
    service_destroy(session);
    close(notices[0]);
    close(notices[1]);
    free(session);
    return exit_status;
}
