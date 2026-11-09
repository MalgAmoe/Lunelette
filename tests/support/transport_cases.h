/* Common transport component tests; include after the selected transport source.
 * Requires its notice/nonblocking helpers and the synthetic generator. */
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
