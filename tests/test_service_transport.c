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

#include "support/transport_syscalls.h"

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

#include "support/transport_cases.h"

/* No sockets: hold a completed chat's actual serialized transport bytes to
 * prove admission stays busy until close/abandonment releases the lease. */
static void chat_drain_tests(void)
{
    service_session *s = calloc(1, sizeof(*s));
    CHECK(s);
    fixture_generator fixture = {0};
    service_generator g = {.context = &fixture, .next = fixture_next,
        .materialize = fixture_materialize, .reset = fixture_reset, .destroy = fixture_destroy,
        .chat_frame = fixture_chat_frame, .chat_reset = fixture_chat_reset};
    CHECK(service_init(s, g));
    const char body[] = "{\"model\":\"ministral-3-3b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    for (unsigned mode = 0; mode < 2; mode++) {
        connection *c = calloc(1, sizeof(*c));
        CHECK(c);
        c->fd = open("/dev/null", O_WRONLY);
        CHECK(c->fd >= 0);
        c->input = malloc(1);
        CHECK(c->input);
        c->chat = 1;
        c->chat_stream = (int)mode;
        c->chat_usage = 1;
        service_chat_input input;
        CHECK(service_openai_parse(body, strlen(body), 0, &input) == 200);
        CHECK(service_chat_submit(s, &input, c->request_id, &c->created) == 200);
        for (unsigned i = 0; i < 3000 && !c->closing; i++) {
            c->sent = c->output_length = 0;
            chat_pump(c, s);
            struct timespec delay = {0, 1000000};
            nanosleep(&delay, NULL);
        }
        CHECK(c->closing && c->output_length && c->sent == 0);
        CHECK(strstr(c->output, mode ? "data: [DONE]" : "chat.completion"));
        CHECK(service_openai_parse(body, strlen(body), 0, &input) == 200);
        char other[65];
        uint64_t created;
        CHECK(service_chat_submit(s, &input, other, &created) == 429);
        tj_free(&input.document);
        if (mode) {
            /* A post-header failure must not masquerade as a successful DONE. */
            pthread_mutex_lock(&s->lock);
            CHECK(!s->job && !s->count);
            service_chat_event *e = &s->chat->events[s->head];
            memset(e, 0, sizeof(*e));
            e->type = 4;
            e->status = 500;
            strcpy(e->reason, "event_queue_overflow");
            s->count = 1;
            pthread_mutex_unlock(&s->lock);
            c->closing = 0;
            c->sent = c->output_length = 0;
            CHECK(chat_pump(c, s));
            CHECK(c->closing && strstr(c->output, "event_queue_overflow"));
            CHECK(!strstr(c->output, "[DONE]"));
        }
        close_connection(c, s);
        CHECK(!s->chat);
        free(c);
    }
    service_destroy(s);
    free(s);
}

int main(void)
{
    chat_drain_tests();
    startup_failure_tests();
    wakeup_tests();
    blocked_output_test();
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
    /* Chat adds one reclaimable job, a larger bounded parser, normalization
     * scratch and per-connection retained JSON text. Still within the same guard. */
    size_t chat_allowance = sizeof(service_chat_job) + 4096 * sizeof(tj_node) +
        32769 + sizeof(service_chat_input) + CLIENTS * (size_t)4097;
    size_t incremental_host = chat_allowance + tool_control_allowance + CLIENTS * (size_t)(262144 - BODY_LIMIT) +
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
