#define _POSIX_C_SOURCE 200809L
#include "session.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdatomic.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%d: %s\n", __LINE__, #x); exit(1); } } while (0)
static const char request[] = "{\"model\":\"ministral-3-3b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
static void pause_ms(void)
{
    struct timespec t = {0, 1000000};
    nanosleep(&t, NULL);
}
static void parse(const char *text, int status)
{
    service_chat_input r;
    CHECK(service_openai_parse(text, strlen(text), 0, &r) == status);
    tj_free(&r.document);
}
static void parameter(const char *field, int status)
{
    char text[2048];
    snprintf(text, sizeof(text), "%.*s,%s}", (int)strlen(request) - 1, request, field);
    parse(text, status);
}
static int encode(void *context, const unsigned char *text, size_t length, unsigned **ids, size_t *count)
{
    (void)context;
    *ids = malloc((length + 1) * sizeof(**ids));
    CHECK(*ids);
    for (size_t i = 0; i < length; i++) {
        (*ids)[i] = text[i];
    }
    *count = length;
    return 1;
}
typedef struct {
    atomic_int block, entered;
    int reset_fail, large, many;
    unsigned resets, nexts;
} fixture;
static int frame(void *context, const service_conversation *c, unsigned *ids, unsigned *count)
{
    fixture *f = context;
    atomic_store(&f->entered, 1);
    while (atomic_load(&f->block)) {
        pause_ms();
    }
    return service_conversation_frame(c, encode, context, ids, count);
}
static int reset_checked(void *context)
{
    fixture *f = context;
    f->resets++;
    f->nexts = 0;
    return !f->reset_fail;
}
static void reset(void *context)
{
    (void)context;
}
static void destroy(void *context)
{
    (void)context;
}
static int materialize(void *context, const unsigned *ids, unsigned count)
{
    (void)context;
    (void)ids;
    return count > 0;
}
static int next(void *context)
{
    fixture *f = context;
    return (f->many || !f->nexts++) ? 'A' : 256;
}
static int piece(void *context, unsigned token, unsigned char *out, size_t *count)
{
    fixture *f = context;
    (void)token;
    *count = f->large ? 1024 : 1;
    memset(out, 'A', *count);
    return 1;
}
static void submit(service_session *s, char id[65], const char *text)
{
    service_chat_input r;
    uint64_t created;
    CHECK(service_openai_parse(text, strlen(text), 0, &r) == 200);
    CHECK(service_chat_submit(s, &r, id, &created) == 200);
    CHECK(!r.document.data && created);
}
static service_chat_event terminal(service_session *s, const char *id)
{
    service_chat_event e;
    for (unsigned i = 0; i < 3000; i++) {
        if (service_chat_poll(s, id, &e) && e.type >= 3) {
            return e;
        }
        pause_ms();
    }
    CHECK(0);
    return e;
}
int main(void)
{
    parse(request, 200);
    parse("{}", 400);
    parse("{", 400);
    parse("{\"model\":\"other\"}", 404);
    parameter("\"temperature\":0.0", 200);
    parameter("\"temperature\":-0e1000", 200);
    parameter("\"temperature\":1e-999", 400);
    parameter("\"top_p\":1.00000000000000000000001", 400);
    parameter("\"top_p\":10e-1", 200);
    parameter("\"n\":null", 200);
    parameter("\"tools\":null", 400);
    parameter("\"temperature\":0.1", 400);
    parameter("\"max_tokens\":0", 400);
    parameter("\"max_tokens\":257", 400);
    parameter("\"max_tokens\":null", 400);
    parameter("\"max_tokens\":1,\"max_completion_tokens\":1", 400);
    parameter("\"stream_options\":{\"include_usage\":true}", 400);
    parameter("\"stream\":true,\"stream_options\":{\"include_usage\":true}", 200);
    parameter("\"response_format\":{\"type\":\"text\"}", 200);
    parameter("\"response_format\":{\"type\":\"json_object\"}", 400);
    parameter("\"model\":\"ministral-3-3b\"", 400);
    parse("{\"model\":\"ministral-3-3b\",\"messages\":[{\"role\":\"assistant\",\"content\":\"x\"}]}", 400);
    parse("{\"model\":\"ministral-3-3b\",\"messages\":[{\"role\":\"user\",\"content\":\"\\u0000\"}]}", 400);
    const char *bad_messages[] = {
        "[{\"role\":\"developer\",\"content\":\"x\"}]",
        "[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"user\",\"content\":\"y\"}]",
        "[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":\"\"},{\"role\":\"user\",\"content\":\"y\"}]",
        "[{\"role\":\"system\",\"content\":\"x\"}]",
        "[{\"role\":\"user\",\"content\":null}]",
        "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"text\":\"x\"}]}]"
    };
    char schema[8192];
    for (unsigned i = 0; i < sizeof(bad_messages) / sizeof(*bad_messages); i++) {
        snprintf(schema, sizeof(schema), "{\"model\":\"ministral-3-3b\",\"messages\":%s}", bad_messages[i]);
        parse(schema, 400);
    }
    /* Both independently advertised bounded collections reject the next item. */
    size_t at = (size_t)snprintf(schema, sizeof(schema), "{\"model\":\"ministral-3-3b\",\"messages\":[");
    for (unsigned i = 0; i < 129; i++) {
        at += (size_t)snprintf(schema + at, sizeof(schema) - at,
            "%s{\"role\":\"%s\",\"content\":\"x\"}", i ? "," : "", i % 2 ? "assistant" : "user");
    }
    snprintf(schema + at, sizeof(schema) - at, "]}");
    parse(schema, 400);
    at = (size_t)snprintf(schema, sizeof(schema), "{\"model\":\"ministral-3-3b\",\"messages\":[{\"role\":\"user\",\"content\":[");
    for (unsigned i = 0; i < 257; i++) {
        at += (size_t)snprintf(schema + at, sizeof(schema) - at,
            "%s{\"type\":\"text\",\"text\":\"\"}", i ? "," : "");
    }
    snprintf(schema + at, sizeof(schema) - at, "]}]}");
    parse(schema, 400);
    service_chat_event escaped_event = {.type = 3, .prompt = 5, .generated = 2};
    strcpy(escaped_event.reason, "eos");
    strcpy(escaped_event.text, "quote \" \\ \n €😀");
    char rendered[30000];
    CHECK(service_openai_render(rendered, sizeof(rendered), "chatcmpl-test", 1, &escaped_event, 0, 1));
    tj_document rendered_doc;
    CHECK(tj_read_memory_limits(rendered, strlen(rendered), &rendered_doc, sizeof(rendered), 4096, 100, 8));
    unsigned choices = tj_field(&rendered_doc, 1, "choices");
    unsigned choice = rendered_doc.nodes[choices].child;
    unsigned message = tj_field(&rendered_doc, choice, "message");
    unsigned content = tj_field(&rendered_doc, message, "content");
    CHECK(content && rendered_doc.nodes[content].length == strlen(escaped_event.text));
    CHECK(!memcmp(rendered_doc.nodes[content].text, escaped_event.text, strlen(escaped_event.text)));
    tj_free(&rendered_doc);
    escaped_event.type = 2;
    CHECK(service_openai_render(rendered, sizeof(rendered), "chatcmpl-test", 1, &escaped_event, 1, 0));
    CHECK(!strncmp(rendered, "data: ", 6));
    CHECK(tj_read_memory_limits(rendered + 6, strlen(rendered + 6), &rendered_doc,
                               sizeof(rendered), 4096, 100, 8));
    choices = tj_field(&rendered_doc, 1, "choices");
    choice = rendered_doc.nodes[choices].child;
    message = tj_field(&rendered_doc, choice, "delta");
    content = tj_field(&rendered_doc, message, "content");
    CHECK(content && rendered_doc.nodes[content].length == strlen(escaped_event.text));
    CHECK(!memcmp(rendered_doc.nodes[content].text, escaped_event.text, strlen(escaped_event.text)));
    tj_free(&rendered_doc);
    CHECK(!service_openai_render(rendered, 16, "chatcmpl-test", 1, &escaped_event, 0, 1));
    const char *history = "{\"model\":\"ministral-3-3b\",\"messages\":[{\"role\":\"system\",\"content\":\"s\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\",\"text\":\"b\"}]},{\"role\":\"assistant\",\"content\":\"c\"},{\"role\":\"user\",\"content\":\"d\"}]}";
    service_chat_input input;
    CHECK(service_openai_parse(history, strlen(history), 0, &input) == 200);
    unsigned ids[256], count = 256;
    CHECK(service_conversation_frame(&input.conversation, encode, NULL, ids, &count));
    const unsigned expected[] = {1,17,'s',18,3,'a','\n','\n','b',4,'c',2,3,'d',4};
    CHECK(count == sizeof(expected) / sizeof(*expected) && !memcmp(ids, expected, sizeof(expected)));
    count = 2;
    ids[0] = 777;
    CHECK(!service_conversation_frame(&input.conversation, encode, NULL, ids, &count));
    CHECK(ids[0] == 777 && count == 2);
    tj_free(&input.document);
    fixture f = {0};
    service_session *s = calloc(1, sizeof(*s));
    CHECK(s);
    service_generator g = {.context = &f, .next = next, .reset = reset, .destroy = destroy,
        .materialize = materialize, .chat_frame = frame, .chat_reset = reset_checked, .piece = piece};
    CHECK(service_init(s, g));
    char id[65], old[65];
    service_chat_event e;
    for (unsigned i = 0; i < 300; i++) {
        submit(s, id, request);
        e = terminal(s, id);
        CHECK(e.type == 3 && e.generated == 2 && e.prompt == 5 && !strcmp(e.reason, "eos"));
        CHECK(s->requests == 0);
        CHECK(service_openai_parse(request, strlen(request), 0, &input) == 200);
        uint64_t created;
        CHECK(service_chat_submit(s, &input, old, &created) == 429);
        tj_free(&input.document);
        service_chat_release(s, id);
        CHECK(!s->chat);
    }
    f.reset_fail = 1;
    submit(s, id, request);
    CHECK(terminal(s, id).type == 4);
    service_chat_release(s, id);
    f.reset_fail = 0;
    char huge[2048];
    snprintf(huge, sizeof(huge), "{\"model\":\"ministral-3-3b\",\"messages\":[{\"role\":\"user\",\"content\":\"%0255d\"}]}", 0);
    unsigned before = f.resets;
    submit(s, id, huge);
    e = terminal(s, id);
    CHECK(e.type == 4 && e.status == 400 && f.resets == before);
    service_chat_release(s, id);
    before = f.resets;
    atomic_store(&f.block, 1);
    atomic_store(&f.entered, 0);
    submit(s, id, request);
    for (unsigned i = 0; i < 1000 && !atomic_load(&f.entered); i++) {
        pause_ms();
    }
    CHECK(atomic_load(&f.entered));
    strcpy(old, id);
    service_chat_release(s, id);
    atomic_store(&f.block, 0);
    for (unsigned i = 0; i < 1000; i++) {
        pthread_mutex_lock(&s->lock);
        int idle = !s->chat;
        pthread_mutex_unlock(&s->lock);
        if (idle) {
            break;
        }
        pause_ms();
    }
    CHECK(f.resets == before); /* abandoned preparation must not reset KV */
    submit(s, id, request);
    service_disconnect_request(s, old);
    service_chat_release(s, old); /* late release must not cancel current job */
    CHECK(terminal(s, id).type == 3);
    service_chat_release(s, id);
    /* Explicit budget overflow is rejected after framing but before reset. */
    snprintf(huge, sizeof(huge), "%.*s,\"max_tokens\":256}", (int)strlen(request) - 1, request);
    before = f.resets;
    submit(s, id, huge);
    e = terminal(s, id);
    CHECK(e.type == 4 && e.status == 400 && f.resets == before);
    service_chat_release(s, id);
    f.many = 1;
    submit(s, id, request);
    for (unsigned i = 0; i < 1000; i++) {
        pthread_mutex_lock(&s->lock);
        int done = !s->job;
        pthread_mutex_unlock(&s->lock);
        if (done) {
            break;
        }
        pause_ms();
    }
    e = terminal(s, id);
    CHECK(e.type == 4 && !strcmp(e.reason, "event_queue_overflow"));
    service_chat_release(s, id);
    f.large = 1;
    submit(s, id, request);
    CHECK(terminal(s, id).type == 4); /* retained 4096-byte result bound */
    service_chat_release(s, id);
    service_destroy(s);
    free(s);
    puts("OpenAI parser/conversation/reclaimable worker tests PASS");
    return 0;
}
