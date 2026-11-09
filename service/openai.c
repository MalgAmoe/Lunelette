#include "openai.h"
#include <stdio.h>
#include <string.h>

static int equal(const tj_node *n, const char *s)
{
    return n->length == strlen(s) && !memcmp(n->text, s, n->length);
}

static int fields(service_chat_input *r, unsigned object, const char *allowed)
{
    const tj_document *d = &r->document;
    if (!object || d->nodes[object].kind != '{') {
        return 0;
    }
    for (unsigned k = d->nodes[object].child; k; k = d->nodes[d->nodes[k].next].next) {
        const char *p = allowed;
        int found = 0;
        while (*p) {
            const char *end = strchr(p, '|');
            size_t length = end ? (size_t)(end - p) : strlen(p);
            if (d->nodes[k].length == length && !memcmp(d->nodes[k].text, p, length)) {
                found = 1;
            }
            p += length;
            if (*p) {
                p++;
            }
        }
        if (!found) {
            r->error = "Unsupported parameter";
            size_t n = 0;
            while (n < d->nodes[k].length) {
                size_t width;
                unsigned cp;
                if (!tj_utf8(d->nodes[k].text + n, d->nodes[k].length - n, &width, &cp) ||
                    !cp || width > sizeof(r->param) - 1 - n) {
                    break;
                }
                n += width;
            }
            memcpy(r->param, d->nodes[k].text, n);
            r->param[n] = 0;
            return 0;
        }
    }
    return 1;
}

/* Exact neutral 0/1 validation: no strtod underflow or rounded-to-one settings.
 * The JSON reader already checked grammar; bounded exponents cannot overflow. */
static int numeric(const tj_document *d, unsigned n, unsigned expected)
{
    if (!n || d->nodes[n].kind == 'n') {
        return 1;
    }
    if (d->nodes[n].kind != '0' || d->nodes[n].length > 64) {
        return 0;
    }
    const unsigned char *text = d->nodes[n].text;
    size_t length = d->nodes[n].length, i = 0;
    int negative = text[0] == '-';
    if (negative) {
        i++;
    }
    int fractional = 0, after_dot = 0, trailing = 0, significant = 0;
    for (; i < length && text[i] != 'e' && text[i] != 'E'; i++) {
        if (text[i] == '.') {
            after_dot = 1;
        } else {
            fractional += after_dot;
            if (text[i] != '0') {
                if (significant || text[i] != '1') {
                    significant = 2;
                } else {
                    significant = 1;
                }
                trailing = 0;
            } else if (significant) {
                trailing++;
            }
        }
    }
    int exponent = 0, sign = 1;
    if (i < length) {
        i++;
        if (text[i] == '-' || text[i] == '+') {
            sign = text[i++] == '-' ? -1 : 1;
        }
        for (; i < length; i++) {
            if (exponent < 1000) {
                exponent = exponent * 10 + text[i] - '0';
            }
        }
    }
    return expected == 0 ? significant == 0 :
        !negative && significant == 1 && trailing - fractional + sign * exponent == 0;
}

static int part(service_chat_input *r, unsigned node)
{
    tj_node *n = &r->document.nodes[node];
    if (!node || n->kind != '"' || memchr(n->text, 0, n->length) ||
        r->conversation.parts_count == CHAT_PARTS) {
        return 0;
    }
    chat_part *p = &r->conversation.parts[r->conversation.parts_count++];
    p->text = n->text;
    p->length = n->length;
    return 1;
}

int service_openai_parse(const void *body, size_t length, int extended, service_chat_input *r)
{
    memset(r, 0, sizeof(*r));
    r->error = "Invalid request schema";
    r->conversation.text_limit = extended ? 32768 : 4096;
    tj_document *d = &r->document;
    if (!tj_read_memory_limits(body, length, d, extended ? 262144 : 8192,
                              extended ? 32768 : 4096, 4096, 8)) {
        return 400;
    }
    if (!fields(r, 1, "model|messages|stream|stream_options|max_tokens|max_completion_tokens|temperature|top_p|n|presence_penalty|frequency_penalty|response_format")) {
        return 400;
    }
    unsigned model = tj_field(d, 1, "model");
    if (!model || d->nodes[model].kind != '"') {
        return 400;
    }
    if (!equal(&d->nodes[model], SERVICE_OPENAI_MODEL)) {
        r->error = "Unknown model";
        strcpy(r->param, "model");
        return 404;
    }
    const char *names[] = {"temperature", "top_p", "n", "presence_penalty", "frequency_penalty"};
    const unsigned values[] = {0, 1, 1, 0, 0};
    for (unsigned i = 0; i < 5; i++) {
        if (!numeric(d, tj_field(d, 1, names[i]), values[i])) {
            r->error = "Only greedy neutral generation settings are supported";
            strcpy(r->param, names[i]);
            return 400;
        }
    }
    unsigned n = tj_field(d, 1, "stream");
    if (n && d->nodes[n].kind != 'n') {
        if (d->nodes[n].kind != 't' && d->nodes[n].kind != 'f') {
            return 400;
        }
        r->stream = d->nodes[n].kind == 't';
    }
    n = tj_field(d, 1, "stream_options");
    if (n && d->nodes[n].kind != 'n') {
        if (!r->stream || !fields(r, n, "include_usage")) {
            return 400;
        }
        unsigned u = tj_field(d, n, "include_usage");
        if (u && d->nodes[u].kind != 't' && d->nodes[u].kind != 'f') {
            return 400;
        }
        r->usage = u && d->nodes[u].kind == 't';
    }
    n = tj_field(d, 1, "response_format");
    if (n && d->nodes[n].kind != 'n') {
        unsigned type = tj_field(d, n, "type");
        if (!fields(r, n, "type") || !type || d->nodes[type].kind != '"' ||
            !equal(&d->nodes[type], "text")) {
            return 400;
        }
    }
    unsigned a = tj_field(d, 1, "max_tokens"), b = tj_field(d, 1, "max_completion_tokens");
    if ((a && b) || ((a || b) && (!tj_integer(d, a ? a : b, &r->budget) ||
        !r->budget || r->budget > 256))) {
        strcpy(r->param, a ? "max_tokens" : "max_completion_tokens");
        return 400;
    }
    unsigned messages = tj_field(d, 1, "messages");
    if (!messages || d->nodes[messages].kind != '[') {
        return 400;
    }
    unsigned expected = 1;
    for (unsigned m = d->nodes[messages].child; m; m = d->nodes[m].next) {
        service_conversation *c = &r->conversation;
        if (c->messages_count == CHAT_MESSAGES || !fields(r, m, "role|content")) {
            return 400;
        }
        unsigned role = tj_field(d, m, "role"), content = tj_field(d, m, "content");
        if (!role || d->nodes[role].kind != '"' || !content) {
            return 400;
        }
        unsigned value = equal(&d->nodes[role], "system") ? 0 :
            equal(&d->nodes[role], "user") ? 1 : equal(&d->nodes[role], "assistant") ? 2 : 3;
        if (value == 3 || (!value ? c->messages_count != 0 : value != expected)) {
            return 400;
        }
        chat_message *out = &c->messages[c->messages_count++];
        out->role = value;
        out->first = c->parts_count;
        if (d->nodes[content].kind == '"') {
            if (!part(r, content)) {
                return 400;
            }
        } else if (d->nodes[content].kind == '[') {
            for (unsigned p = d->nodes[content].child; p; p = d->nodes[p].next) {
                unsigned type = tj_field(d, p, "type");
                if (!fields(r, p, "type|text") || !type || d->nodes[type].kind != '"' ||
                    !equal(&d->nodes[type], "text") || !part(r, tj_field(d, p, "text"))) {
                    return 400;
                }
            }
        } else {
            return 400;
        }
        out->count = c->parts_count - out->first;
        size_t bytes = 0;
        for (unsigned p = out->first; p < c->parts_count; p++) {
            bytes += c->parts[p].length;
        }
        if (value == 2 && !bytes) {
            return 400;
        }
        if (value) {
            expected = value == 1 ? 2 : 1;
        }
    }
    return r->conversation.messages_count && expected == 2 ? 200 : 400;
}

static int quote(const char *text, char *out, size_t capacity)
{
    size_t used = 0;
    for (; *text; text++) {
        unsigned c = (unsigned char)*text;
        size_t need = c < 32 || c == '"' || c == '\\' ? 6 : 1;
        if (need >= capacity - used) {
            return 0;
        }
        if (need == 6) {
            snprintf(out + used, capacity - used, "\\u%04x", c);
        } else {
            out[used] = (char)c;
        }
        used += need;
    }
    out[used] = 0;
    return 1;
}

void service_openai_error(char *out, size_t capacity, const char *message, const char *code)
{
    /* Both inputs are internal constants, never request text. */
    const char *type = !strcmp(code, "busy") ? "rate_limit_error" :
        !strcmp(code, "execution_error") || !strcmp(code, "result_overflow") ? "server_error" :
        "invalid_request_error";
    snprintf(out, capacity, "{\"error\":{\"message\":\"%s\",\"type\":\"%s\",\"param\":null,\"code\":\"%s\"}}", message, type, code);
}

void service_openai_input_error(char *out, size_t capacity, const service_chat_input *r, int status)
{
    char escaped[65 * 6], param[65 * 6 + 3];
    quote(r->param, escaped, sizeof(escaped));
    if (*escaped) {
        snprintf(param, sizeof(param), "\"%s\"", escaped);
    } else {
        strcpy(param, "null");
    }
    snprintf(out, capacity, "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\","
             "\"param\":%s,\"code\":\"%s\"}}", r->error, param,
             status == 404 ? "model_not_found" : "invalid_request");
}

const char *service_openai_models(void)
{
    return "{\"object\":\"list\",\"data\":[{\"id\":\"" SERVICE_OPENAI_MODEL "\",\"object\":\"model\",\"created\":0,\"owned_by\":\"local\"}]}";
}

int service_openai_render(char *out, size_t capacity, const char *id, uint64_t created,
                          const service_chat_event *e, int stream, int usage)
{
    char text[4097 * 6], choices[26000], used[256];
    if (!quote(e->text, text, sizeof(text))) {
        return 0;
    }
    snprintf(used, sizeof(used), "{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u}",
             e->prompt, e->generated, e->prompt + e->generated);
    const char *finish = !strcmp(e->reason, "eos") ? "stop" : "length";
    if (!stream) {
        int n = snprintf(out, capacity,
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%llu,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
            "\"finish_reason\":\"%s\"}],\"usage\":%s}", id, (unsigned long long)created,
            SERVICE_OPENAI_MODEL, text, finish, used);
        return n >= 0 && (size_t)n < capacity;
    }
    if (e->type == 1) {
        strcpy(choices, "[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]");
    } else if (e->type == 2) {
        snprintf(choices, sizeof(choices), "[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]", text);
    } else if (e->type == 3) {
        snprintf(choices, sizeof(choices), "[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]", finish);
    } else {
        strcpy(choices, "[]");
    }
    int n = snprintf(out, capacity,
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%llu,"
        "\"model\":\"%s\",\"choices\":%s,\"usage\":%s}\n\n", id,
        (unsigned long long)created, SERVICE_OPENAI_MODEL, choices, usage ? used : "null");
    return n >= 0 && (size_t)n < capacity;
}
