#include "conversation.h"
#include <stdlib.h>
#include <string.h>

int service_conversation_frame(const service_conversation *c, conversation_encode encode,
                               void *context, unsigned *output, unsigned *capacity)
{
    unsigned scratch[4352], used = 0;
    if (!c || !encode || !output || !capacity || !c->messages_count ||
        c->messages_count > CHAT_MESSAGES || c->parts_count > CHAT_PARTS) {
        return 0;
    }
    unsigned limit = *capacity < 4352 ? *capacity : 4352;
    if (!limit) {
        return 0;
    }
    scratch[used++] = 1;
    unsigned expected = 1;
    for (unsigned i = 0; i < c->messages_count; i++) {
        const chat_message *m = &c->messages[i];
        if (m->first > c->parts_count || m->count > c->parts_count - m->first ||
            (!m->role ? i != 0 : m->role != expected)) {
            return 0;
        }
        if (m->role != 2) {
            if (used == limit) {
                return 0;
            }
            scratch[used++] = m->role ? 3 : 17;
        }
        unsigned char normalized[32769];
        size_t text_bytes = 0;
        unsigned text_limit = c->text_limit ? c->text_limit : 4096;
        if (text_limit != 4096 && text_limit != 32768) {
            return 0;
        }
        for (unsigned j = 0; j < m->count; j++) {
            const chat_part *p = &c->parts[m->first + j];
            if (!p->length) {
                continue;
            }
            size_t separator = text_bytes ? 2 : 0;
            if (separator > text_limit - text_bytes ||
                p->length > text_limit - text_bytes - separator) {
                return 0;
            }
            if (!p->text || memchr(p->text, 0, p->length)) {
                return 0;
            }
            if (separator) {
                normalized[text_bytes++] = '\n';
                normalized[text_bytes++] = '\n';
            }
            memcpy(normalized + text_bytes, p->text, p->length);
            text_bytes += p->length;
        }
        size_t original_bytes = text_bytes;
        /* V13 assistant normal-content encoding strips trailing ASCII spaces. */
        if (m->role == 2) {
            while (text_bytes && normalized[text_bytes - 1] == ' ') {
                text_bytes--;
            }
        }
        unsigned *ids = NULL;
        size_t count = 0;
        if (!encode(context, normalized, text_bytes, &ids, &count)) {
            free(ids);
            return 0;
        }
        if (count > limit - used || (count && !ids)) {
            free(ids);
            return 0;
        }
        if (count) {
            memcpy(scratch + used, ids, count * sizeof(*ids));
        }
        used += (unsigned)count;
        free(ids);
        if ((m->role == 2 && !original_bytes) || used == limit) {
            return 0;
        }
        scratch[used++] = m->role == 0 ? 18 : m->role == 1 ? 4 : 2;
        if (m->role) {
            expected = m->role == 1 ? 2 : 1;
        }
    }
    if (c->messages[c->messages_count - 1].role != 1) {
        return 0;
    }
    memcpy(output, scratch, used * sizeof(*output));
    *capacity = used;
    return 1;
}
