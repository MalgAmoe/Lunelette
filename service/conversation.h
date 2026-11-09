#ifndef LUNELETTE_SERVICE_CONVERSATION_H
#define LUNELETTE_SERVICE_CONVERSATION_H
#include <stddef.h>
#define CHAT_MESSAGES 128
#define CHAT_PARTS 256
typedef struct {
    const unsigned char *text;
    size_t length;
} chat_part;
typedef struct {
    unsigned role, first, count; /* system=0,user=1,assistant=2 */
} chat_message;
typedef struct {
    chat_message messages[CHAT_MESSAGES];
    chat_part parts[CHAT_PARTS];
    unsigned messages_count, parts_count, text_limit;
} service_conversation;
/* Encoder allocates IDs, caller frees. Framing is transactional, bounded to 4352 IDs.
 * V13 normalizes nonempty text parts with two newlines before encoding;
 * special spellings remain ordinary text. */
typedef int (*conversation_encode)(void *, const unsigned char *, size_t, unsigned **, size_t *);
int service_conversation_frame(const service_conversation *, conversation_encode, void *,
                               unsigned *, unsigned *);
#endif
