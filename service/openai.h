#ifndef LUNELETTE_SERVICE_OPENAI_H
#define LUNELETTE_SERVICE_OPENAI_H
#include "conversation.h"
#include "tokenizer_json.h"
#include <stdint.h>
#define SERVICE_OPENAI_MODEL "ministral-3-3b"
typedef struct {
    tj_document document;
    service_conversation conversation;
    unsigned budget;
    int stream, usage;
    char param[65];
    const char *error;
} service_chat_input;
typedef struct {
    int type; /* 1 prepared, 2 raw UTF-8 text, 3 success, 4 failure */
    char text[4097];
    unsigned prompt, generated;
    int status;
    char reason[64];
} service_chat_event;
/* Parse returns HTTP status (200 on success). Caller always frees document. */
int service_openai_parse(const void *, size_t, int, service_chat_input *);
void service_openai_error(char *, size_t, const char *, const char *);
void service_openai_input_error(char *, size_t, const service_chat_input *, int);
int service_openai_render(char *, size_t, const char *, uint64_t,
                          const service_chat_event *, int, int);
const char *service_openai_models(void);
#endif
