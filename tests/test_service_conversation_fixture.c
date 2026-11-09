/* Optional supplied-tokenizer probe: CPU only, JSON request on stdin, IDs on stdout. */
#include "openai.h"
#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
static int encode(void *context, const unsigned char *text, size_t length,
                  unsigned **ids, size_t *count)
{
    char error[512];
    if (!lunelette_tokenizer_encode_with_limit(context, text, length, 32768,
                                               ids, count, error, sizeof(error))) {
        fprintf(stderr, "%s\n", error);
        return 0;
    }
    return 1;
}
int main(int argc, char **argv)
{
    if (argc != 2) {
        return 2;
    }
    char error[512];
    lunelette_tokenizer *tokenizer = NULL;
    if (!lunelette_tokenizer_open(argv[1], &tokenizer, error, sizeof(error))) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    unsigned char *body = malloc(262145);
    if (!body) {
        lunelette_tokenizer_close(tokenizer);
        return 1;
    }
    size_t length = fread(body, 1, 262145, stdin);
    service_chat_input input;
    unsigned ids[4352], count = 4352;
    int status = service_openai_parse(body, length, 1, &input);
    int ok = !ferror(stdin) && status == 200 && service_conversation_frame(&input.conversation, encode, tokenizer, ids, &count);
    if (ok) {
        putchar('[');
        for (unsigned i = 0; i < count; i++) {
            printf("%s%u", i ? "," : "", ids[i]);
        }
        puts("]");
    }
    tj_free(&input.document);
    lunelette_tokenizer_close(tokenizer);
    free(body);
    return ok ? 0 : 1;
}
