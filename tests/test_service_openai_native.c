/* Optional supplied-tokenizer CPU stub: actual native adapter + existing worker.
 * Runtime symbols below are test implementations, never production inference. */
#define _POSIX_C_SOURCE 200809L
#include "support/native_runtime.h"
#include <time.h>
static void wait_ms(void)
{
    struct timespec delay = {0, 1000000};
    nanosleep(&delay, NULL);
}
int main(int argc, char **argv)
{
    CHECK(argc == 2);
    const char *strategies[] = {"resident-fp32", "compact-fp8-arithmetic", "compact-fp8-lookup"};
    const char body[] = "{\"model\":\"ministral-3-3b\",\"messages\":[{\"role\":\"system\",\"content\":\"Be brief\"},"
        "{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"hello  \"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"one\"},{\"type\":\"text\",\"text\":\"two\"}]}],"
        "\"max_completion_tokens\":3}";
    for (unsigned strategy = 0; strategy < 3; strategy++) {
        for (unsigned profile = 0; profile < 2; profile++) {
            char *args[] = {"stub-chat", "--model", argv[1], "--tokenizer", argv[1],
                "--strategy", (char *)strategies[strategy], "--prefill", "custom", "--port", "0",
                "--context", profile ? "4352" : "256", "--prefill-chunk", profile ? "128" : "256"};
            service_generator g;
            unsigned port;
            CHECK(service_native_open(15, args, &g, &port));
            CHECK(g.chat_frame && g.chat_reset);
            service_chat_input input;
            CHECK(service_openai_parse(body, strlen(body), (int)profile, &input) == 200);
            unsigned expected[4352], prompt = profile ? 4352 : 256;
            CHECK(g.chat_frame(g.context, &input.conversation, expected, &prompt));
            service_session *s = calloc(1, sizeof(*s));
            CHECK(s && service_init(s, g));
            char id[65];
            uint64_t created;
            CHECK(service_chat_submit(s, &input, id, &created) == 200);
            int done = 0;
            service_chat_event e;
            for (unsigned i = 0; i < 3000 && !done; i++) {
                if (service_chat_poll(s, id, &e)) {
                    CHECK(e.type != 4);
                    if (e.type == 3) {
                        CHECK(e.prompt == prompt && e.generated == 3 && !strcmp(e.reason, "budget"));
                        done = 1;
                    }
                }
                wait_ms();
            }
            CHECK(done);
            pthread_mutex_lock(&s->lock);
            CHECK(!s->job && s->logical == prompt + 3 && s->requests == 0);
            CHECK(!memcmp(s->tokens, expected, prompt * sizeof(*expected)));
            CHECK(s->chat->request.token_ids[0] == 22177);
            pthread_mutex_unlock(&s->lock);
            service_chat_release(s, id);
            service_destroy(s);
            free(s);
        }
    }
    puts("Native chat worker: all strategies and both profiles PASS (CPU stub, not inference)");
    return 0;
}
