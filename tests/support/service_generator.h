/* Test generator: fixed raw pieces split every byte of A€😀Z, then EOS.
 * materialized prefix is checked byte-for-byte on every append. */
#ifndef SERVICE_NATIVE
typedef struct {
    unsigned prefix[256], length, position, delay_ms, emitted;
    int has_pending;
} fixture_generator;
static int fixture_materialize(void *context, const unsigned *tokens, unsigned length)
{
    fixture_generator *f = context;
    if (length < f->length || memcmp(f->prefix, tokens, f->length * sizeof(*tokens))) {
        return 0;
    }
    unsigned appended = f->length;
    if (f->has_pending) {
        if (length <= appended || tokens[appended] != f->emitted ||
            (f->emitted != 256 && length != appended + 1)) {
            return 0;
        }
        appended++;
    }
    for (unsigned i = appended; i < length; i++) {
        if (tokens[i] > 255) {
            return 0;
        }
    }
    memcpy(f->prefix, tokens, length * sizeof(*tokens));
    f->length = length;
    f->has_pending = 0;
    return 1;
}
static int fixture_next(void *context)
{
    fixture_generator *f = context;
    static const unsigned row[] = {'A', 0xe2, 0x82, 0xac, 0xf0, 0x9f, 0x98, 0x80, 'Z', 256};
    struct timespec delay = {0, (long)f->delay_ms * 1000000};
    if (f->delay_ms == 1000) {
        delay.tv_sec = 1;
        delay.tv_nsec = 0;
    }
    while (nanosleep(&delay, &delay) && errno == EINTR) {}
    if (f->has_pending) {
        return -1;
    }
    f->emitted = row[f->position++ % (sizeof(row) / sizeof(row[0]))];
    f->has_pending = 1;
    return (int)f->emitted;
}
static void fixture_reset(void *context)
{
    fixture_generator *f = context;
    f->length = f->position = 0;
    f->has_pending = 0;
}
#ifndef SERVICE_GENERATOR_LEGACY
static int fixture_encode(void *context, const unsigned char *text, size_t length,
                          unsigned **ids, size_t *count)
{
    (void)context;
    *ids = malloc((length ? length : 1) * sizeof(**ids));
    if (!*ids) {
        return 0;
    }
    for (size_t i = 0; i < length; i++) {
        (*ids)[i] = text[i];
    }
    *count = length;
    return 1;
}
static int fixture_chat_frame(void *context, const service_conversation *c,
                              unsigned *ids, unsigned *count)
{
    return service_conversation_frame(c, fixture_encode, context, ids, count);
}
static int fixture_chat_reset(void *context)
{
    fixture_reset(context);
    return 1;
}
#endif
static void fixture_destroy(void *context)
{
    (void)context;
}
#endif
