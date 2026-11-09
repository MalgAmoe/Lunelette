/* Process-only teardown deadline regression; no model or GPU. */
#define _POSIX_C_SOURCE 200809L
#include "../service/session.h"
#include <time.h>
static void stalled_destroy(service_session *session)
{
    (void)session;
    struct timespec delay = {10, 0};
    nanosleep(&delay, NULL);
}
#define service_destroy stalled_destroy
#include "../service/diagnostic.c"
