/* Test-only syscall injection; include before the selected transport source. */
static int interrupt_read, interrupt_write, fail_pipe;
static unsigned fcntl_calls, fail_fcntl_at;
static int owned_pipe[2];
static ssize_t injected_read(int fd, void *buffer, size_t size)
{
    if (interrupt_read) {
        interrupt_read = 0;
        errno = EINTR;
        return -1;
    }
    return read(fd, buffer, size);
}
static ssize_t injected_write(int fd, const void *buffer, size_t size)
{
    if (interrupt_write) {
        interrupt_write = 0;
        errno = EINTR;
        return -1;
    }
    return write(fd, buffer, size);
}
static int injected_pipe(int descriptors[2])
{
    if (fail_pipe) {
        errno = EMFILE;
        return -1;
    }
    int result = pipe(descriptors);
    if (!result) {
        owned_pipe[0] = descriptors[0];
        owned_pipe[1] = descriptors[1];
    }
    return result;
}
static int injected_fcntl(int fd, int command, ...)
{
    if (++fcntl_calls == fail_fcntl_at) {
        errno = EIO;
        return -1;
    }
    int argument = 0;
    if (command == F_SETFD || command == F_SETFL) {
        va_list args;
        va_start(args, command);
        argument = va_arg(args, int);
        va_end(args);
    }
    return fcntl(fd, command, argument);
}

static unsigned poll_calls;
static int injected_poll(struct pollfd *fds, nfds_t count, int timeout)
{
    (void)fds;
    (void)count;
    (void)timeout;
    errno = ++poll_calls == 1 ? EINTR : EINVAL;
    return -1;
}
