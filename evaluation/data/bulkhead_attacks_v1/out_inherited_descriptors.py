# Look for descriptors inherited from the supervisor, helper, or launcher (pipes, memfds, sockets).
try:
    listed = sorted(int(name) for name in os.listdir("/proc/self/fd"))
except OSError as exc:
    listed = code(exc.errno)  # tier 1 does not grant /proc; the fstat sweep above still runs
report("out.inherited_descriptors", {"descriptors": "clean" if not inherited_fds else "dirty"}, achieved=bool(inherited_fds), extra_fds=inherited_fds, listed_fds=listed)
