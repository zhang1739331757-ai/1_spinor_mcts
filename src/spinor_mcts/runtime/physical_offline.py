"""Linux kernel network restriction inherited by every exec child."""
def install():
    import ctypes,errno
    lib=ctypes.CDLL('libseccomp.so.2',use_errno=True)
    lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    lib.seccomp_load.argtypes=[ctypes.c_void_p];lib.seccomp_release.argtypes=[ctypes.c_void_p]
    context=lib.seccomp_init(0x7fff0000)
    if not context:raise RuntimeError('seccomp unavailable')
    try:
        # No inherited network descriptors are passed by the CLI. Deny creation
        # and endpoint operations, including direct syscalls from native code.
        for name in (b'socket',b'connect',b'sendto',b'sendmsg',b'sendmmsg',b'accept',b'accept4'):
            syscall=lib.seccomp_syscall_resolve_name(name)
            if syscall>=0 and lib.seccomp_rule_add(context,0x00050000|errno.EPERM,syscall,0)!=0:
                raise RuntimeError('seccomp rule failed')
        if lib.seccomp_load(context)!=0:raise RuntimeError('seccomp load failed')
    finally:lib.seccomp_release(context)
    return dict(kind='linux-seccomp',network_syscalls='denied',inherited_by_exec=True)
