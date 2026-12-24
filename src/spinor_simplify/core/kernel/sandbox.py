"""Per-attempt Landlock read/write isolation and Unix-only socket creation.

The restrictions survive fork/exec. They do not establish confinement of an
unrelated systemd service; Native's own child admission must remain enabled.
Config keys: read_paths, write_paths, deny_probes, deny_write_probes (optional),
receipt, cwd, command, env. All paths must already exist except the receipt.
"""
from pathlib import Path
import ctypes
import errno
import json
import os
import platform
import socket
import sys


class Ruleset(ctypes.Structure):
    _fields_ = [('handled_access_fs', ctypes.c_uint64)]


class Rule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]


def unix_only(libc):
    class Filter(ctypes.Structure):
        _fields_ = [('code', ctypes.c_ushort), ('jt', ctypes.c_ubyte),
                    ('jf', ctypes.c_ubyte), ('k', ctypes.c_uint)]
    class Program(ctypes.Structure):
        _fields_ = [('len', ctypes.c_ushort), ('filter', ctypes.POINTER(Filter))]
    instructions = [
        (0x20, 0, 0, 4), (0x15, 1, 0, 0xc000003e),
        (0x06, 0, 0, 0x80000000), (0x20, 0, 0, 0),
        (0x45, 0, 1, 0x40000000), (0x06, 0, 0, 0x00050000 | errno.EPERM),
        (0x15, 2, 0, 41), (0x15, 1, 0, 53), (0x06, 0, 0, 0x7fff0000),
        (0x20, 0, 0, 16), (0x15, 1, 0, socket.AF_UNIX),
        (0x06, 0, 0, 0x00050000 | errno.EPERM), (0x06, 0, 0, 0x7fff0000),
    ]
    array = (Filter * len(instructions))(*(Filter(*r) for r in instructions))
    program = Program(len(instructions), array)
    if libc.prctl(22, 2, ctypes.byref(program)):
        raise OSError(ctypes.get_errno(), 'seccomp Unix-only socket filter')


def main():
    if platform.machine() != 'x86_64':
        raise RuntimeError('registered x86_64 syscall ABI required')
    config = json.loads(Path(sys.argv[1]).read_text())
    required = {'read_paths', 'write_paths', 'deny_probes', 'receipt', 'cwd', 'command', 'env'}
    if not required <= set(config):
        raise ValueError('missing sandbox configuration keys')
    read_paths = sorted({str(Path(p).resolve(strict=True)) for p in config['read_paths']})
    write_paths = sorted({str(Path(p).resolve(strict=True)) for p in config['write_paths']})
    if not write_paths or '/' in read_paths or '/' in write_paths:
        raise ValueError('explicit non-root allowlists required')
    # Resolve before restriction, so a nonexistent negative fixture cannot pass.
    deny_reads = [str(Path(p).resolve(strict=True)) for p in config['deny_probes']]
    deny_writes = [str(Path(p).resolve(strict=True)) for p in config.get('deny_write_probes', [])]
    receipt = Path(config['receipt']).absolute()
    if receipt.exists():
        raise ValueError('sandbox receipt must be fresh')
    if not any(receipt.is_relative_to(Path(p)) for p in write_paths if Path(p).is_dir()):
        raise ValueError('receipt must be inside the writable attempt output')
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3:
        raise RuntimeError('Landlock ABI >= 3 required for truncate restriction')
    # Include EXECUTE, all ordinary read/write/create/remove rights, REFER and
    # TRUNCATE. Device ioctls are also handled when the kernel exposes that bit.
    handled = (1 << 15) - 1
    if abi >= 5:
        handled |= 1 << 15
    attr = Ruleset(handled)
    fd = libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'create filesystem ruleset')
    read = (1 << 0) | (1 << 2) | (1 << 3)
    write = handled & ~read
    permissions = {}
    for p in read_paths:
        permissions[p] = permissions.get(p, 0) | read
    for p in write_paths:
        permissions[p] = permissions.get(p, 0) | read | write
    try:
        for name, access in permissions.items():
            p = Path(name)
            if not p.is_dir():
                access &= (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14) | (1 << 15)
            parent = os.open(p, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = Rule(access, parent)
                if libc.syscall(445, fd, 1, ctypes.byref(rule), 0):
                    raise OSError(ctypes.get_errno(), 'add path rule: ' + name)
            finally:
                os.close(parent)
        if libc.prctl(38, 1, 0, 0, 0) or libc.syscall(446, fd, 0):
            raise OSError(ctypes.get_errno(), 'restrict self')
    finally:
        os.close(fd)
    unix_only(libc)
    probes = []
    for name in deny_reads:
        try:
            with open(name, 'rb') as f:
                f.read(1)
        except PermissionError:
            probes.append({'path': name, 'operation': 'read', 'denied': True})
        else:
            raise RuntimeError('protected source/reference readable: ' + name)
    for name in deny_writes:
        try:
            candidate = os.open(name, os.O_WRONLY | os.O_CLOEXEC)
        except PermissionError:
            probes.append({'path': name, 'operation': 'write-open-no-truncate', 'denied': True})
        else:
            os.close(candidate)
            raise RuntimeError('protected file writable: ' + name)
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            s = socket.socket(family, socket.SOCK_STREAM)
        except PermissionError:
            probes.append({'socket_family': int(family), 'denied': True})
        else:
            s.close()
            raise RuntimeError('non-Unix socket creation allowed')
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
        pass
    receipt.write_text(json.dumps({
        'schema': 'paper-forward-attempt-read-write-network-sandbox-v1',
        'landlock_abi': abi, 'handled_access_fs': handled,
        'read_paths': read_paths, 'write_paths': write_paths,
        'negative_probes': probes, 'unix_socket_creation_allowed': True,
        'ordinary_fork_exec_descendants_inherit': True,
        'unrelated_systemd_service_inheritance_claimed': False,
        'inherited_fds_above_stderr_closed_before_exec': True,
        'native_internal_supervision_required': True,
    }, indent=2) + '\n')
    os.chdir(config['cwd'])
    # Do not pass a previously opened reference file/socket through exec.
    for name in os.listdir('/proc/self/fd'):
        if name.isdigit() and int(name) > 2:
            try:
                os.close(int(name))
            except OSError as e:
                if e.errno != errno.EBADF:
                    raise
    os.execvpe(config['command'][0], config['command'], config['env'])


if __name__ == '__main__':
    main()
