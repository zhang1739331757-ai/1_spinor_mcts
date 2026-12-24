"""Linux Landlock read allowlist for trusted offline solver workers.

Network isolation is supplied separately by a kernel network namespace.
This read policy does not claim to constrain every metadata syscall.
"""
import ctypes
import os
import platform
from pathlib import Path

READ_FILE=1<<2
READ_DIR=1<<3

class Ruleset(ctypes.Structure):_fields_=[('handled_access_fs',ctypes.c_uint64)]
class PathRule(ctypes.Structure):
    _pack_=1
    _fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int32)]

def restrict_reads(paths):
    if platform.machine() not in ('x86_64','aarch64'):raise RuntimeError('unverified Landlock syscall architecture')
    libc=ctypes.CDLL(None,use_errno=True)
    abi=libc.syscall(444,0,0,1)
    if abi<1:raise OSError(ctypes.get_errno(),'Landlock read isolation unavailable')
    attr=Ruleset(READ_FILE|READ_DIR);fd=libc.syscall(444,ctypes.byref(attr),ctypes.sizeof(attr),0)
    if fd<0:raise OSError(ctypes.get_errno(),'create Landlock ruleset')
    allowed=[]
    try:
        for raw in paths:
            p=Path(raw).resolve()
            if not p.exists():raise FileNotFoundError('required isolation path: '+str(p))
            parent=os.open(p,os.O_PATH|os.O_CLOEXEC)
            try:
                rule=PathRule(READ_FILE|(READ_DIR if p.is_dir() else 0),parent)
                if libc.syscall(445,fd,1,ctypes.byref(rule),0):raise OSError(ctypes.get_errno(),'Landlock add rule')
            finally:os.close(parent)
            allowed.append(str(p))
        if libc.prctl(38,1,0,0,0):raise OSError(ctypes.get_errno(),'no_new_privs')
        if libc.syscall(446,fd,0):raise OSError(ctypes.get_errno(),'Landlock restrict self')
    finally:os.close(fd)
    return dict(kind='kernel-landlock-read-allowlist',abi=abi,paths=allowed)
