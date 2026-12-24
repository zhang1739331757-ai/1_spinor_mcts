"""Complement read isolation with kernel write confinement for solver workers."""
import ctypes
import os
from pathlib import Path


def restrict_writes(paths):
    from .atomic_isolation import Ruleset,PathRule
    libc=ctypes.CDLL(None,use_errno=True);abi=libc.syscall(444,0,0,1)
    if abi<1:raise OSError(ctypes.get_errno(),'Landlock write isolation unavailable')
    write_file=1<<1
    mask=write_file|sum(1<<b for b in range(4,13))
    if abi>=2:mask|=1<<13
    if abi>=3:mask|=1<<14
    attr=Ruleset(mask);fd=libc.syscall(444,ctypes.byref(attr),ctypes.sizeof(attr),0)
    if fd<0:raise OSError(ctypes.get_errno(),'create write ruleset')
    allowed=[]
    try:
        for raw in paths:
            p=Path(raw).resolve();parent=os.open(p,os.O_PATH|os.O_CLOEXEC)
            try:
                rule=PathRule(mask if p.is_dir() else write_file|((1<<14) if abi>=3 else 0),parent)
                if libc.syscall(445,fd,1,ctypes.byref(rule),0):raise OSError(ctypes.get_errno(),'Landlock write rule')
            finally:os.close(parent)
            allowed.append(str(p))
        if libc.prctl(38,1,0,0,0):raise OSError(ctypes.get_errno(),'no_new_privs')
        if libc.syscall(446,fd,0):raise OSError(ctypes.get_errno(),'Landlock write confinement')
    finally:os.close(fd)
    return dict(kind='kernel-landlock-write-allowlist',abi=abi,paths=allowed)
