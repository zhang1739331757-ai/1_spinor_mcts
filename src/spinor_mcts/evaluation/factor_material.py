"""Bounded same-service facts admitted only by independent row replay.

No enclosing metric, method completion, domain witness or runtime authority is
cached. Complete source records and complete proof rows are compared, so a
digest collision cannot admit different mathematical material.
"""
from collections import OrderedDict
import hashlib,json


def encode(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


class VerifiedFactorMaterial:
    def __init__(self,maximum_bytes=64*1024*1024):
        if type(maximum_bytes) is not int or maximum_bytes<0:raise ValueError('finite material cache size required')
        self.maximum_bytes=maximum_bytes;self.bytes=0;self.rows=OrderedDict();self.hits=0;self.misses=0

    def get(self,source,row=None):
        wire=encode(source.record);key=hashlib.sha256(wire.encode()).hexdigest();entry=self.rows.get(key)
        if entry is None or entry[0]!=wire or row is not None and entry[1]!=encode(row):
            self.misses+=1;return None
        self.rows.move_to_end(key);self.hits+=1
        return json.loads(entry[1])

    def _admit_independently_replayed(self,source,row):
        wire,body=encode(source.record),encode(row);size=len(wire.encode())+len(body.encode())
        if size>self.maximum_bytes:return
        key=hashlib.sha256(wire.encode()).hexdigest()
        if key in self.rows:self.bytes-=self.rows.pop(key)[2]
        while self.rows and self.bytes+size>self.maximum_bytes:self.bytes-=self.rows.popitem(last=False)[1][2]
        self.rows[key]=(wire,body,size);self.bytes+=size

    def clear(self):
        self.rows.clear();self.bytes=0

    def observation(self):
        return dict(entries=len(self.rows),bytes=self.bytes,hits=self.hits,misses=self.misses,
            scope='independently replayed exact local factor rows only;not enclosing metric/domain/completion/authority')
