"""Lossless content-addressed observations with verified same-run continuation."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

VERSION='search-observation-journal-v2'

class SearchJournal:
    def __init__(self,directory,*,resume=None):
        self.directory=Path(directory);self.started=time.monotonic();self.sequence=0
        self.previous_seconds=0.;self.costs=dict(serialization_seconds=0.,compression_seconds=0.,write_seconds=0.,payload_bytes=0,stored_bytes=0)
        if resume is None:
            self.directory.mkdir(exist_ok=False);(self.directory/'blobs').mkdir()
        else:
            self._restore(resume)

    def _restore(self, checkpoint):
        rows=self.read_events(self.directory)
        if len(rows)!=checkpoint['sequence']:raise ValueError('journal tail differs from committed checkpoint')
        if self.tail_digest(rows)!=checkpoint['tail']:raise ValueError('journal checkpoint binding')
        self.sequence=len(rows);self.previous_seconds=checkpoint['elapsed_seconds'];self.costs=dict(checkpoint['costs'])

    @staticmethod
    def tail_digest(rows):
        # Byte-identical to the old JSON-list digest, without retaining all rows.
        h=hashlib.sha256();h.update(b'[');separator=b''
        for row in rows:
            h.update(separator);h.update(json.dumps(row,sort_keys=True,separators=(',',':')).encode());separator=b','
        h.update(b']');return h.hexdigest()

    @staticmethod
    def iter_payloads(directory):
        directory=Path(directory);path=directory/'events.jsonl'
        if not path.exists():return
        with path.open('rb') as stream:
            for i,line in enumerate(stream):
                row=json.loads(line)
                if row['sequence']!=i:raise ValueError('journal sequence')
                name=row['payload_sha256']+'.json.gz'
                if row['payload']!='blobs/'+name:raise ValueError('journal payload path')
                raw=gzip.decompress((directory/'blobs'/name).read_bytes())
                if hashlib.sha256(raw).hexdigest()!=row['payload_sha256']:raise ValueError('journal payload corruption')
                if len(raw)!=row['payload_bytes']:raise ValueError('journal payload length')
                yield row,json.loads(raw)

    @classmethod
    def iter_events(cls,directory):
        for row,_ in cls.iter_payloads(directory):yield row

    @classmethod
    def read_events(cls,directory):
        return list(cls.iter_events(directory))

    @classmethod
    def verified_extension(cls,directory,checkpoint,expected):
        """Validate a trusted prefix plus a prefix of deterministic expected events."""
        path=Path(directory)/'events.jsonl'
        def signature():
            if not path.exists():return None
            stat=path.stat();return stat.st_size,stat.st_mtime_ns,stat.st_ino
        before=signature();count=0;extra=0;last=checkpoint['elapsed_seconds']
        h=hashlib.sha256();h.update(b'[')
        prefix=cls.tail_digest(()) if checkpoint['sequence']==0 else None
        for row,payload in cls.iter_payloads(directory):
            last=max(last,row['elapsed_seconds'])
            if count>=checkpoint['sequence']:
                if extra>=len(expected) or (row['kind'],payload)!=expected[extra]:raise ValueError('journal tail differs from committed intent')
                extra+=1
            if count:h.update(b',')
            h.update(json.dumps(row,sort_keys=True,separators=(',',':')).encode());count+=1
            if count==checkpoint['sequence']:
                copy=h.copy();copy.update(b']');prefix=copy.hexdigest()
        if count<checkpoint['sequence'] or prefix!=checkpoint['tail']:raise ValueError('journal committed prefix binding')
        if signature()!=before:raise ValueError('journal changed during recovery')
        h.update(b']')
        return dict(checkpoint,sequence=count,tail=h.hexdigest(),elapsed_seconds=last),extra

    def checkpoint(self):
        count=0
        def rows():
            nonlocal count
            for row in self.iter_events(self.directory):count+=1;yield row
        tail=self.tail_digest(rows())
        if count!=self.sequence:raise ValueError('journal changed during checkpoint')
        return dict(sequence=self.sequence,tail=tail,elapsed_seconds=self.previous_seconds+time.monotonic()-self.started,costs=dict(self.costs))

    def emit(self,kind,payload,*,scope='pipeline'):
        start=time.monotonic()
        raw=json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        digest=hashlib.sha256(raw).hexdigest();self.costs['serialization_seconds']+=time.monotonic()-start
        path=self.directory/'blobs'/(digest+'.json.gz')
        self.costs['payload_bytes']+=len(raw)
        if not path.exists():
            start=time.monotonic();compressed=gzip.compress(raw,mtime=0)
            self.costs['compression_seconds']+=time.monotonic()-start
            start=time.monotonic();temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as stream:stream.write(compressed);stream.flush();os.fsync(stream.fileno())
            temporary.replace(path);self.costs['stored_bytes']+=len(compressed)
            self.costs['write_seconds']+=time.monotonic()-start
        row=dict(schema=VERSION,sequence=self.sequence,scope=scope,kind=kind,
                 elapsed_seconds=self.previous_seconds+time.monotonic()-self.started,payload_sha256=digest,
                 payload_bytes=len(raw),payload='blobs/'+path.name)
        start=time.monotonic()
        with (self.directory/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n');stream.flush();os.fsync(stream.fileno())
        self.costs['write_seconds']+=time.monotonic()-start;self.sequence+=1

    def scoped(self,scope):return lambda kind,payload:self.emit(kind,payload,scope=scope)

    @classmethod
    def fork_torn_backup(cls,directory,destination,checkpoint,expected,*,verify_writer_stopped):
        """Preserve a stopped WAL and fork only a provable torn backup suffix.

        `expected` is derived from a trusted observed-result checkpoint, never
        from the damaged WAL. A fragment must include the complete payload hash
        and match a canonical row byte for byte. Earlier truncations, complete
        conflicting events, missing blobs and arbitrary corruption are refused.
        This does not recover tool execution or authorize a stale checkpoint.
        """
        import math
        import shutil
        started=time.monotonic()
        if verify_writer_stopped() is not True:raise ValueError('journal writer not verified stopped')
        source=Path(directory);target=Path(destination);index=source/'events.jsonl'
        if target.exists():raise ValueError('recovery destination already exists')
        before=index.stat();original_hash=hashlib.sha256();h=hashlib.sha256();h.update(b'[')
        count=0;extra=0;valid_bytes=0;last=checkpoint['elapsed_seconds']
        prefix=cls.tail_digest(()) if checkpoint['sequence']==0 else None
        fragment=None
        with index.open('rb') as stream:
            while True:
                line=stream.readline(1024*1024+1)
                if not line:break
                if len(line)>1024*1024:raise ValueError('oversized journal row')
                original_hash.update(line)
                if not line.endswith(b'\n'):
                    fragment=line;break
                row=json.loads(line)
                if row['sequence']!=count:raise ValueError('journal sequence')
                name=row['payload_sha256']+'.json.gz'
                if row['payload']!='blobs/'+name:raise ValueError('journal payload path')
                raw=gzip.decompress((source/'blobs'/name).read_bytes())
                if hashlib.sha256(raw).hexdigest()!=row['payload_sha256'] or len(raw)!=row['payload_bytes']:
                    raise ValueError('journal payload corruption')
                payload=json.loads(raw)
                if count>=checkpoint['sequence']:
                    if extra>=len(expected) or (row['kind'],payload)!=expected[extra]:
                        raise ValueError('journal tail differs from committed intent')
                    extra+=1
                if count:h.update(b',')
                h.update(json.dumps(row,sort_keys=True,separators=(',',':')).encode());count+=1
                if count==checkpoint['sequence']:
                    copy=h.copy();copy.update(b']');prefix=copy.hexdigest()
                valid_bytes+=len(line);last=max(last,row['elapsed_seconds'])
        if count<checkpoint['sequence'] or prefix!=checkpoint['tail']:
            raise ValueError('journal committed prefix binding')
        if fragment is None or extra>=len(expected):raise ValueError('no expected torn backup row')
        kind,payload=expected[extra]
        if kind!='backpropagation_completed':raise ValueError('only deterministic backup tears supported')
        # emit() sorts elapsed_seconds first. Parse only that number; all other
        # bytes, including scope/schema/sequence when present, must match below.
        lead=b'{"elapsed_seconds":'
        if not fragment.startswith(lead):raise ValueError('unprovable torn row')
        try:elapsed=json.loads(fragment[len(lead):].split(b',',1)[0])
        except (ValueError,UnicodeError):raise ValueError('unprovable torn elapsed time') from None
        if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<last:
            raise ValueError('invalid torn elapsed time')
        raw=json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        sha=hashlib.sha256(raw).hexdigest()
        # Scopes are observer metadata; permit only the two scopes emitted by
        # the runtime and its original unscoped diagnostic observer.
        matched=False
        for scope in ('search','pipeline'):
            row=dict(schema=VERSION,sequence=count,scope=scope,kind=kind,elapsed_seconds=elapsed,
                     payload_sha256=sha,payload_bytes=len(raw),payload='blobs/'+sha+'.json.gz')
            canonical=json.dumps(row,sort_keys=True,separators=(',',':')).encode()+b'\n'
            marker=('"payload_sha256":"'+sha+'",').encode()
            minimum=canonical.index(marker)+len(marker)
            if minimum<=len(fragment)<len(canonical) and canonical.startswith(fragment):matched=True
        if not matched:raise ValueError('unprovable torn backup row')
        # A durable payload must already exist: a missing/corrupt body is not a
        # torn index write and must not be quietly regenerated.
        blob=source/'blobs'/(sha+'.json.gz')
        if gzip.decompress(blob.read_bytes())!=raw:raise ValueError('torn backup payload corruption')
        after=index.stat()
        if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
            raise ValueError('journal changed during recovery')
        target.mkdir();(target/'blobs').mkdir()
        copied_hash=hashlib.sha256()
        with index.open('rb') as src,(target/'events.jsonl').open('xb') as dst:
            remaining=valid_bytes
            while remaining:
                chunk=src.read(min(remaining,1024*1024))
                if not chunk:raise ValueError('journal changed during recovery')
                dst.write(chunk);copied_hash.update(chunk);remaining-=len(chunk)
            copied_hash.update(src.read());dst.flush();os.fsync(dst.fileno())
        if copied_hash.hexdigest()!=original_hash.hexdigest():raise ValueError('journal changed during recovery')
        # Copy immutable bodies rather than hard-linking a mutable source path.
        copied_bytes=valid_bytes
        with (target/'events.jsonl').open('rb') as stream:
            for line in stream:
                row=json.loads(line);body=target/row['payload']
                if not body.exists():
                    shutil.copyfile(source/row['payload'],body)
                    with body.open('rb') as saved:os.fsync(saved.fileno())
                    copied_bytes+=body.stat().st_size
        torn_body=target/'blobs'/blob.name
        if not torn_body.exists():
            shutil.copyfile(blob,torn_body)
            with torn_body.open('rb') as saved:os.fsync(saved.fileno())
            copied_bytes+=torn_body.stat().st_size
        if gzip.decompress(torn_body.read_bytes())!=raw:
            raise ValueError('torn backup payload changed during recovery')
        # Revalidate copied bodies and the expected extension before publishing
        # a completion receipt. A failed fork is never a resumable journal.
        cls.verified_extension(target,checkpoint,expected)
        archive=target/'torn-tail.bin'
        with archive.open('xb') as stream:stream.write(fragment);stream.flush();os.fsync(stream.fileno())
        receipt=dict(schema='atomic-torn-backup-fork-v1',source=str(source.resolve()),
                     source_index_sha256=original_hash.hexdigest(),source_index_bytes=before.st_size,
                     committed_sequence=checkpoint['sequence'],committed_tail=checkpoint['tail'],
                     retained_sequence=count,verified_backup_events=extra,
                     torn_bytes=len(fragment),torn_sha256=hashlib.sha256(fragment).hexdigest(),
                     active_tail_wall_ns=None,active_tail_exact_work=None,
                     recovery_seconds=time.monotonic()-started,copied_bytes=copied_bytes+len(fragment),
                     original_preserved=True)
        with (target/'fork-receipt.json').open('x') as stream:
            json.dump(receipt,stream,sort_keys=True);stream.flush();os.fsync(stream.fileno())
        for folder in (target/'blobs',target):
            fd=os.open(folder,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
        return receipt
