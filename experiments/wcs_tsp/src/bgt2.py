"""BGT2 research reference model. Python 3.10+; no third-party dependencies.
Binary wire format BGT2/1 is intentionally incompatible with BGD1 and BGTD1.
"""
from __future__ import annotations
import base64
from collections import deque
from dataclasses import dataclass, field
import json
import math
import struct
from typing import Any

MAGIC = b'BGT2\x01'
MAX_NODES=100_000
MAX_EDGES=2_000_000
MAX_DEPTH=32
MAX_BYTES=64*1024*1024

class BGTError(ValueError):
    pass

@dataclass(frozen=True)
class Ref:
    scope: str
    vertex: str

@dataclass
class Vertex:
    id: str
    value: Any = None

@dataclass
class Edge:
    id: str
    src: str
    dst: str
    label: str = ''
    kind: str = 'flow'
    data: dict = field(default_factory=dict)


def width(degree: int) -> int:
    return max(1, (degree-1).bit_length()) if degree else 0


def add_slot(parent_key: int, slot: int, bits: int) -> int:
    if parent_key < 1 or bits < 1 or slot < 0 or slot >= (1 << bits):
        raise BGTError('invalid slot / parent / width')
    return (parent_key << bits) | slot


def prefix_parent(primaries: dict[tuple[str,int],str], comp: str, key: int):
    """Return (stable source ID, prefix key, appended bit width)."""
    if key < 2:
        raise BGTError('non-root address must be > 1')
    work = key >> 1
    shift = 1
    while work >= 1:
        candidate = primaries.get((comp,work))
        if candidate is not None:
            return candidate,work,shift
        work >>= 1
        shift += 1
    raise BGTError('address lacks a valid primary ancestor')


def json_value(value: Any, depth=0) -> dict:
    if depth > MAX_DEPTH: raise BGTError('graph nesting too deep')
    if isinstance(value, Graph):
        return {'type':'graph','data':value.key_document(depth+1)}
    if isinstance(value, Ref):
        return {'type':'ref','scope':value.scope,'vertex':value.vertex}
    if isinstance(value,bytes):
        return {'type':'bytes','data':base64.b64encode(value).decode('ascii')}
    try:
        out=json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',',':'))
        return {'type':'json','data':json.loads(out)}
    except (TypeError,ValueError) as exc: raise BGTError('unsupported JSON payload') from exc


def parse_value(v:dict, depth=0):
    if not isinstance(v,dict): raise BGTError('invalid typed payload')
    tag=v.get('type')
    if tag=='graph': return Graph.from_key_document(v['data'], depth+1)
    if tag=='ref': return Ref(v['scope'],v['vertex'])
    if tag=='bytes':
        try: return base64.b64decode(v['data'],validate=True)
        except Exception as exc: raise BGTError('invalid base64') from exc
    if tag=='json': return v['data']
    raise BGTError('unknown payload type')


class Graph:
    def __init__(self, scope='main', root=None, meta=None):
        if not isinstance(scope,str) or not scope: raise BGTError('scope required')
        self.scope=scope
        self.root=root
        self.meta=meta if meta is not None else {}
        self.vertices:dict[str,Vertex]={}
        self.edges:list[Edge]=[]

    def add_vertex(self, vid, value=None):
        if not isinstance(vid,str) or not vid or vid in self.vertices: raise BGTError('invalid/duplicate vertex id')
        self.vertices[vid]=Vertex(vid,value)
        if self.root is None: self.root=vid
        return self

    def add_edge(self, eid, src, dst, label='', kind='flow', data=None):
        if not isinstance(eid,str) or not eid or any(e.id==eid for e in self.edges): raise BGTError('invalid/duplicate edge ID')
        if src not in self.vertices or dst not in self.vertices: raise BGTError('edge endpoint missing')
        if not isinstance(label,str) or not isinstance(kind,str) or not kind: raise BGTError('invalid edge metadata')
        if data is None: data={}
        if not isinstance(data,dict): raise BGTError('edge data must be object')
        self.edges.append(Edge(eid,src,dst,label,kind,data))
        return self

    def remove_edge(self, eid):
        before=len(self.edges)
        self.edges=[e for e in self.edges if e.id != eid]
        if len(self.edges)==before: raise BGTError('edge not found')
        return self

    def remove_vertex(self, vid):
        if vid not in self.vertices: raise BGTError('vertex not found')
        del self.vertices[vid]
        self.edges=[e for e in self.edges if e.src!=vid and e.dst!=vid]
        if self.root==vid: self.root=next(iter(self.vertices),None)
        return self

    def value(self, vid, value):
        self.vertices[vid].value=value
        return self

    def _validate(self, depth=0):
        if depth>MAX_DEPTH: raise BGTError('graph nesting too deep')
        if len(self.vertices)>MAX_NODES or len(self.edges)>MAX_EDGES: raise BGTError('too many elements')
        if self.vertices and self.root not in self.vertices: raise BGTError('root missing')
        if not self.vertices and self.root is not None: raise BGTError('empty graph root invalid')
        if len({e.id for e in self.edges})!=len(self.edges): raise BGTError('duplicate edge ID')
        for e in self.edges:
            if e.src not in self.vertices or e.dst not in self.vertices: raise BGTError('invalid endpoint')
            if not isinstance(e.data,dict): raise BGTError('invalid edge data')
        for v in self.vertices.values(): json_value(v.value,depth)
        try: json.dumps(self.meta,allow_nan=False)
        except (TypeError,ValueError) as exc: raise BGTError('invalid metadata') from exc

    def key_document(self, depth=0) -> dict:
        self._validate(depth)
        adjacency={vid:[] for vid in self.vertices}
        for e in self.edges: adjacency[e.src].append(e)
        # Directed BFS spanning forest: requested root first; remaining roots in insertion order.
        seen=set(); components={}; primary:dict[str,tuple[str,int,Edge|None]]={}; selected=set()
        for root in ([self.root] if self.root else [])+list(self.vertices):
            if root in seen: continue
            seen.add(root); components[root]=root; primary[root]=(root,1,None)
            q=deque([root])
            while q:
                src=q.popleft()
                comp,pk,_=primary[src]
                bits=width(len(adjacency[src]))
                for slot,e in enumerate(adjacency[src]):
                    if e.dst not in seen:
                        seen.add(e.dst); selected.add(e.id)
                        primary[e.dst]=(comp,add_slot(pk,slot,bits),e)
                        components[e.dst]=comp
                        q.append(e.dst)
        keys={vid:[] for vid in self.vertices}
        for vid,(comp,pk,e) in primary.items():
            keys[vid].append({'component':comp,'key':str(pk),'edge':None if e is None else self._tag(e)})
        for src,out in adjacency.items():
            comp,pk,_=primary[src]; bits=width(len(out))
            for slot,e in enumerate(out):
                if e.id not in selected:
                    keys[e.dst].append({'component':comp,'key':str(add_slot(pk,slot,bits)),'edge':self._tag(e)})
        records=[{'id':vid,'value':json_value(v.value,depth),'keys':keys[vid]} for vid,v in self.vertices.items()]
        doc={'format':'BGT2-KEYS-1','scope':self.scope,'root':self.root,'meta':self.meta,'vertices':records}
        # Fundamental guarantee: keys are sufficient for the topology; no explicit edge list serialized.
        if depth==0:
            restored=Graph.from_key_document(doc,check_canonical=False)
            if self.signature()!=restored.signature(): raise BGTError('BGT key round-trip mismatch')
        return doc

    @staticmethod
    def _tag(e): return {'id':e.id,'label':e.label,'kind':e.kind,'data':e.data}

    def signature(self):
        values=[(vid,json_value(v.value)) for vid,v in self.vertices.items()]
        edges=sorted((e.id,e.src,e.dst,e.label,e.kind,json.dumps(e.data,sort_keys=True,ensure_ascii=False)) for e in self.edges)
        return self.scope,self.root,json.dumps(self.meta,sort_keys=True,ensure_ascii=False),values,edges

    @classmethod
    def from_key_document(cls, doc, depth=0, check_canonical=True):
        if depth>MAX_DEPTH: raise BGTError('graph nesting too deep')
        if not isinstance(doc,dict) or doc.get('format')!='BGT2-KEYS-1': raise BGTError('unrecognized key format')
        verts=doc.get('vertices')
        if not isinstance(verts,list) or len(verts)>MAX_NODES: raise BGTError('invalid vertex table')
        g=cls(doc['scope'],doc.get('root'),doc.get('meta',{}))
        entries=[]; prim={}; address_set=set()
        for rec in verts:
            vid=rec['id']; g.add_vertex(vid,parse_value(rec['value'],depth))
            ks=rec['keys']
            if not isinstance(ks,list) or not ks: raise BGTError('missing primary')
            for idx,k in enumerate(ks):
                comp=k['component']; keystr=k['key']
                if not isinstance(keystr,str) or not keystr.isdecimal() or len(keystr)>20000: raise BGTError('invalid integer string')
                key=int(keystr)
                if key<1 or (comp,key) in address_set: raise BGTError('duplicate/invalid address')
                address_set.add((comp,key))
                tag=k['edge']
                entries.append((vid,idx,comp,key,tag))
                if idx==0: prim[(comp,key)]=vid
        # g.add_vertex assigns a default root; restore explicitly (if doc.root=None for empty graph).
        g.root=doc.get('root')
        if g.vertices and g.root not in g.vertices: raise BGTError('root is missing')
        child_tags=[]; component_roots=set()
        for vid,idx,comp,key,tag in entries:
            if idx==0 and key==1 and tag is None:
                if comp!=vid: raise BGTError('component root must name its component')
                component_roots.add(vid)
                continue
            if idx==0 and tag is None: raise BGTError('non-root primary must have edge metadata')
            if idx>0 and tag is None: raise BGTError('non-primary key lacks edge metadata')
            if not isinstance(tag,dict) or not isinstance(tag.get('id'),str): raise BGTError('invalid edge metadata')
            src,pk,bits=prefix_parent(prim,comp,key)
            slot=key&((1<<bits)-1)
            child_tags.append((src,vid,slot,bits,tag,idx==0))
        if len(child_tags)>MAX_EDGES: raise BGTError('too many edges')
        incoming_primary={}
        by_src={vid:[] for vid in g.vertices}
        seen_ids=set()
        for src,dst,slot,bits,tag,is_primary in child_tags:
            eid=tag['id']
            if eid in seen_ids: raise BGTError('duplicate edge ID')
            seen_ids.add(eid)
            if is_primary:
                if dst in incoming_primary: raise BGTError('multiple primary edges')
                incoming_primary[dst]=src
                if prim_component(prim,dst)!=prim_component(prim,src): raise BGTError('primary edge crosses component')
            by_src[src].append((slot,bits,Edge(eid,src,dst,tag.get('label',''),tag.get('kind','flow'),tag.get('data',{}))))
        for src,positions in by_src.items():
            bits_expected=width(len(positions))
            if any(bits!=bits_expected for slot,bits,e in positions): raise BGTError('noncanonical branch width')
            if sorted(slot for slot,_,_ in positions)!=list(range(len(positions))): raise BGTError('missing/duplicate slot')
            for slot,bits,e in sorted(positions,key=lambda z:z[0]): g.edges.append(e)
        for vid in g.vertices:
            if vid not in incoming_primary and vid not in component_roots: raise BGTError('orphaned primary address')
            if vid in incoming_primary and vid in component_roots: raise BGTError('root with incoming primary edge')
        g._validate(depth)
        if check_canonical:
            regenerated=g.key_document(depth)
            if regenerated!=doc: raise BGTError('noncanonical key document')
        return g

    def dumps_json(self) -> bytes:
        return json.dumps(self.key_document(),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')

    def dumps(self) -> bytes:
        """Native binary: varint address (not decimal text) + typed payloads and labeled edges."""
        out=bytearray(MAGIC)
        _write_graph(out,self.key_document(),0)
        if len(out)>MAX_BYTES: raise BGTError('file exceeds limit')
        return bytes(out)

    @classmethod
    def loads(cls,data:bytes):
        if len(data)>MAX_BYTES or not data.startswith(MAGIC): raise BGTError('invalid magic or oversized file')
        r=_Reader(data[len(MAGIC):])
        doc=_read_graph(r,0)
        if r.p!=len(r.b): raise BGTError('trailing data')
        return cls.from_key_document(doc)


def prim_component(prim, vid):
    for (comp,key),value in prim.items():
        if value==vid: return comp
    raise BGTError('vertex has no primary')


def _var(n):
    if not isinstance(n,int) or n<0: raise BGTError('unsigned varint required')
    b=bytearray()
    while n>=128:
        b.append((n&127)|128); n>>=7
    b.append(n)
    return bytes(b)


def _bytes(data): return _var(len(data))+data

def _str(text): return _bytes(text.encode('utf-8'))

def _j(obj): return _bytes(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8'))

class _Reader:
    def __init__(self,data): self.b=memoryview(data);self.p=0
    def read(self,n):
        if n<0 or n>len(self.b)-self.p: raise BGTError('truncated data')
        x=self.b[self.p:self.p+n].tobytes();self.p+=n;return x
    def var(self):
        value=0
        for i in range(4096):
            c=self.read(1)[0];value|=(c&127)<<(7*i)
            if c<128: return value
        raise BGTError('varint too long')
    def blob(self):
        n=self.var()
        if n>MAX_BYTES: raise BGTError('blob too large')
        return self.read(n)
    def text(self): return self.blob().decode('utf-8')
    def json(self): return json.loads(self.blob())


def _write_graph(out,doc,depth):
    if depth>MAX_DEPTH: raise BGTError('graph nesting too deep')
    out.extend(_str(doc['scope']));out.extend(_str(doc['root'] or ''));out.extend(_j(doc['meta']))
    out.extend(_var(len(doc['vertices'])))
    for v in doc['vertices']:
        out.extend(_str(v['id']))
        val=v['value']; tag=val['type']
        if tag=='graph': out.extend(b'G');_write_graph(out,val['data'],depth+1)
        elif tag=='ref': out.extend(b'R');out.extend(_str(val['scope']));out.extend(_str(val['vertex']))
        elif tag=='bytes': out.extend(b'B');out.extend(_bytes(base64.b64decode(val['data'])))
        else: out.extend(b'J');out.extend(_j(val['data']))
        out.extend(_var(len(v['keys'])))
        for k in v['keys']:
            out.extend(_str(k['component']));out.extend(_var(int(k['key'])))
            tag=k['edge']
            if tag is None: out.extend(b'\x00')
            else:
                out.extend(b'\x01');out.extend(_str(tag['id']));out.extend(_str(tag['label']))
                out.extend(_str(tag['kind']));out.extend(_j(tag['data']))


def _read_graph(r,depth):
    if depth>MAX_DEPTH: raise BGTError('nested graph too deep')
    scope=r.text();root=r.text() or None;meta=r.json();n=r.var()
    if n>MAX_NODES: raise BGTError('too many vertices')
    verts=[]
    for _ in range(n):
        vid=r.text();tag=r.read(1)
        if tag==b'G': value={'type':'graph','data':_read_graph(r,depth+1)}
        elif tag==b'R': value={'type':'ref','scope':r.text(),'vertex':r.text()}
        elif tag==b'B': value={'type':'bytes','data':base64.b64encode(r.blob()).decode('ascii')}
        elif tag==b'J': value={'type':'json','data':r.json()}
        else: raise BGTError('unknown value tag')
        nk=r.var()
        if nk>MAX_EDGES+1: raise BGTError('too many keys')
        keys=[]
        for _ in range(nk):
            component=r.text();key=str(r.var());present=r.read(1)
            if present==b'\x00': e=None
            elif present==b'\x01': e={'id':r.text(),'label':r.text(),'kind':r.text(),'data':r.json()}
            else: raise BGTError('invalid edge tag')
            keys.append({'component':component,'key':key,'edge':e})
        verts.append({'id':vid,'value':value,'keys':keys})
    return {'format':'BGT2-KEYS-1','scope':scope,'root':root,'meta':meta,'vertices':verts}


def validate_scope_tree(graph:Graph):
    """Optional semantic reference validation: verifies unique nested scope names and targets."""
    scopes={}
    def walk(g,level):
        if level>MAX_DEPTH: raise BGTError('graph nesting too deep')
        if g.scope in scopes: raise BGTError('duplicate nested scope')
        scopes[g.scope]=g
        for vertex in g.vertices.values():
            if isinstance(vertex.value,Graph):walk(vertex.value,level+1)
    walk(graph,0)
    for g in scopes.values():
        for vertex in g.vertices.values():
            ref=vertex.value
            if isinstance(ref,Ref) and (ref.scope not in scopes or ref.vertex not in scopes[ref.scope].vertices):
                raise BGTError('dangling cross-scope reference')
    return True
