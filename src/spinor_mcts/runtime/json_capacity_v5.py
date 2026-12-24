"""Versioned byte, lexical punctuation and value-node JSON capacity units."""
import json

VERSION='native-json-byte-punctuation-node-capacity-v1'
TOKEN_METRIC='json-punctuation-outside-strings-v1'
NODE_METRIC='json-value-nodes-excluding-object-keys-v1'

class JsonCapacityExceeded(ValueError):
    def __init__(self,reason,metrics):self.reason=reason;self.metrics=metrics;super().__init__(reason)

def scan_json_carrier(raw,*,max_bytes,max_tokens):
    if type(raw) is not bytes:raise TypeError('JSON carrier must be bytes')
    metrics=dict(source_bytes=len(raw),structural_token_metric=TOKEN_METRIC)
    if len(raw)>max_bytes:raise JsonCapacityExceeded('max_source_bytes',metrics)
    tokens=depth=0;quoted=escaped=False
    for character in raw:
        if quoted:
            if escaped:escaped=False
            elif character==92:escaped=True
            elif character==34:quoted=False
            continue
        if character==34:quoted=True
        elif character in (91,123):depth+=1;tokens+=1
        elif character in (93,125):
            depth-=1;tokens+=1
            if depth<0:raise ValueError('unbalanced JSON source carrier')
        elif character in (44,58):tokens+=1
        if tokens>max_tokens:
            raise JsonCapacityExceeded('max_structural_tokens',dict(metrics,structural_tokens=tokens,structural_tokens_complete=False))
    if quoted or depth:raise ValueError('unterminated JSON source carrier')
    return dict(metrics,structural_tokens=tokens,structural_tokens_complete=True)

def count_plain_nodes(document,*,max_nodes,max_depth=32,max_characters=None,max_integer_bits=None):
    nodes=characters=0;pending=[(document,0)]
    while pending:
        value,depth=pending.pop();nodes+=1
        if nodes>max_nodes:raise JsonCapacityExceeded('max_json_nodes',dict(json_nodes=nodes,json_nodes_complete=False,json_node_metric=NODE_METRIC))
        if depth>max_depth:raise JsonCapacityExceeded('max_json_depth',dict(json_depth=depth))
        kind=type(value)
        if kind in (dict,list):
            if len(value)>max_nodes or len(pending)+len(value)>max_nodes:raise JsonCapacityExceeded('max_json_nodes',dict(json_nodes=nodes,json_nodes_complete=False,json_node_metric=NODE_METRIC))
            if kind is dict:
                if any(type(k) is not str for k in value):raise ValueError('plain JSON requires string keys')
                characters+=sum(len(k) for k in value)
                pending.extend((v,depth+1) for v in value.values())
            else:pending.extend((v,depth+1) for v in value)
        elif kind is str:characters+=len(value)
        elif kind is int:
            if max_integer_bits is not None and abs(value).bit_length()>max_integer_bits:raise JsonCapacityExceeded('max_integer_bits',dict(json_nodes=nodes))
        elif kind not in (float,bool,type(None)):raise ValueError('plain JSON values required')
        if max_characters is not None and characters>max_characters:raise JsonCapacityExceeded('max_source_bytes',dict(source_characters_lower_bound=characters))
    return dict(json_nodes=nodes,json_nodes_complete=True,json_node_metric=NODE_METRIC)
