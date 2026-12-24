"""Decode exact signed actions without importing evaluation or model layers."""
from .graph_records import action_from_record
from ..rewrite.constrained import RelationAction

def decode_action(record):
    if record[0]=='momentum.signed-pair-v1':
        return RelationAction(record[1],record[2],bytes.fromhex(record[3]),record[4],record[5],record[6])
    return action_from_record(record)
