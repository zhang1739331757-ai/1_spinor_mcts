"""Common exact refinement without importing the legacy template dispatcher."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def refine_bound_result(input_path, output_path):
    input_path, output_path = Path(input_path), Path(output_path)
    if not output_path.exists():
        from .generic_chart import _command
        _command('spinor_mcts.evaluation.loop_factor_refine',
                 ['--input',input_path,'--output',output_path],Path(str(output_path)+'.log'))
    refinement = json.loads(output_path.read_text())['factor_refinement']
    if refinement['input_sha256'] != sha256(input_path.read_bytes()).hexdigest() or not refinement['every_factorization_multiplied_back']:
        raise ValueError('factor-refinement source binding')
    return refinement
