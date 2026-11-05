"""Export the trained H4 runtime into a fresh, standalone seven-file bundle.

Inference definitions are extracted as AST nodes, preserving their executable
bodies while omitting development loaders, optimizers and checkpoint writers.
The existing root submission and historical sources are never overwritten.
"""

import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parents[1]
SOURCE=PROJECT_ROOT/'learned_sim'


def definitions(path,names):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    output=[]
    for name in names:
        matches=[node for node in tree.body if getattr(node,'name',None)==name or
                 (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets))]
        if len(matches)!=1:
            raise ValueError('Expected exactly one inference definition: '+name)
        output.append(deepcopy(matches[0]))
    return output


def source_files():
    core=definitions(SOURCE/'model.py',('MAX_OBJECTS','MAX_STATIC','BODY_FEATURES','encode_scene'))
    core+=definitions(SOURCE/'interaction.py',('InteractionConfig','mlp','rotate','InteractionModel'))
    model_header='''"""Standalone trained interaction network and scene-description encoder."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
if __package__:
    from .contact_features import contact_features
else:
    from contact_features import contact_features
'''
    simulator=definitions(SOURCE/'interaction.py',('InteractionSimulator',))[0]
    simulator.name='Simulator'
    predict_header='''"""Assignment Simulator API: history four, neural next-pose inference only."""
from pathlib import Path
import numpy as np
import torch
if __package__:
    from .model import InteractionConfig, InteractionModel, encode_scene
    from .attachments import correct_attachments, validate_tolerance
else:
    from model import InteractionConfig, InteractionModel, encode_scene
    from attachments import correct_attachments, validate_tolerance
'''
    model_code=model_header+'\n\n'+'\n\n'.join(ast.unparse(node) for node in core)+'\n'
    predict_code=predict_header+'\n\n'+ast.unparse(simulator)+'\n'
    # Reparse the exported text and compare semantic ASTs, not formatting.
    parsed=ast.parse(model_code)
    for expected in core:
        name=getattr(expected,'name',None) or expected.targets[0].id
        actual=[node for node in parsed.body if getattr(node,'name',None)==name or
                (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets))][0]
        if ast.dump(expected,include_attributes=False)!=ast.dump(actual,include_attributes=False):
            raise ValueError('Exported model semantics differ: '+name)
    actual=next(node for node in ast.parse(predict_code).body if isinstance(node,ast.ClassDef))
    if ast.dump(simulator,include_attributes=False)!=ast.dump(actual,include_attributes=False):
        raise ValueError('Exported Simulator semantics differ.')
    return {'model.py':model_code.encode(),'predict.py':predict_code.encode(),
            '__init__.py':b'"""Standalone learned rigid-body simulator."""\n',
            **{name:(SOURCE/name).read_bytes() for name in ('contact_features.py','attachments.py','requirements.txt')}}


def package(weights_dir,output):
    # Lazy import: the orchestration parent can import this module without
    # retaining a second PyTorch process beside its isolated worker.
    import torch
    from learned_sim.interaction import load_predictor
    output=Path(output).resolve();weights_dir=Path(weights_dir).resolve()
    if output.exists():
        raise FileExistsError('Choose a fresh bundle directory: '+str(output))
    if output.is_relative_to(SOURCE.resolve()) or output.is_relative_to(weights_dir):
        raise ValueError('Bundle must be outside development and source-weight directories.')
    path=weights_dir/'model.pt'
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if (checkpoint.get('model_type')!='interaction_pose' or checkpoint.get('format_version')!=1
            or checkpoint.get('config',{}).get('history')!=4):
        raise ValueError('This exporter requires an H4 interaction checkpoint.')
    predictor=load_predictor(weights_dir,'cpu')
    if predictor.history!=4:
        raise ValueError('Exported Simulator declares history four.')
    files=source_files()
    files['model.pt']=path.read_bytes()
    output.mkdir(parents=True)
    for name,data in files.items():
        (output/name).write_bytes(data)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=package(args.weights_dir,args.output)
    print(json.dumps({'bundle':str(output),'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                                  for p in sorted(output.iterdir())}},indent=2))


if __name__=='__main__':
    main()
