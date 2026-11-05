"""Run three sequential, matched train/validation pilots; never read test data."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--purpose',choices=('smoke','pilot'),default='smoke')
    parser.add_argument('--device',default='cpu')
    for name,default in [('steps',200),('batch-size',128),('seed',4281),('max-train-episodes',1000),
                         ('validate-every',500),('val-windows',2000),('val-episodes',200),
                         ('rollout-episodes',32),('final-windows',20000),('final-episodes',200)]:
        parser.add_argument('--'+name,type=int,default=default)
    parser.add_argument('--lr',type=float,default=.0003)
    args=parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        raise ValueError('Use a fresh output outside the dataset.')
    args.output.mkdir(parents=True)
    summaries={}
    manifests={}
    reference=None
    for name,architecture,history in [('mlp_h2','mlp',2),('interaction_h2','interaction',2),
                                       ('interaction_h4','interaction',4)]:
        directory=args.output/name
        command=[sys.executable,'-u','-B','-m','scripts.train_interaction',
                 '--root',str(args.root),'--output',str(directory),'--architecture',architecture,
                 '--history',str(history),'--purpose',args.purpose,'--device',args.device]
        for key in ('steps','batch_size','seed','max_train_episodes','validate_every','val_windows',
                    'val_episodes','rollout_episodes','final_windows','final_episodes','lr'):
            command.extend(('--'+key.replace('_','-'),str(getattr(args,key))))
        print('Starting '+name,flush=True)
        with (args.output/(name+'.log')).open('w',encoding='utf-8') as log:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                     text=True,encoding='utf-8',errors='replace')
            for line in process.stdout:
                print(line,end='',flush=True)
                log.write(line)
                log.flush()
            if process.wait()!=0:
                raise RuntimeError(f'{name} failed; inspect {log.name}')
        summaries[name]=json.loads((directory/'summary.json').read_text())
        manifests[name]=json.loads((directory/'run.json').read_text())
        with np.load(directory/'evaluation/e1_windows.npz') as data:
            current=(data['windows'].copy(),data['baseline_errors_m'].copy())
        if reference is None:
            reference=current
        elif not all(np.array_equal(a,b) for a,b in zip(reference,current)):
            raise RuntimeError('Validation pairs or baseline errors differ between arms.')
    for key in ('root','seed','steps','batch_size','lr','loss','train_episodes_used','meta_sha256',
                'split_shard_sha256','source_sha256','inference_settings'):
        if any(value[key]!=manifests['mlp_h2'][key] for value in manifests.values()):
            raise RuntimeError('Mismatched experiment setting: '+key)
    if len({value['training_pair_stream_sha256'] for value in summaries.values()})!=1:
        raise RuntimeError('Training pairs differ between arms.')
    for key in ('parameters','initial_parameters_sha256'):
        if summaries['interaction_h2'][key]!=summaries['interaction_h4'][key]:
            raise RuntimeError('Interaction H2/H4 initialization mismatch: '+key)
    result={'status':'complete','purpose':args.purpose,'arms':summaries,
            'matched_training_pairs':True,'matched_validation_pairs_and_baseline':True,
            'interaction_initial_parameters_equal':True,'test_loaded':False,
            'note':'Matched short pilot only. No automatic promotion or promise of E1 < 1/6.'}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
