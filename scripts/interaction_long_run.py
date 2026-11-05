"""Continue H2/H4 sequentially, then compare E1/ER/latest on common validation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def child(arguments,logfile):
    with logfile.open('w',encoding='utf-8') as handle:
        process=subprocess.Popen([sys.executable,'-u','-B','-m',*arguments],stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in process.stdout:
            print(line,end='',flush=True)
            handle.write(line)
            handle.flush()
        if process.wait()!=0:
            raise RuntimeError('Child failed; inspect '+str(logfile))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--total-steps',type=int,default=30000)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--gpu-preflight',action='store_true')
    parser.add_argument('--windows',type=int,default=20000)
    parser.add_argument('--episodes',type=int,default=200)
    args=parser.parse_args()
    if (args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve())
            or args.output.resolve().is_relative_to(args.source.resolve())):
        parser.error('Use a fresh output outside dataset/source.')
    if args.gpu_preflight and args.device.split(':')[0]!='cuda':
        parser.error('GPU preflight requires a CUDA device.')
    args.output.mkdir(parents=True)
    preflight=None
    if args.gpu_preflight:
        source=args.source/'interaction_h4'
        source_run=json.loads((source/'run.json').read_text())
        command=['scripts.extend_interaction','--source',str(source),'--root',str(args.root),
                 '--output',str(args.output/'gpu_preflight'),'--total-steps',str(source_run['steps']+2),
                 '--device',args.device]
        if args.smoke:
            command.append('--smoke')
        child(command,args.output/'gpu_preflight.log')
        preflight=json.loads((args.output/'gpu_preflight/summary.json').read_text())
        if preflight['status']!='complete' or preflight['new_updates']!=2:
            raise RuntimeError('GPU preflight did not complete two updates and validation.')
    summaries={}
    manifests={}
    for name in ('interaction_h2','interaction_h4'):
        command=['scripts.extend_interaction','--source',str(args.source/name),'--root',str(args.root),
                 '--output',str(args.output/'training'/name),'--total-steps',str(args.total_steps),'--device',args.device]
        if args.smoke:
            command.append('--smoke')
        child(command,args.output/(name+'.log'))
        summaries[name]=json.loads((args.output/'training'/name/'summary.json').read_text())
        manifests[name]=json.loads((args.output/'training'/name/'run.json').read_text())
    h2,h4=[manifests[k] for k in ('interaction_h2','interaction_h4')]
    for key in ('seed','steps','batch_size','lr','optimizer','loss','train_episodes_used',
                'meta_sha256','split_shard_sha256','source_sha256','inference_settings','initial_parameters_sha256'):
        if h2[key]!=h4[key]:
            raise ValueError('Unmatched continuation setting: '+key)
    if (h2['continuation']['from_step']!=h4['continuation']['from_step']
            or h2['continuation']['prefix_pair_stream_sha256']!=h4['continuation']['prefix_pair_stream_sha256']
            or summaries['interaction_h2']['training_pair_stream_sha256']!=summaries['interaction_h4']['training_pair_stream_sha256']):
        raise ValueError('Continuation draw streams differ.')
    child(['scripts.evaluate_interaction_candidates','--run-dir',str(args.output/'training'),
           '--root',str(args.root),'--output',str(args.output/'evaluation'),'--device',args.device,
           '--windows',str(args.windows),'--episodes',str(args.episodes),'--batch-size',str(h2['batch_size'])],
          args.output/'evaluation.log')
    evaluation=json.loads((args.output/'evaluation/comparison.json').read_text())
    result={'status':'complete','gpu_preflight':preflight,'training':summaries,'evaluation':evaluation,
            'matched_training_pairs':True,'matched_initial_parameters':True,
            'test_loaded':False,'note':'Train/validation continuation only. Frozen submission unchanged.'}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
