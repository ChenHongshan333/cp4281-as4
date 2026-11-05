"""Compare MSE and mean particle distance from the same saved H4 training state."""

import argparse
import json
from pathlib import Path

from scripts.interaction_long_run import child


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--total-steps',type=int,default=50000)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--gpu-preflight',action='store_true')
    parser.add_argument('--windows',type=int,default=20000)
    parser.add_argument('--episodes',type=int,default=200)
    args=parser.parse_args()
    if (args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve())
            or args.output.resolve().is_relative_to(args.source.resolve())):
        parser.error('Use a fresh output outside the dataset/source.')
    source=read(args.source/'run.json')
    if args.total_steps<=source['steps'] or min(args.windows,args.episodes)<1 or source['lr']!=.0001:
        parser.error('Use more total updates, source LR 1e-4 and positive evaluation counts.')
    if args.gpu_preflight and args.device.split(':')[0]!='cuda':
        parser.error('GPU preflight requires CUDA.')
    args.output.mkdir(parents=True)
    def train(name,objective,total):
        command=['scripts.train_objective','--source',str(args.source),'--root',str(args.root),
                 '--output',str(args.output/name),'--objective',objective,'--total-steps',str(total),'--device',args.device]
        if args.smoke:
            command.append('--smoke')
        child(command,args.output/(name.replace('/','_')+'.log'))
    preflight=None
    if args.gpu_preflight:
        train('gpu_preflight','distance',source['steps']+2)
        preflight=read(args.output/'gpu_preflight/summary.json')
        if preflight['status']!='complete' or preflight['new_updates']!=2:
            raise ValueError('Distance-loss GPU preflight incomplete.')
    summaries,manifests={},{}
    for objective in ('mse','distance'):
        train('training/'+objective,objective,args.total_steps)
        summaries[objective]=read(args.output/'training'/objective/'summary.json')
        manifests[objective]=read(args.output/'training'/objective/'run.json')
        if manifests[objective]['objective']!=objective or summaries[objective]['objective']!=objective:
            raise ValueError('Objective label mismatch.')
    a,b=manifests.values()
    for key in ('steps','seed','config','lr','lr_schedule','learning_rate_phases','batch_size','optimizer',
                'train_episodes_used','meta_sha256','split_shard_sha256','source_sha256','inference_settings','continuation'):
        if a[key]!=b[key]:
            raise ValueError('Unmatched branch setting/state: '+key)
    if a['loss_phases'][:-1]!=b['loss_phases'][:-1]:
        raise ValueError('Loss history differs before the experiment.')
    if summaries['mse']['training_pair_stream_sha256']!=summaries['distance']['training_pair_stream_sha256']:
        raise ValueError('Training draws differ.')
    child(['scripts.compare_saved_models','--source',str(args.source),'--training-dir',str(args.output/'training'),
           '--root',str(args.root),'--output',str(args.output/'evaluation'),'--arms','mse','distance',
           '--device',args.device,'--windows',str(args.windows),'--episodes',str(args.episodes)],args.output/'evaluation.log')
    result={'status':'complete','gpu_preflight':preflight,'training':summaries,
            'evaluation':read(args.output/'evaluation/comparison.json'),'matched_starting_state':True,
            'matched_training_pairs':True,'test_loaded':False,
            'note':'Only the new-phase particle objective differs. Loss magnitudes use different units; compare E1/ER.'}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
