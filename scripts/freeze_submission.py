"""Freeze the validation-selected, GPU-checked 26k candidate before test access."""

import argparse
import json
from pathlib import Path
import shutil

from rigid_sim.paths import PROJECT_ROOT
from scripts.evaluate import sha256


def freeze(interface_run, output, selection_path):
    candidate = 'constant30k_best_e1'
    expected = '572d0e3fe478ace75a39be1a91628c76ec286bf7245149af9b178adc4a110b5f'
    comparison = json.loads((interface_run/'comparison.json').read_text())
    row = comparison['candidates'][candidate]
    source = interface_run/candidate/'submission'
    if output.exists() or selection_path.exists():
        raise FileExistsError('Frozen output or selection already exists; do not overwrite it.')
    if comparison['status'] != 'PASS' or not row['report']['gpu_limits_pass'] or row['weights_sha256'] != expected:
        raise ValueError('Expected the GPU-checked validation-selected 26k candidate.')
    if set(p.name for p in source.iterdir()) != set(row['bundle_sha256']):
        raise ValueError('Bundle contents differ from the interface record.')
    if not all(sha256(source/name)==digest for name,digest in row['bundle_sha256'].items()):
        raise ValueError('Bundle hash differs.')
    selection = {'status':'frozen_before_test','selected_on':'2026-11-04','candidate':candidate,
                 'training_job':1067571,'optimizer_step':26000,'interface_job':1069611,
                 'history':2,'model':{'hidden_dim':128,'contact_mode':'geometry','parameters':90380},
                 'position_correction':'attachments','attachment_tolerance_m':0.005,
                 'weights_sha256':expected,'bundle_sha256':row['bundle_sha256'],
                 'meta_sha256':'66593ce14a822c17d7d81a760be4e543dca8bda304ac3b99abec72608c9bf847',
                 'validation':{'holdout_job':1069052,'episode_start':200,'episode_stop_exclusive':5000,
                               'e1':0.31678150840009023,'er_percent':12.254282194997419},
                 'test_protocol':{'split':'test','expected_episodes':5000,'windows':20000,'seed':4281,
                                  'batch_size':256,'rollout_start':10,'rollout_last':299},
                 'reason':'Larger E1 margin below 1/3 than the 30k alternative; selected using validation only.',
                 'note':'Freeze model/settings before own-test evaluation. No model reselection or tuning based on test scores.'}
    output.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,output)
    selection_path.parent.mkdir(parents=True,exist_ok=True)
    selection_path.write_text(json.dumps(selection,indent=2)+'\n',encoding='utf-8')
    return selection


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface-run',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=PROJECT_ROOT/'submission')
    parser.add_argument('--selection',type=Path,default=PROJECT_ROOT/'reports/part2/final_selection.json')
    args=parser.parse_args()
    selected=freeze(args.interface_run,args.output,args.selection)
    print(json.dumps({'status':selected['status'],'weights_sha256':selected['weights_sha256'],
                      'submission':str(args.output.resolve()),'selection':str(args.selection.resolve())},indent=2))


if __name__=='__main__':
    main()
