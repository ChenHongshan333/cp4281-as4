"""Isolated bundle runner, invoked by check_candidate_interface with Python -I."""

import argparse
import importlib.abc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

BLOCKED = {'rigid_sim','learned_sim','pyb2d3','Box2D','pymunk','pybullet','mujoco'}


class NoProjectOrEngine(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise RuntimeError('Forbidden bundle import: '+fullname)


def indexed_device(torch, name):
    """Memory APIs require an explicit CUDA index, unlike model.to('cuda')."""
    device = torch.device(name)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda',torch.cuda.current_device())
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True,type=Path)
    parser.add_argument('--fixture',required=True,type=Path)
    parser.add_argument('--device',required=True)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    sys.meta_path.insert(0,NoProjectOrEngine())
    sys.path.insert(0,str(args.bundle.resolve()))
    import numpy as np
    import torch
    import predict
    torch.set_num_threads(1)
    device = indexed_device(torch,args.device)
    gpu = device.type == 'cuda'
    budget = 24*1024**3
    if gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Expected exactly one accessible allocated GPU.')
        total = torch.cuda.get_device_properties(device).total_memory
        # Leave context/driver headroom on devices larger than the grading GPU.
        torch.cuda.set_per_process_memory_fraction(min(1.,23*1024**3/total),device)
        torch.cuda.reset_peak_memory_stats(device)
    simulator = predict.Simulator(str(args.bundle),device=args.device)
    fixture = json.loads(args.fixture.read_text(encoding='utf-8'))
    def decode(value):
        if isinstance(value,dict) and 'array' in value:
            return np.asarray(value['array'],dtype=value['dtype']).reshape(value['shape'])
        if isinstance(value,list):
            return [decode(v) for v in value]
        return value
    batches = {}
    for name,raw in fixture.items():
        batches[name] = {'history':torch.tensor(raw['history'],dtype=torch.float32),
                         'mask':torch.tensor(raw['mask'],dtype=torch.bool),
                         'scenes':[SimpleNamespace(**{k:decode(v) for k,v in s.items()}) for s in raw['scenes']]}
    def sync():
        if gpu:
            torch.cuda.synchronize(device)
    def process_memory():
        if not gpu:
            return None
        try:
            result = subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
                                      '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15)
            values = [float(line.split(',')[1]) for line in result.stdout.splitlines()
                      if int(line.split(',')[0].strip()) == os.getpid()]
            return sum(values) if values else None
        except (OSError,ValueError,subprocess.SubprocessError):
            return None
    memory_samples = [process_memory()]
    checks,outputs,timings = {},{},{}
    for name,batch in batches.items():
        original_history,original_mask = batch['history'].clone(),batch['mask'].clone()
        scene_bytes = json.dumps(fixture[name]['scenes'],sort_keys=True)
        prediction = simulator.step(batch).cpu()
        if prediction.shape != (*batch['mask'].shape,3) or not torch.isfinite(prediction).all():
            raise RuntimeError('Invalid prediction shape or finite values.')
        if prediction[~batch['mask']].count_nonzero():
            raise RuntimeError('Nonzero padding output.')
        other = {**batch,'history':batch['history']+batch['mask'][:,:,None,None]*.01}
        simulator.step(other)
        torch.testing.assert_close(simulator.step(batch).cpu(),prediction,rtol=0,atol=0)
        dirty = batch['history'].clone()
        dirty[~batch['mask']] = float('nan')
        torch.testing.assert_close(simulator.step({**batch,'history':dirty}).cpu(),prediction,rtol=0,atol=0)
        order = torch.arange(len(prediction)-1,-1,-1)
        reordered = {'history':batch['history'][order],'mask':batch['mask'][order],
                     'scenes':[batch['scenes'][i] for i in order.tolist()]}
        torch.testing.assert_close(simulator.step(reordered).cpu(),prediction[order],rtol=2e-5,atol=2e-5)
        feedback = batch
        for _ in range(10):
            pose = simulator.step(feedback).cpu()
            feedback = {**feedback,'history':torch.cat((feedback['history'][:,:,1:],pose[:,:,None]),dim=2)}
        torch.testing.assert_close(batch['history'],original_history,rtol=0,atol=0)
        torch.testing.assert_close(batch['mask'],original_mask,rtol=0,atol=0)
        # Arrays in each SimpleNamespace were decoded separately from fixture.
        def encode(value):
            if isinstance(value,np.ndarray):
                return {'array':value.tolist(),'dtype':str(value.dtype),'shape':list(value.shape)}
            if isinstance(value,list):
                return [encode(v) for v in value]
            return value
        after = [{k:encode(v) for k,v in vars(s).items()} for s in batch['scenes']]
        if json.dumps(after,sort_keys=True) != scene_bytes:
            raise RuntimeError('Scene input mutated.')
        checks[name] = {'batch_size':len(prediction),'object_counts':sorted(set(batch['mask'].sum(1).tolist())),
                        'scene_types':sorted({s.scene_type for s in batch['scenes']}),'feedback_steps':10}
        outputs[name] = prediction.numpy()
        if len(prediction) == 256:
            for _ in range(5):
                simulator.step(batch)
            sync()
            durations=[]
            for _ in range(50):
                sync()
                started=time.perf_counter()
                simulator.step(batch)
                sync()
                durations.append(time.perf_counter()-started)
            timings[name]={'calls':50,'warmup_calls':5,'mean_seconds':float(np.mean(durations)),
                            'p95_seconds':float(np.percentile(durations,95)),
                            'max_seconds':float(max(durations)), 'mean_below_one_second':float(np.mean(durations))<1}
            memory_samples.append(process_memory())
    np.savez_compressed(args.output.with_suffix('.npz'),**outputs)
    if any(n.split('.')[0] in BLOCKED for n in sys.modules):
        raise RuntimeError('Project or physics module loaded in isolated worker.')
    memory = {'peak_allocated_mib':torch.cuda.max_memory_allocated(device)/1024**2,
              'peak_reserved_mib':torch.cuda.max_memory_reserved(device)/1024**2,
              'process_memory_samples_mib':memory_samples,
              'device_total_gib':total/1024**3,
              'device_name':torch.cuda.get_device_name(device)} if gpu else None
    memory_ok = (torch.cuda.max_memory_reserved(device)<budget
                 and any(v is not None for v in memory_samples)
                 and max(v for v in memory_samples if v is not None)<24*1024) if gpu else None
    result={'status':'PASS','device':args.device,'history':simulator.history,'checks':checks,'timings':timings,
            'gpu_memory':memory,'sampled_process_and_allocator_below_24gib':memory_ok,
            'gpu_limits_pass':bool(memory_ok and all(t['mean_below_one_second'] for t in timings.values())) if gpu else None,
            'isolated_imports_pass':True,'torch':torch.__version__,'numpy':np.__version__,
            'note':'CPU input; end-to-end synchronized step timing includes features/transfers. Process GPU memory is sampled, allocator peaks are tracked. Not a hidden-grader guarantee.'}
    if gpu and not result['gpu_limits_pass']:
        result['status'] = 'INCOMPLETE' if not any(v is not None for v in memory_samples) else 'FAIL'
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if gpu and not result['gpu_limits_pass']:
        raise RuntimeError('GPU limit check failed or process memory was unavailable; inspect report.')


if __name__ == '__main__':
    main()
