#!/usr/bin/env python3
"""Cross-check the trial grid, energy arithmetic and telemetry using the standard library."""
import argparse
from collections import defaultdict
import csv
import datetime
import itertools
import json
import math
import pathlib
import random
import statistics as st

def check(value,context):
    if not value:
        raise ValueError(context)

def read(folder,name):
    with (folder/name).open() as f:
        yield from csv.DictReader(f)

def check_log(log_dir, validation, trials, planned):
    check((log_dir/'sweep.exit').read_text().strip()=='0', 'Sweep exit code')
    lines=(log_dir/'sweep.log').read_text().splitlines()
    check(lines[0].startswith('BEGIN ') and lines[-2].startswith('RESTORED ')
          and lines[-1].startswith('COMPLETE '), 'Incomplete controller log')
    check(lines[1:1+len(validation)]==validation, 'Controller validation mismatch')
    progress=lines[1+len(validation):-2]
    accepted=[line for line in progress if line.split()[-1].endswith('C')]
    check(len(accepted)==len(trials), 'Controller trial count')
    for line,r in zip(accepted,trials):
        expected=[f"{r['trial']}/{planned}", f"pass={r['repeat']}", r['case'],
                  f"{r['clock_mhz']}MHz", f"{r['power_limit_w']}W",
                  f"achieved={float(r['mean_sm_mhz']):.0f}MHz",
                  f"{float(r['avg_power_w']):.1f}W", f"rate={float(r['throughput']):.4f}",
                  f"J/call={float(r['j_per_call']):.7f}", f"T={r['max_temp_c']}C"]
        check(line.split()[1:]==expected, f"Controller mismatch at trial {r['trial']}")

def run(folder,partial,config=None,log_dir=None):
    meta=json.loads((folder/'meta.json').read_text())
    cfg=meta['config']
    if config is not None:
        check(cfg==json.loads(config.read_text()), 'Run differs from requested configuration')
    prereq=set(cfg['cases'])
    validation=(folder/'validation.log').read_text().splitlines()
    check(validation and validation[-1]=='READY','Worker did not become ready')
    graph_calls={}
    for entry in validation[:-1]:
        status,case,batch,*details=entry.split()
        check(status=='OK' and batch.startswith('calls_per_graph=') and case not in graph_calls,
              f'Bad validation record for {case}')
        graph_calls[case]=int(batch.split('=')[1])
        check(graph_calls[case]>0, 'Invalid CUDA Graph size')
    check(prereq==set(graph_calls),'Missing workload validation')
    order=list(read(folder,'order.csv'))
    keys=('repeat','case','clock_mhz','power_limit_w')
    planned={tuple(map(str,p)) for p in itertools.product(range(1,cfg['passes']+1),
             cfg['cases'],cfg['clocks'],cfg['limits_w'])}
    actual=[tuple(r[k] for k in keys) for r in order]
    check(planned==set(actual) and len(actual)==len(planned),'Invalid grid')
    rng=random.Random(cfg['seed'])
    schedule=[]
    for rep in range(1,cfg['passes']+1):
        block=list(itertools.product(cfg['cases'],cfg['clocks'],cfg['limits_w']))
        rng.shuffle(block)
        schedule.extend(tuple(map(str,(rep,*p))) for p in block)
    check(actual==schedule and all(r['trial']==str(i) for i,r in enumerate(order,1)),
          'Order differs from seeded schedule')
    trials=list(read(folder,'measurements.csv'))
    discarded=list(read(folder,'discarded.csv'))
    check(0<len(trials)<=len(order),'Unexpected trial count')
    if not partial:
        check(len(trials)==len(order),'Incomplete run')
        if log_dir is not None:
            check_log(log_dir,validation,trials,len(order))
    telemetry=defaultdict(list)
    for r in read(folder,'telemetry.csv'):
        telemetry[(r['trial'],r['attempt'])].append(r)
    if not partial:
        attempts={(r['trial'],r['attempt']) for r in trials+discarded}
        check(len(attempts)==len(trials)+len(discarded) and set(telemetry)==attempts,
              'Duplicate attempt, missing samples or orphan telemetry')
    dims=[(x,14336,4096) for x in (1,32,256,2048)]+[(4096,4096,4096),(8192,8192,8192)]
    unit_work={f'G{i}':2*m*n*k*1e-12 for i,(m,n,k) in enumerate(dims,1)}
    unit_work.update({f'H{i}':(2+(i==3))*2**30*1e-9 for i in range(1,5)})
    prev=0
    gaps=[]
    samples=0
    diffs=[]
    caps=[]
    peak=0
    for i,r in enumerate(trials,1):
        check(r['trial']==str(i) and tuple(r[k] for k in keys)==actual[i-1],f'Trial order {i}')
        check(not r['flags'],f'Unexpected retained flags {i}')
        e0,e1=int(r['energy_start_mj']),int(r['energy_end_mj'])
        elapsed=float(r['elapsed_s'])
        calls=int(r['calls'])
        check(prev<=e0<e1 and calls>0,f'Energy counter or calls {i}')
        check(calls % (2*graph_calls[r['case']])==0,f'Incomplete graph batch {i}')
        prev=e1
        check(elapsed>=cfg['duration_s'] and float(r['warmup_s'])>=cfg['warmup_s'],f'Short window {i}')
        check(abs(elapsed-float(r['cuda_ms'])/1000)<0.03*elapsed,f'Timing mismatch {i}')
        e=(e1-e0)/1000
        work=unit_work[r['case']]*calls
        t=telemetry[r['trial'],r['attempt']]
        check(len(t)==int(r['samples']) and len(t)>=9*elapsed-1,f'Telemetry {i}')
        check(all(all(r[k]==x[k] for k in keys) and int(x['enforced_mw'])==int(r['power_limit_w'])*1000
              and x['mem_mhz']=='1593' and not int(x['reasons'])&0xe0 for x in t),f'Limit/thermal error {i}')
        sm=[int(x['sm_mhz']) for x in t]
        offsets=[float(x['offset_s']) for x in t]
        check(0<=offsets[0] and offsets[-1]<=elapsed and
              all(b>a for a,b in zip(offsets,offsets[1:])),f'Sample timing {i}')
        gaps.extend(b-a for a,b in zip(offsets,offsets[1:]))
        watts=st.mean(int(x['power_mw']) for x in t)/1000
        computed=dict(energy_j=e,avg_power_w=e/elapsed,throughput=work/elapsed,j_per_call=e/calls,
            efficiency=work/e,mean_sm_mhz=st.mean(sm),min_sm_mhz=min(sm),max_sm_mhz=max(sm),
            mean_mem_mhz=1593,max_temp_c=max(int(x['temp_c']) for x in t),mean_sample_w=watts,
            cap_fraction=st.mean(bool(int(x['reasons'])&4) for x in t))
        for key,value in computed.items():
            check(math.isclose(value,float(r[key]),rel_tol=1e-9,abs_tol=1e-12),f'{key} at trial {i}')
        diffs.append(100*abs(watts/(e/elapsed)-1))
        caps.append(e/elapsed-int(r['power_limit_w']))
        peak=max(peak,computed['max_temp_c'])
        samples+=len(t)
    summary=dict(complete=len(trials)==len(order),valid_trials=len(trials),planned_trials=len(order),
        discarded_trials=len(discarded),samples=samples,
        sampling_gap_max_s=max(gaps),peak_temp_c=peak,
        median_abs_difference_power_vs_counter_pct=st.median(diffs),
        max_abs_difference_power_vs_counter_pct=max(diffs),
        max_board_power_minus_limit_w=max(caps),total_energy_j=math.fsum(float(r['energy_j']) for r in trials),
        measured_s=math.fsum(float(r['elapsed_s']) for r in trials),min_window_s=min(float(r['elapsed_s']) for r in trials),
        min_warmup_s=min(float(r['warmup_s']) for r in trials),
        max_cuda_wall_gap_pct=max(100*abs(float(r['cuda_ms'])/1000/float(r['elapsed_s'])-1) for r in trials),
        timed_calls=sum(int(r['calls']) for r in trials),
        seeded_order_verified=True,config_compared=config is not None,
        exit_and_log_checked=log_dir is not None and not partial)
    summary['per_case']={}
    for case in cfg['cases']:
        rows=[r for r in trials if r['case']==case]
        summary['per_case'][case]=dict(
            setup_validation='OK',trials=len(rows),calls_per_graph=graph_calls[case],
            settings=len({(r['clock_mhz'],r['power_limit_w']) for r in rows}),
            timed_calls=sum(int(r['calls']) for r in rows),
            samples=sum(int(r['samples']) for r in rows))
    if not partial:
        post=json.loads((folder/'after.json').read_text())
        before,after=meta['before'],post['after']
        check(all(before[k]==after[k] for k in ('uuid','power.limit','enforced.power.limit','clocks.mem')),
            'Restoration check failed')
        if meta['restore_clock']!='auto':
            check(abs(int(after['clocks.sm'])-int(meta['restore_clock']))<=8,'Clock restoration')
        check(int(after['memory.used'])<50 and int(after['utilization.gpu'])==0,'Device was busy at exit')
        summary['restored']=True
        summary['run_s']=(datetime.datetime.fromisoformat(post['finish'])-
                          datetime.datetime.fromisoformat(meta['start'])).total_seconds()
        (folder/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=pathlib.Path)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--config',type=pathlib.Path,help='Compare the recorded settings with the intended JSON configuration')
    parser.add_argument('--log-dir',type=pathlib.Path,help='Check sweep.log and sweep.exit for a completed run')
    args=parser.parse_args()
    if args.partial and args.log_dir:
        parser.error('--log-dir requires a finished run')
    run(args.folder,args.partial,args.config,args.log_dir)
