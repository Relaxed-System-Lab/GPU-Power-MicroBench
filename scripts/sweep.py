#!/usr/bin/env python3
"""Single-GPU controller. Run from the benchmark root on an otherwise idle GPU."""
import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
from pathlib import Path
import random
import signal
import statistics as stats
import subprocess as sp
from contextlib import ExitStack
import time

ROOT = Path(__file__).resolve().parent.parent
SHAPES = [(m,14336,4096) for m in (1,32,256,2048)] + [(4096,)*3,(8192,)*3]
WORK = {f'G{i}': 2*m*n*k/1e12 for i,(m,n,k) in enumerate(SHAPES,1)}
WORK.update({f'H{i}': (3 if i==3 else 2)*(1<<30)/1e9 for i in range(1,5)})
TELEMETRY = 'trial,attempt,repeat,case,clock_mhz,power_limit_w,offset_s,sm_mhz,mem_mhz,temp_c,power_mw,util_pct,mem_util_pct,enforced_mw,reasons'.split(',')
FIELDS = ('trial,repeat,case,clock_mhz,power_limit_w,calls,elapsed_s,cuda_ms,energy_j,avg_power_w,'
          'j_per_call,throughput,efficiency,mean_sm_mhz,min_sm_mhz,max_sm_mhz,mean_mem_mhz,max_temp_c,'
          'cap_fraction,mean_util_pct,attempt,utc_start,energy_start_mj,energy_end_mj,warmup_s,'
          'samples,mean_sample_w,mean_mem_util_pct,clock_miss_fraction,flags').split(',')

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds')

def smi(*args, admin=False):
    cmd = (['sudo','-n'] if admin else [])+['nvidia-smi','-i','0',*map(str,args)]
    return sp.check_output(cmd, text=True, timeout=15).strip()

def idle():
    pids=smi('--query-compute-apps=pid','--format=csv,noheader,nounits')
    if pids:
        raise RuntimeError('GPU is occupied: '+pids)

def state():
    keys='uuid,name,driver_version,clocks.sm,clocks.mem,utilization.gpu,power.limit,enforced.power.limit,power.min_limit,power.max_limit,memory.used'
    values=smi('--query-gpu='+keys,'--format=csv,noheader,nounits')
    return dict(zip(keys.split(','),map(str.strip,values.split(','))))

def clock(mhz):
    if str(mhz)=='auto':
        smi('-rgc',admin=True)
    else:
        smi('-lgc',f'{int(mhz)},{int(mhz)}',admin=True)

def power(w):
    smi('-pl',str(w),admin=True)

def line(worker):
    s=worker.stdout.readline().strip()
    if not s:
        raise RuntimeError(f'Worker stopped: {worker.poll()}')
    return s

def measure(worker,trial,rep,case,mhz,limit,warm,duration,attempt):
    start=utc()
    worker.stdin.write(f'{case} {warm} {duration}\n')
    worker.stdin.flush()
    samples=[]
    while True:
        s=line(worker).split()
        if s[0]=='R':
            _,calls,elapsed,ms,e0,e1,warm_actual=s
            break
        if s[0]!='S' or len(s)!=10:
            raise RuntimeError(f'Unexpected worker reply {s}')
        samples.append([float(s[1]),*map(int,s[2:])])
    calls=int(calls)
    elapsed=float(elapsed)
    energy=(int(e1)-int(e0))/1000.0
    if calls<=0 or energy<=0 or elapsed<duration or float(warm_actual)<warm:
        raise RuntimeError('Invalid time, count or energy')
    offset,sm,mem,temp,mw,util,mutil,enforced,reasons=zip(*samples)
    if any(x!=limit*1000 for x in enforced):
        raise RuntimeError('Wrong enforced power limit')
    if set(mem)!={1593}:
        raise RuntimeError(f'Unexpected HBM clock: {set(mem)}')
    if max(temp)>=85:
        raise RuntimeError('High device temperature')
    if min(sm)<0 or max(sm)>1755:
        raise RuntimeError('Invalid clock sample')
    flags=[]
    if any(x & 0x60 for x in reasons):
        flags.append('thermal')
    if any(x & 0x80 for x in reasons):
        flags.append('power_brake')
    if len(samples)<duration*9:
        flags.append('telemetry_gap')
    if abs(float(ms)/1000-elapsed)>0.03*elapsed:
        flags.append('timing_gap')
    if str(mhz)!='auto' and min(sm)>int(mhz)+15:
        raise RuntimeError('Requested lock was not applied')
    miss='' if str(mhz)=='auto' else stats.mean(x!=int(mhz) for x in sm)
    first=[trial,rep,case,mhz,limit]
    row=first+[calls,elapsed,float(ms),energy,energy/elapsed,energy/calls,
               WORK[case]*calls/elapsed,WORK[case]*calls/energy,
               stats.mean(sm),min(sm),max(sm),stats.mean(mem),max(temp),
               stats.mean(bool(x&4) for x in reasons),stats.mean(util),attempt,start,
               int(e0),int(e1),float(warm_actual),len(samples),stats.mean(mw)/1000,
               stats.mean(mutil),miss,'|'.join(flags)]
    assert len(row)==len(FIELDS)
    return dict(zip(FIELDS,row)), [[trial,attempt,rep,case,mhz,limit,*s] for s in samples]

def sweep(cfg,out):
    pairs=list(itertools.product(cfg['cases'],cfg['clocks'],cfg['limits_w']))
    rng=random.Random(cfg['seed'])
    trials=[]
    for rep in range(1,cfg['passes']+1):
        block=pairs.copy()
        rng.shuffle(block)
        trials.extend((rep,*x) for x in block)
    with ExitStack() as stack:
        def writer(name,header):
            f=stack.enter_context((out/name).open('x',newline='',buffering=1))
            w=csv.writer(f)
            w.writerow(header)
            return w
        data=writer('measurements.csv',FIELDS)
        rejected=writer('discarded.csv',FIELDS)
        telemetry=writer('telemetry.csv',TELEMETRY)
        order=writer('order.csv',FIELDS[:5])
        order.writerows([[i,*t] for i,t in enumerate(trials,1)])
        w=sp.Popen([str(ROOT/'bench'),*cfg['cases']],text=True,stdin=sp.PIPE,stdout=sp.PIPE)
        try:
            with (out/'validation.log').open('x') as f:
                confirmed=[]
                while True:
                    s=line(w)
                    print(s,flush=True)
                    print(s,file=f,flush=True)
                    if s=='READY': break
                    if s.startswith('OK '): confirmed.append(s.split()[1])
                if confirmed!=cfg['cases']: raise RuntimeError('Missing validation data')
            prev=('auto',350)
            for trial,(rep,case,mhz,limit) in enumerate(trials,1):
                if prev[0]!=mhz: clock(mhz)
                if prev[1]!=limit: power(limit)
                prev=(mhz,limit)
                for attempt in range(1,4):
                    row,samples=measure(w,trial,rep,case,mhz,limit,cfg['warmup_s'],cfg['duration_s'],attempt)
                    telemetry.writerows(samples)
                    (rejected if row['flags'] else data).writerow(list(row.values()))
                    print(f"{utc()} {trial}/{len(trials)} pass={rep} {case} {mhz}MHz {limit}W "
                          f"achieved={row['mean_sm_mhz']:.0f}MHz {row['avg_power_w']:.1f}W "
                          f"rate={row['throughput']:.4f} J/call={row['j_per_call']:.7f} "
                          f"T={row['max_temp_c']}C {row['flags']}",flush=True)
                    if not row['flags']: break
                    time.sleep(8)
                else: raise RuntimeError('Too many rejected windows')
        finally:
            w.stdin.close()
            try: w.wait(timeout=15)
            except sp.TimeoutExpired:
                w.terminate()
                w.wait(timeout=10)
            w.stdout.close()
        if w.returncode:
            raise RuntimeError(f'Worker exit {w.returncode}')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=ROOT/'configs/sweep.json')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--restore-clock',required=True,help='prior GPU target in MHz, or auto')
    parser.add_argument('--expect-uuid')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--match-log',type=Path,help='Fix cuBLASLt choices to the original validation.log during profiling')
    args=parser.parse_args()
    pinned={}
    if args.match_log:
        if not args.profile: parser.error('--match-log requires --profile')
        for line in args.match_log.read_text().splitlines():
            if line.startswith('OK G'):
                _,case,_,info=line.split(maxsplit=3)
                pinned[case]=info.split(' valid=')[0]
    cfg=json.loads(args.config.read_text())
    if args.smoke:
        cfg.update(cases=['G1','H4'],clocks=['auto',345,1755],limits_w=[200,350],
                   passes=1,warmup_s=1.5,duration_s=2.0)
    if not set(cfg['cases'])<=set(WORK) or not cfg['cases']: raise ValueError('Bad cases')
    if not set(cfg['clocks'])<=set(['auto',*range(345,1756,15)]): raise ValueError('Bad clocks')
    if not all(200<=w<=350 for w in cfg['limits_w']): raise ValueError('Bad power')
    if args.restore_clock!='auto' and not 345<=int(args.restore_clock)<=1755: raise ValueError('Bad restore target')
    idle()
    before=state()
    if args.expect_uuid and before['uuid']!=args.expect_uuid: raise RuntimeError('Device changed')
    if int(before['utilization.gpu']) or int(before['memory.used'])>50: raise RuntimeError('GPU not idle')
    if args.restore_clock!='auto' and abs(int(before['clocks.sm'])-int(args.restore_clock))>8:
        raise RuntimeError(f'Initial clock differs from expected lock {before}')
    if args.restore_clock=='auto' and int(before['clocks.sm'])!=345: raise RuntimeError('Check initial clock state')
    original=before['power.limit']
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(config=cfg,start=utc(),before=before,restore_clock=args.restore_clock,
              executable_sha256=hashlib.sha256((ROOT/'bench').read_bytes()).hexdigest())
    (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    (out/'before.txt').write_text(smi('-q','-d','CLOCK,POWER,PERFORMANCE')+'\n')
    print('BEGIN',utc(),before,flush=True)
    def stop(sig,frame):
        raise InterruptedError(sig)
    signals=(signal.SIGTERM,signal.SIGINT,signal.SIGHUP)
    for sig in signals: signal.signal(sig,stop)
    try:
        clock('auto')
        if float(original)!=350: power(350)
        if args.profile:
            for case in cfg['cases']:
                idle()
                cmd=['sudo','-n','/usr/local/cuda/bin/ncu','--profile-from-start','off',
                     '--clock-control','none','--cache-control','none','--csv','--page','raw',
                     '--metrics','dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum',
                     str(ROOT/'bench'),'--profile',case]
                if args.match_log and case.startswith('G'):
                    cmd.append(pinned[case])
                with (out/f'{case}.csv').open('x') as f:
                    sp.run(cmd,stdout=f,stderr=sp.STDOUT,check=True,timeout=180)
                print('profiled',case,flush=True)
        else: sweep(cfg,out)
    finally:
        for sig in signals: signal.signal(sig,signal.SIG_IGN)
        try: power(original)
        finally: clock(args.restore_clock)
        time.sleep(3)
        after=state()
        print('RESTORED',utc(),after,flush=True)
        (out/'after.json').write_text(json.dumps(dict(finish=utc(),after=after),indent=2)+'\n')
        idle()
        if float(after['enforced.power.limit'])!=float(original) or (args.restore_clock!='auto' and
              abs(int(after['clocks.sm'])-int(args.restore_clock))>8):
            raise RuntimeError('Restoration failed, inspect GPU')
    print('COMPLETE',utc(),flush=True)

if __name__=='__main__': main()
