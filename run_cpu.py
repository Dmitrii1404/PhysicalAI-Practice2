"""Run five comparable CPU trials, keeping output on the Windows host."""
import csv
from report_cpu import write_report
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST = '--test' in sys.argv
ROOT = HERE / ('test-run' if TEST else 'cpu-results')
NAMES = ['baseline', 'scale_32', 'box_target_strong', 'qpos_strong', 'no_approach']
os.environ.update(JAX_PLATFORMS='cpu', MPLBACKEND='Agg', PYTHONUTF8='1',
                  OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
os.environ.pop('MUJOCO_GL', None)
ROOT.mkdir(exist_ok=True)
os.chdir(ROOT)


def prepare_assets():
    import importlib.util
    pkg = Path(importlib.util.find_spec('mujoco_playground').origin).parent
    target = pkg / 'external_deps' / 'mujoco_menagerie' / 'franka_emika_panda'
    src = HERE / '.assets' / 'franka_emika_panda'
    if src.is_dir() and not (target / 'panda.xml').is_file():
        shutil.copytree(src, target, dirs_exist_ok=True)


def collect(directory):
    row = json.loads((directory / 'result.json').read_text('utf8'))
    episodes = json.loads((directory / 'episodes.json').read_text('utf8'))
    assert len(episodes) == 10 and sum(e['success'] for e in episodes)/10 == row['SR']
    assert (directory/'reward.png').is_file()
    assert (directory/f"model_{row['max_iters']-1}.pt").is_file()
    row.update(row.pop('scales'))
    return row


def run(name):
    directory = Path('logs') / name
    if (directory/'result.json').exists():
        return collect(directory)
    if directory.exists() and not (directory/'seconds.txt').exists():
        directory.rename(directory.with_name(name+'_partial_'+str(time.time_ns())))
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', str(HERE/'experiment.py'), name, '--cpu']
    if TEST:
        command.append('--test')
    with (directory/'training.log').open('a', encoding='utf8') as log:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding='utf8', errors='replace')
        for line in proc.stdout:
            log.write(line)
            if 'Learning iteration' in line:
                log.flush()
            if any(key in line for key in ('Learning iteration','Iteration time:', 'Mean reward:',
                                           'Inference', 'ETA:', 'Error:', 'CPU', 'JITing')):
                print(line.strip(),flush=True)
        if proc.wait():
            print((directory/'training.log').read_text('utf8')[-1600:])
            raise SystemExit('FAILED. See '+str(directory/'training.log'))
    return collect(directory)


def main():
    prepare_assets()
    rows = []
    for name in NAMES:
        print('Starting', name, 'in', ROOT, flush=True)
        row = run(name)
        rows.append(row)
        for key in ('mean_reward', 'seconds', 'SR'):
            row['delta_'+key] = row[key] - rows[0][key]
        with open('results.csv','w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream, row.keys(), delimiter=';')
            writer.writeheader()
            writer.writerows(rows)
        print(name, 'SR:', row['SR'], 'reward:', row['mean_reward'], flush=True)
        write_report(rows, test=TEST)
        if not Path(name+'.zip').exists():
            shutil.make_archive(name+'.tmp','zip',ROOT,Path('logs')/name)
            Path(name+'.tmp.zip').replace(name+'.zip')
    print('TEST OK' if TEST else 'DONE 5/5', flush=True)


if __name__ == '__main__':
    import msvcrt
    with open('active.lock','a+b') as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        import ctypes
        # Keep the system awake for this run without changing its power plan.
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            print("Check Windows sleep settings before leaving the laptop.")
        try:
            main()
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
