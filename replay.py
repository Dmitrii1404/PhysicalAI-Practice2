"""Replay the five locally trained policies and check the recorded results."""
import os
os.environ['JAX_PLATFORMS']='cpu'
import csv, json, zipfile, re
from pathlib import Path
import numpy as np
import torch
import jax
from mujoco_playground import registry
from rsl_rl.runners import OnPolicyRunner
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from panda_cpu import PandaCPU

jax.config.update('jax_default_matmul_precision','highest')
torch.set_num_threads(4)
root=Path('cpu-results')
rows=[]
for item in csv.DictReader((root/'results.csv').open(encoding='utf-8-sig'),delimiter=';'):
    name=item['name']
    d=root/'logs'/name
    with zipfile.ZipFile(root/(name+'.zip')) as archive:
        assert archive.testzip() is None
        for file in d.glob('*'):
            if file.is_file():
                assert archive.read(file.relative_to(root).as_posix())==file.read_bytes()
    assert len(list(d.glob('model_*.pt')))==21
    log=(d/'training.log').read_text('utf8')
    assert len(re.findall('Learning iteration ',log))==1001
    ev=EventAccumulator(str(d),size_guidance={'scalars':0}).Reload().Scalars('Train/mean_reward')
    assert ev[-1].step==1000 and ev[-1].value==float(item['mean_reward'])
    assert float((d/'seconds.txt').read_text())==float(item['seconds'])
    settings=json.loads((d/'settings.json').read_text())
    cfg=registry.get_default_config('PandaPickCube')
    for k,v in settings['scales'].items():
        cfg.reward_config.scales[k]=v
    env=registry.load('PandaPickCube',config=cfg)
    sims=PandaCPU(env,10,1,150,True)
    sims.cfg={}
    sims.device=torch.device('cpu')
    runner=OnPolicyRunner(sims,json.loads((d/'config.json').read_text()),None,device='cpu')
    runner.load(str(d/'model_1000.pt'))
    policy=runner.get_inference_policy(device='cpu')
    obs=sims.get_observations()
    initial=np.asarray(sims.fields['qpos'])[:,9:12].copy()
    active=np.ones(10,bool)
    nearest=np.full(10,np.inf)
    height=np.zeros(10)
    displacement=np.zeros(10)
    error=np.zeros(10)
    for step in range(150):
        with torch.no_grad():
            obs,_,done,_=sims.step(policy(obs))
        cube=np.asarray(sims.fields['qpos'])[:,9:12]
        dist=np.linalg.norm(np.asarray(sims.fields['xpos'])[:,env._obj_body]-np.asarray(sims.fields['site_xpos'])[:,env._gripper_site],axis=1)
        nearest[active]=np.minimum(nearest,dist)[active]
        displacement[active]=np.maximum(displacement,np.linalg.norm(cube-initial,axis=1))[active]
        height[active]=np.maximum(height,cube[:,2])[active]
        error[active]=np.linalg.norm(cube-sims.targets,axis=1)[active]
        active &= ~done.numpy().astype(bool)
    episodes=json.loads((d/'episodes.json').read_text())
    assert len(episodes)==10
    for i,e in enumerate(episodes):
        assert i+1==e['seed'] and (error[i]<.05)==e['success'] and (height[i]>.2)==e['grasp']
        assert abs(error[i]-e['error_m'])<1e-5
        rows.append([name,i+1,nearest[i],height[i],displacement[i],error[i]])
    print('VERIFIED',name,'reach',sum(nearest<.012),'mean nearest cm',100*nearest.mean(),'max z cm',100*height.max(),'max move cm',100*displacement.max(),'SR',sum(error<.05))
assert len(rows)==50
with (root/'replay.csv').open('w',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['name','seed','nearest_gripper_m','max_height_m','max_displacement_m','final_error_m'])
    writer.writerows(rows)
