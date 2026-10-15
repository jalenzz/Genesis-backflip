import argparse
import copy
import os
import pickle

import numpy as np
import torch
from reward_wrapper import Backflip
from rsl_rl.runners import OnPolicyRunner

import genesis as gs

def export_policy_as_jit(actor_critic, path, name):
    os.makedirs(path, exist_ok=True)
    path = os.path.join(path, f'{name}.pt')
    model = copy.deepcopy(actor_critic.actor).to('cpu')
    traced_script_module = torch.jit.script(model)
    traced_script_module.save(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-e', '--exp_name', type=str, default='backflip')
    parser.add_argument('-v', '--vis', action='store_true', default=True)
    parser.add_argument('-c', '--cpu', action='store_true', default=False)
    parser.add_argument('-r', '--record', action='store_true', default=False)
    parser.add_argument('--ckpt', type=int, default=1000)
    args = parser.parse_args()

    gs.init(backend=gs.cpu if args.cpu else gs.gpu)

    env_cfg, obs_cfg, reward_cfg, command_cfg = pickle.load(
        open(f'logs/{args.exp_name}/cfgs.pkl', 'rb')
    )
    reward_cfg['reward_scales'] = {"feet_distance": 1}

    env = Backflip(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=args.vis,
        eval=True,
        debug=True,
    )

    log_dir = f'logs/{args.exp_name}'
    jit_ckpt_path = os.path.join(log_dir, 'exported', args.exp_name + f'_ckpt{args.ckpt}.pt')
    if os.path.exists(jit_ckpt_path):
        policy = torch.jit.load(jit_ckpt_path)
        policy.to(device=gs.device)
    else:
        args.max_iterations = 1
        from train_backflip import get_train_cfg
        runner = OnPolicyRunner(env, get_train_cfg(args), log_dir, device=gs.device)

        resume_path = os.path.join(log_dir, f'model_{args.ckpt}.pt')
        runner.load(resume_path)
        path = os.path.join(log_dir, 'exported')
        export_policy_as_jit(runner.alg.actor_critic, path, args.exp_name + f'_ckpt{args.ckpt}')
            
        policy = runner.get_inference_policy(device=gs.device)

    env.reset()
    obs = env.get_observations()
    link_names = [link.name for link in env.robot.links]
    dump = {
        't': [],
        'link_names': np.array(link_names),
        'contact_force': [],
        'base_pos': [],
        'base_euler': [],
        'dof_pos': [],
        'foot_pos': [],
    }
    dump_path = os.path.join(log_dir, f'eval_ckpt{args.ckpt}_contacts.npz')
    dumped = False

    with torch.no_grad():
        stop = False
        n_frames = 0
        if args.record:
            env.start_recording(record_internal=False)
        while not stop:
            actions = policy(obs)
            obs, _, rews, dones, infos = env.step(actions)
            n_frames += 1
            if not dumped:
                dump['t'].append((env.episode_length_buf[0] * env.dt).item())
                dump['contact_force'].append(env.link_contact_forces[0].cpu().numpy())
                dump['base_pos'].append(env.base_pos[0].cpu().numpy())
                dump['base_euler'].append(env.base_euler[0].cpu().numpy())
                dump['dof_pos'].append(env.dof_pos[0].cpu().numpy())
                dump['foot_pos'].append(env.foot_positions[0].cpu().numpy())
                if dones[0]:
                    np.savez(
                        dump_path,
                        t=np.array(dump['t']),
                        link_names=dump['link_names'],
                        contact_force=np.stack(dump['contact_force']),
                        base_pos=np.stack(dump['base_pos']),
                        base_euler=np.stack(dump['base_euler']),
                        dof_pos=np.stack(dump['dof_pos']),
                        foot_pos=np.stack(dump['foot_pos']),
                        dof_names=np.array(env.env_cfg['dof_names']),
                    )
                    dumped = True
                    print(f'saved contacts to {dump_path}')
            if args.record:
                if n_frames == 100:
                    env.stop_recording("backflip.mp4")
                    exit()

if __name__ == '__main__':
    main()