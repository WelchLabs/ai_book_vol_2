#!/usr/bin/env python3
"""
Run the LeWorldModel PushT world model on a handful of human PushT episodes and
save everything 06_jepa.ipynb needs into one file, so the notebook itself never
has to load the model or the 46 GB PushT dataset.

Output (under --out, default ./data):
    data/
      jepa_cache.npz
        ep_ids              (2,)        the two episodes in Figure 6.24
        ep{i}_states        (T, 7)      their states: agent x, y, block x, y, angle, agent vx, vy
        ep{i}_actions       (T, 2)      their actions
        dir_state           (7,)        Figure 6.25 starting state (episode 18002, frame 0)
        dir_actions         (4, 2)      up, down, left, right
        dir_decoded         (5, 224, 224, 3) uint8, decoded start embedding, then each predicted next embedding
        rollout_ids         (3,)        the episodes in Figures 6.26 and 6.27
        rollout{i}_states   (18, 7)     real states every 5 frames
        rollout{i}_actions  (85, 2)     the human's actions
        rollout{i}_decoded  (18, 224, 224, 3) uint8, decoded imagined frames, playing the same actions in the world model
        cem_start_state     (7,)        Figures 6.28-6.30: episode 2167, frame 50
        cem_goal_state      (7,)        ... and frame 75
        cem_candidates      (30, 500, 5, 10) every action sequence CEM tried, 5 blocks of 5 standardized (x, y) actions
        cem_dists           (30, 500)   euclidean distance from each candidate's final predicted embedding to the goal embedding
        cem_elites          (30, 30)    indices of the 30 closest candidates at each CEM step
        cem_highlight       ()          the candidate we follow in Figure 6.29
        cem_highlight_decoded (6, 224, 224, 3) uint8, decoded predictions along that candidate
        cem_best_decoded    (6, 224, 224, 3) uint8, ... and along the best candidate of the first CEM step
        cem_exec_states     (26, 7)     the real environment, following the final CEM plan
        action_mean         (2,)        action standardization used by LeWorldModel
        action_std          (2,)

Requirements: torch, transformers, h5py, and stable-worldmodel (for the LeWorldModel
modules and the PushT environment):

    pip install "stable-worldmodel[env]" transformers h5py hdf5plugin

The model weights download automatically from quentinll/lewm-pusht on Hugging Face.
The PushT dataset (13 GB compressed, 46 GB uncompressed) needs to be fetched separately:

    hf download quentinll/lewm-pusht pusht_expert_train.h5.zst --repo-type dataset --local-dir ~/.stable-wm
    zstd -d ~/.stable-wm/pusht_expert_train.h5.zst

We map embeddings back to images, for visualization only, with two small networks
trained on frozen LeWorldModel embeddings of the PushT dataset: an adapter that maps
projected embeddings (what the predictor works with) back to the encoder's raw CLS
token, and the CLS-token decoder from decoder.py in github.com/lucas-maes/le-wm.

Then, from this chapter folder:
    python make_cache.py --dataset ~/.stable-wm/pusht_expert_train.h5 --adapter adapter_weights.pt --decoder decoder_mc_10_epochs.pt

Runs on a CPU in a few minutes, faster with a GPU.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import h5py
import hdf5plugin  # noqa: F401, the dataset's pixels are blosc compressed
import numpy as np
import stable_worldmodel  # noqa: F401, registers swm/PushT-v1
import torch
from huggingface_hub import hf_hub_download
from stable_worldmodel.wm.lewm import LeWM
from stable_worldmodel.wm.lewm.module import MLP, Embedder, Predictor
from torch import nn
from tqdm import tqdm
from transformers import ViTConfig, ViTModel

EPISODES = [0, 2167]              # Figure 6.24
DIR_EPISODE = 18002               # Figure 6.25: start from frame 0 of this episode
DIR_ACTIONS = 0.5 * np.array([[0, -1], [0, 1], [-1, 0], [1, 0]])   # up, down, left, right (y points down)
ROLLOUT_EPISODES = [18002, 8216, 1483]   # Figures 6.26 and 6.27
ROLLOUT_BLOCKS = 17               # 17 blocks of 5 actions
CEM_EPISODE, CEM_START, CEM_GOAL_OFFSET = 2167, 50, 25   # Figures 6.28-6.30
CEM_SAMPLES, CEM_STEPS, CEM_TOPK, CEM_SEED = 500, 30, 30, 42
CEM_HIGHLIGHT = 45                # the candidate we follow through the world model in Figure 6.29
ACTION_BLOCK = 5                  # LeWorldModel groups actions in blocks of 5 [Maes et al. 2026]
HORIZON = 5                       # plan 5 blocks = 25 actions ahead
HISTORY = 3                       # the predictor sees up to 3 past embeddings
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class CLSDecoder(nn.Module):
    '''Cross-attends one embedding into a 16x16 grid of patches. From decoder.py in github.com/lucas-maes/le-wm.'''
    def __init__(self, cls_dim=192, img_size=224, patch_size=14, dim=256, heads=8, depth=3):
        super().__init__()
        self.num_patches, self.patch_size = (img_size // patch_size) ** 2, patch_size
        self.queries = nn.Parameter(torch.zeros(1, self.num_patches, dim))
        self.cls_proj = nn.Sequential(nn.Linear(cls_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.layers = nn.ModuleList([nn.ModuleDict({
            'cross_attn': nn.MultiheadAttention(dim, heads, batch_first=True), 'norm1': nn.LayerNorm(dim),
            'mlp': nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)), 'norm2': nn.LayerNorm(dim),
        }) for _ in range(depth)])
        self.to_pixels = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, patch_size * patch_size * 3))

    def forward(self, x):
        kv, q = self.cls_proj(x).unsqueeze(1), self.queries.expand(x.size(0), -1, -1)
        for layer in self.layers:
            q = layer['norm1'](q + layer['cross_attn'](q, kv, kv)[0])
            q = layer['norm2'](q + layer['mlp'](q))
        n, p = int(self.num_patches ** 0.5), self.patch_size
        patches = self.to_pixels(q).reshape(x.size(0), n, n, p, p, 3)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape(x.size(0), 3, n * p, n * p)


def load_lewm(device):
    cfg = json.load(open(hf_hub_download('quentinll/lewm-pusht', 'config.json')))
    args = lambda name: {k: v for k, v in cfg[name].items() if not k.startswith('_')}
    mlp = lambda name: MLP(**{**args(name), 'norm_fn': nn.BatchNorm1d})
    encoder = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                                 image_size=224, patch_size=14), add_pooling_layer=False)   # ViT-tiny/14, as in cfg['encoder']
    model = LeWM(encoder, Predictor(**args('predictor')), Embedder(**args('action_encoder')),
                 mlp('projector'), mlp('pred_proj'))
    model.load_state_dict(torch.load(hf_hub_download('quentinll/lewm-pusht', 'weights.pt'), map_location='cpu'))
    return model.to(device).eval()


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_lewm(device)
    adapter = nn.Sequential(nn.Linear(192, 512), nn.GELU(), nn.Linear(512, 192))   # projected embedding -> raw CLS
    adapter.load_state_dict(torch.load(args.adapter, map_location='cpu'))
    decoder = CLSDecoder()
    decoder.load_state_dict(torch.load(args.decoder, map_location='cpu'))
    decoder = nn.Sequential(adapter, decoder).to(device).eval()
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)

    f = h5py.File(args.dataset, 'r')
    ep_len, ep_offset = f['ep_len'][:], f['ep_offset'][:]
    episode = lambda key, ep: f[key][ep_offset[ep]:ep_offset[ep] + ep_len[ep]]
    actions = f['action'][:]
    actions = actions[~np.isnan(actions).any(axis=1)]
    a_mean, a_std = actions.mean(axis=0), actions.std(axis=0)
    print(f'{len(ep_len)} episodes, action mean {a_mean}, std {a_std}')

    @torch.no_grad()
    def encode(frames):   # (N, 224, 224, 3) uint8 -> (N, 192)
        px = (torch.from_numpy(np.asarray(frames)).permute(0, 3, 1, 2).float() / 255 - mean) / std
        return model.encode({'pixels': px[:, None].to(device)})['emb'][:, 0]

    @torch.no_grad()
    def decode(emb):      # (N, 192) -> (N, 224, 224, 3) uint8, each image scaled to its own range
        img = decoder(emb).permute(0, 2, 3, 1).cpu().numpy()
        lo, hi = img.min(axis=(1, 2, 3), keepdims=True), img.max(axis=(1, 2, 3), keepdims=True)
        return (255 * (img - lo) / (hi - lo + 1e-8)).astype(np.uint8)

    def blocks(raw_actions):   # (N, 25, 2) raw actions -> (N, 5, 10) standardized action blocks
        a = (np.asarray(raw_actions) - a_mean) / a_std
        return torch.from_numpy(a.reshape(len(a), -1, 2 * ACTION_BLOCK).astype(np.float32)).to(device)

    @torch.no_grad()
    def imagine(emb0, act_blocks):
        '''Play action blocks (N, B, 10) forward from embeddings (N, 192). Returns (N, B + 1, 192), the start included.'''
        embs, act_emb = [emb0], model.action_encoder(act_blocks)
        for b in range(act_blocks.shape[1]):
            lo = max(0, b + 1 - HISTORY)
            embs.append(model.predict(torch.stack(embs[lo:], dim=1), act_emb[:, lo:b + 1])[:, -1])
        return torch.stack(embs, dim=1)

    out = {'action_mean': a_mean, 'action_std': a_std}

    # Figure 6.24: two human played episodes
    out['ep_ids'] = np.array(EPISODES)
    for i, ep in enumerate(EPISODES):
        out[f'ep{i}_states'], out[f'ep{i}_actions'] = episode('state', ep), episode('action', ep)

    # Figure 6.25: one block of up / down / left / right from the same start
    emb0 = encode(episode('pixels', DIR_EPISODE)[:1])
    dir_blocks = blocks(np.repeat(DIR_ACTIONS[:, None], ACTION_BLOCK, axis=1))
    preds = imagine(emb0.expand(len(DIR_ACTIONS), -1), dir_blocks)[:, 1]
    out['dir_state'] = episode('state', DIR_EPISODE)[0]
    out['dir_actions'] = DIR_ACTIONS
    out['dir_decoded'] = decode(torch.cat([emb0, preds]))

    # Figures 6.26-6.27: play the human's actions in the world model, compare to what really happened
    n = ROLLOUT_BLOCKS * ACTION_BLOCK
    out['rollout_ids'] = np.array(ROLLOUT_EPISODES)
    for i, ep in enumerate(tqdm(ROLLOUT_EPISODES, desc='rollouts')):
        assert ep_len[ep] > n, f'episode {ep} has only {ep_len[ep]} frames'
        acts = episode('action', ep)[:n]
        embs = imagine(encode(episode('pixels', ep)[:1]), blocks(acts[None]))[0]
        out[f'rollout{i}_states'] = episode('state', ep)[:n + 1:ACTION_BLOCK]
        out[f'rollout{i}_actions'] = acts
        out[f'rollout{i}_decoded'] = decode(embs)

    # Figures 6.28-6.30: plan with the cross entropy method, entirely in embedding space
    states = episode('state', CEM_EPISODE)
    frames = episode('pixels', CEM_EPISODE)
    emb0, goal = encode(frames[[CEM_START]]), encode(frames[[CEM_START + CEM_GOAL_OFFSET]])
    gen = torch.Generator(device=device).manual_seed(CEM_SEED)
    mu = torch.zeros(HORIZON, 2 * ACTION_BLOCK, device=device)
    sigma = torch.ones(HORIZON, 2 * ACTION_BLOCK, device=device)
    cands, dists, elites = [], [], []
    for step in tqdm(range(CEM_STEPS), desc='cem'):
        c = torch.randn(CEM_SAMPLES, HORIZON, 2 * ACTION_BLOCK, generator=gen, device=device) * sigma + mu
        c[0] = mu   # always keep the current mean in the running
        d = (imagine(emb0.expand(CEM_SAMPLES, -1), c)[:, -1] - goal).norm(dim=-1)
        top = d.topk(CEM_TOPK, largest=False).indices
        mu, sigma = c[top].mean(dim=0), c[top].std(dim=0)
        cands.append(c.cpu().numpy()); dists.append(d.cpu().numpy()); elites.append(top.cpu().numpy())
    out['cem_start_state'], out['cem_goal_state'] = states[CEM_START], states[CEM_START + CEM_GOAL_OFFSET]
    out['cem_candidates'], out['cem_dists'], out['cem_elites'] = np.array(cands), np.array(dists), np.array(elites)
    out['cem_highlight'] = np.array(CEM_HIGHLIGHT)
    for name, idx in [('highlight', CEM_HIGHLIGHT), ('best', int(out['cem_dists'][0].argmin()))]:
        c = torch.from_numpy(out['cem_candidates'][0, [idx]]).to(device)
        out[f'cem_{name}_decoded'] = decode(imagine(emb0, c)[0])
    print(f"cem: distance to goal {out['cem_dists'][0].min():.2f} (best first guess) -> {out['cem_dists'][-1, 0]:.2f} (final plan)")

    # Figure 6.30B: follow the final plan in the real environment
    plan = mu.cpu().numpy().reshape(-1, 2) * a_std + a_mean   # (25, 2) raw actions
    env = gym.make('swm/PushT-v1').unwrapped
    obs, _ = env.reset(seed=0, options={'state': out['cem_start_state'], 'goal_state': out['cem_goal_state']})
    exec_states = [obs['state']]
    for a in plan:
        exec_states.append(env.step(a.astype(np.float32))[0]['state'])
    out['cem_exec_states'] = np.array(exec_states)

    # sanity check: replaying the human's actions in the environment should land where the dataset says
    obs, _ = env.reset(seed=0, options={'state': states[CEM_START], 'goal_state': states[CEM_START]})
    for a in episode('action', CEM_EPISODE)[CEM_START:CEM_START + CEM_GOAL_OFFSET]:
        obs = env.step(a.astype(np.float32))[0]
    print(f"replay check, block position error: {np.abs(obs['state'][2:4] - out['cem_goal_state'][2:4]).max():.2f} px (expect ~1 or less)")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'jepa_cache.npz'
    np.savez_compressed(path, **out)
    for k, v in out.items():
        print(f'  {k:22s} {v.shape} {v.dtype}')
    print(f'saved {path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True, help='pusht_expert_train.h5')
    p.add_argument('--adapter', type=Path, required=True, help='projected embedding -> raw CLS adapter state dict')
    p.add_argument('--decoder', type=Path, required=True, help='CLS-token decoder state dict')
    p.add_argument('--out', type=Path, default=Path('data'))
    main(p.parse_args())
