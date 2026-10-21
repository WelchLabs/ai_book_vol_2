#!/usr/bin/env python3
"""
Run pi0 on episode 0 of the ALOHA pen uncapping dataset and save everything
03_vla.ipynb needs into one file, so the notebook itself never has to load the
3.3B parameter model.

Output (under --out, default ./data):
    data/
      vla_cache.npz
        control_pred        (300, 14)   pi0 actions, replanning every 25 frames
        control_frames      (12,)       frames pi0 was called at
        frames              (9,)        frames we captured PaliGemma at (150, then 0, 40, ... 280)
        images              (9, 3, 224, 224, 3) uint8, the images pi0 sees (high, left wrist, right wrist)
        pali_q/k/v          (816, 256)  layer 8, head 6 queries / keys / values at frame 150
        pali_attn           (816, 816)  layer 8, head 6 attention pattern at frame 150 (rows = queries)
        pali_attn_rows      (9, 816)    the 'pen' query's attention row at every frame in `frames`
        valid               (816,)      False for padded prompt slots
        lang_ids            (48,)       prompt token ids
        lang_pieces         (48,)       prompt token strings
        diff_frame          ()          frame we ran the denoising loop at (50)
        diff_ts             (11,)       flow matching time at each step, 1.0 (noise) -> 0.0 (actions)
        diff_traj_model     (11, 50, 32) action chunk after each Euler step, model space
        diff_traj_robot     (11, 50, 14) the same, converted to robot joint positions
        expert_q/k/v        (51, 256)   action expert layer 8, head 6 at frame 150, first denoising step

Requirements: a CUDA GPU, the openpi repo (github.com/Physical-Intelligence/openpi)
installed with its PyTorch extras, and the pi0_aloha_pen_uncap checkpoint
converted to PyTorch:

    git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git
    cd openpi
    GIT_LFS_SKIP_SMUDGE=1 uv sync
    GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
    uv pip install transformers==4.53.2
    cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
    uv run python -c "from openpi.shared import download; download.maybe_download('gs://openpi-assets/checkpoints/pi0_aloha_pen_uncap')"
    uv run examples/convert_jax_model_to_pytorch.py \\
        --checkpoint_dir ~/.cache/openpi/openpi-assets/checkpoints/pi0_aloha_pen_uncap \\
        --config_name pi0_aloha_pen_uncap \\
        --output_path ~/openpi/pi0_aloha_pen_uncap_pytorch
    cp -r ~/.cache/openpi/openpi-assets/checkpoints/pi0_aloha_pen_uncap/assets ~/openpi/pi0_aloha_pen_uncap_pytorch/

Then, from this chapter folder, with the openpi environment active:
    python make_cache.py --checkpoint ~/openpi/pi0_aloha_pen_uncap_pytorch
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

from openpi.models import model as _model
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

EPISODE_FILE = "data/chunk-000/episode_000000.parquet"   # episode 0, 300 frames
PROMPT = "uncap the pen"
MODEL_CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]   # pi0 doesn't use cam_low
INPUT_KEYS = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]

REPLAN_EVERY = 25           # Figure 3.5: call pi0 every 25 frames, keep the first 25 actions of each chunk
MAIN_FRAME = 150            # Figures 3.7, 3.8, 3.10, 3.13
SERIES_FRAMES = list(range(0, 300, 40))   # Figure 3.9
DIFF_FRAME = 50             # Figure 3.11
DIFF_NUM_STEPS = 10         # pi0's default number of Euler steps
NOISE_SEED = 42             # same fixed noise everywhere
LAYER, HEAD = 8, 6          # the attention head we look at, in both PaliGemma and the action expert
QUERY_ROW = 772             # ' pen' in "<bos>uncap the pen"


def frame_to_obs(frame):
    to_chw = lambda img: np.array(img).transpose(2, 0, 1)   # PIL HWC -> CHW
    return {"images": {cam: to_chw(frame[f"observation.images.{cam}"]) for cam in MODEL_CAMS},
            "state": np.array(frame["observation.state"]),
            "prompt": PROMPT}


def main(args):
    episode = load_dataset("physical-intelligence/aloha_pen_uncap_diverse",
                           data_files=EPISODE_FILE, split="train")
    n_frames = episode.num_rows
    print(f"{n_frames} frames")

    policy = _policy_config.create_trained_policy(_config.get_config("pi0_aloha_pen_uncap"), str(args.checkpoint))
    pt_model = policy._model
    device = torch.device(policy._pytorch_device)
    pali = pt_model.paligemma_with_expert.paligemma.language_model
    expert = pt_model.paligemma_with_expert.gemma_expert.model
    pali.config._attn_implementation = "eager"     # so attention modules return their weights
    expert.config._attn_implementation = "eager"

    noise = np.random.RandomState(NOISE_SEED).randn(50, 32).astype(np.float32)
    to_np = lambda t: t.detach().float().cpu().numpy()

    def batched(x):
        if isinstance(x, dict):
            return {k: batched(v) for k, v in x.items()}
        return torch.from_numpy(np.array(x)).to(device)[None, ...]

    def prepare(frame_idx):
        # note: the input transform modifies its argument in place, so always hand it a fresh observation
        inputs = policy._input_transform(frame_to_obs(episode[frame_idx]))
        observation = _model.Observation.from_dict(batched(inputs))
        return inputs, pt_model._preprocess_observation(observation, train=False)

    def run_prefix(images, img_masks, lang_tokens, lang_masks):
        embs, pad, att = pt_model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        att_4d = pt_model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
        _, kv_cache = pt_model.paligemma_with_expert.forward(
            attention_mask=att_4d, position_ids=torch.cumsum(pad, dim=1) - 1,
            past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
        return pad, kv_cache

    def capture(attn_module, with_weights):
        cap, grab = {}, lambda name: (lambda module, inp, out: cap.__setitem__(name, out))
        hooks = [attn_module.q_proj.register_forward_hook(grab("q")),
                 attn_module.k_proj.register_forward_hook(grab("k")),
                 attn_module.v_proj.register_forward_hook(grab("v"))]
        if with_weights:
            hooks.append(attn_module.register_forward_hook(grab("out")))
        return cap, hooks

    def head_qkv(cap):
        d = cap["k"].shape[-1]   # head dim (256); keys and values are shared across heads
        return to_np(cap["q"][0, :, HEAD * d:(HEAD + 1) * d]), to_np(cap["k"][0]), to_np(cap["v"][0])

    out = {}

    # Figure 3.5: run and replace every REPLAN_EVERY frames
    control_frames = list(range(0, n_frames, REPLAN_EVERY))
    chunks = [policy.infer(frame_to_obs(episode[i]), noise=noise)["actions"][:REPLAN_EVERY]
              for i in tqdm(control_frames, desc="control signal")]
    out["control_pred"] = np.concatenate(chunks)[:n_frames]
    out["control_frames"] = np.array(control_frames)

    # Figures 3.7-3.10: one PaliGemma attention head, at the main frame and through the episode
    frames = [MAIN_FRAME] + SERIES_FRAMES
    images, attn_rows = [], []
    for fi in tqdm(frames, desc="paligemma"):
        inputs, (imgs, img_masks, lang_tokens, lang_masks, _) = prepare(fi)
        cap, hooks = capture(pali.layers[LAYER].self_attn, with_weights=True)
        try:
            with torch.no_grad():
                pad, _ = run_prefix(imgs, img_masks, lang_tokens, lang_masks)
        finally:
            for h in hooks:
                h.remove()
        attn = to_np(cap["out"][1][0, HEAD])   # (816, 816), rows = queries
        images.append(np.stack([np.asarray(inputs["image"][k]) for k in INPUT_KEYS]))
        attn_rows.append(attn[QUERY_ROW])
        if fi == MAIN_FRAME:
            out["pali_q"], out["pali_k"], out["pali_v"] = head_qkv(cap)
            out["pali_attn"] = attn
            out["valid"] = to_np(pad[0]).astype(bool)
            out["lang_ids"] = to_np(lang_tokens[0]).astype(int)
    out["frames"] = np.array(frames)
    out["images"] = np.stack(images).astype(np.uint8)
    out["pali_attn_rows"] = np.stack(attn_rows)

    tokenizer = next((t.tokenizer for t in policy._input_transform.transforms if getattr(t, "tokenizer", None)), None)
    piece = lambda i: tokenizer._tokenizer.id_to_piece(int(i)).replace("▁", " ") if tokenizer else f"id {i}"
    out["lang_pieces"] = np.array([piece(i) for i in out["lang_ids"]])

    # Figure 3.11: the full denoising loop, keeping every intermediate step
    inputs, (imgs, img_masks, lang_tokens, lang_masks, state) = prepare(DIFF_FRAME)
    with torch.no_grad():
        pad, kv_cache = run_prefix(imgs, img_masks, lang_tokens, lang_masks)
        x_t = torch.from_numpy(noise).to(device)[None, ...]   # [1, 50, 32]
        dt, t = -1.0 / DIFF_NUM_STEPS, 1.0
        ts, traj = [t], [to_np(x_t[0])]
        for _ in range(DIFF_NUM_STEPS):
            v_t = pt_model.denoise_step(state, pad, kv_cache, x_t, torch.tensor(t, dtype=torch.float32, device=device).expand(1))
            x_t, t = x_t + dt * v_t, t + dt
            ts.append(round(t, 6)); traj.append(to_np(x_t[0]))
    traj = np.array(traj)
    to_robot = lambda x: np.asarray(policy._output_transform({"state": np.array(inputs["state"]).copy(), "actions": x.copy()})["actions"])
    out["diff_frame"] = np.array(DIFF_FRAME)
    out["diff_ts"] = np.array(ts)
    out["diff_traj_model"] = traj
    out["diff_traj_robot"] = np.array([to_robot(x) for x in traj])
    ref = policy.infer(frame_to_obs(episode[DIFF_FRAME]), noise=noise)["actions"]
    print(f"denoising check, max diff vs policy.infer: {np.abs(out['diff_traj_robot'][-1] - ref).max():.2e} (expect ~1e-3 or less)")

    # Figure 3.13: action expert queries / keys / values on the first denoising step (t = 1, pure noise)
    _, (imgs, img_masks, lang_tokens, lang_masks, state) = prepare(MAIN_FRAME)
    cap, hooks = capture(expert.layers[LAYER].self_attn, with_weights=False)
    try:
        with torch.no_grad():
            pad, kv_cache = run_prefix(imgs, img_masks, lang_tokens, lang_masks)
            pt_model.denoise_step(state, pad, kv_cache, torch.from_numpy(noise).to(device)[None, ...],
                                  torch.tensor([1.0], dtype=torch.float32, device=device))
    finally:
        for h in hooks:
            h.remove()
    out["expert_q"], out["expert_k"], out["expert_v"] = head_qkv(cap)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "vla_cache.npz"
    np.savez_compressed(path, **out)
    for k, v in out.items():
        print(f"  {k:16s} {v.shape} {v.dtype}")
    print(f"saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="pi0_aloha_pen_uncap checkpoint converted to PyTorch")
    p.add_argument("--out", type=Path, default=Path("data"))
    main(p.parse_args())
