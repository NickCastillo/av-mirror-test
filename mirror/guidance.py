"""Mirror guidance for ViSAudio. Runs on the GPU machine (Colab).

This is a copy of visaudio.eval_utils.generate (ViSAudio commit 6d1f73d) with
one extra forward pass per step:

    v = v_empty + cfg * (v_video - v_empty) + w * (v_video - v_mirror)

ViSAudio itself is imported, never modified. With w = 0 the output must be
bit-identical to stock generate(); check_matches_stock() tests that.

Flipping is done on the frame tensors (last axis = width) after ViSAudio's own
decoding and resizing, so the original and mirrored inputs differ only by the
flip. `mirror_encoders` picks which encoders see the flipped video in the
mirror pass, for the ablation (e.g. ("pe",) = flip only the Perception Encoder).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch

ENCODERS = ("clip", "sync", "pe")


def hflip(video: dict[str, torch.Tensor], encoders=ENCODERS) -> dict[str, torch.Tensor]:
    """Mirror the frames going to the chosen encoders. Frames are (T, C, H, W)."""
    return {k: (v.flip(-1) if k.removesuffix("_video") in encoders else v) for k, v in video.items()}


@dataclass
class Engine:
    net: object
    features: object
    fm: object
    seq: object
    device: torch.device
    amp: bool
    visaudio_root: Path


def load_engine(visaudio_root, model_path, num_steps: int = 25, duration: float = 8.0,
                full_precision: bool = False) -> Engine:
    """Load ViSAudio once. Mirrors demo_batch.InferenceEngine."""
    root = Path(visaudio_root).resolve()
    os.chdir(root)  # ViSAudio resolves ext_weights/ relative to its repo root
    from visaudio.eval_utils import all_model_cfg
    from visaudio.model.flow_matching import FlowMatching
    from visaudio.model.networks import get_my_mmaudio
    from visaudio.model.utils.features_utils import FeaturesUtils
    from visaudio.utils.checkpoint import load_model_state

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = replace(all_model_cfg["large_44k_binaural"], model_path=Path(model_path))
    cfg.download_if_needed()
    with torch.inference_mode():
        net = get_my_mmaudio(cfg.model_name).to(device).eval()
        net.load_weights(load_model_state(cfg.model_path))
        features = FeaturesUtils(
            tod_vae_ckpt=cfg.vae_path, synchformer_ckpt=cfg.synchformer_ckpt,
            mode=cfg.mode, need_vae_encoder=False,
        ).to(device).eval()
    seq = cfg.seq_cfg
    seq.duration = duration
    net.update_seq_lengths(seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len, seq.pe_seq_len)
    amp = torch.cuda.is_bf16_supported() and not full_precision
    return Engine(net, features, FlowMatching(num_steps=num_steps), seq, device, amp, root)


def load_video(engine: Engine, path) -> dict[str, torch.Tensor]:
    from visaudio.data.eval.legacy_video import load_eval_video

    return load_eval_video(Path(path), engine.seq.duration)


def _conditions(engine: Engine, video: dict[str, torch.Tensor], text: str):
    """Encode one video (batch of 1) and preprocess, exactly as stock generate() does."""
    net, fu = engine.net, engine.features
    dev, dt = fu.device, fu.dtype
    clip = fu.encode_video_with_clip(video["clip_video"][None].to(dev, dt), batch_size=64)
    sync = fu.encode_video_with_sync(video["sync_video"][None].to(dev, dt), batch_size=64)
    pe = fu.encode_video_with_pe(video["pe_video"][None].to(dev, dt), batch_size=64)
    return net.preprocess_conditions(clip, sync, pe, fu.encode_text([text]))


@torch.inference_mode()
def generate(engine: Engine, video: dict[str, torch.Tensor], *, seed: int, cfg: float = 4.5,
             w: float = 0.0, mirror_encoders=ENCODERS, text: str = "") -> torch.Tensor:
    """Returns (2, samples) float32 audio on CPU. text="" is ViSAudio's --video_only."""
    net, fm = engine.net, engine.fm
    rng = torch.Generator(device=engine.device).manual_seed(seed)
    with torch.amp.autocast("cuda", enabled=engine.amp, dtype=torch.bfloat16):
        cond = _conditions(engine, video, text)
        mirror = _conditions(engine, hflip(video, mirror_encoders), text) if w else None
        empty = net.get_empty_conditions(1)
        dev, dt = engine.features.device, engine.features.dtype
        # Same draw order as stock: left noise, then right noise, from one generator.
        x0_l = torch.randn(1, net.latent_seq_len, net.latent_dim, device=dev, dtype=dt, generator=rng)
        x0_r = torch.randn(1, net.latent_seq_len, net.latent_dim, device=dev, dtype=dt, generator=rng)

        def flow(t, x_l, x_r):
            t = t * torch.ones(len(x_l), device=x_l.device, dtype=x_l.dtype)
            c_l, c_r = net.predict_flow(x_l, x_r, t, cond)
            if cfg == 1.0:
                out_l, out_r = c_l, c_r
            else:
                e_l, e_r = net.predict_flow(x_l, x_r, t, empty)
                # Same expression as MMAudio.ode_wrapper, so w=0 is bit-identical.
                out_l = cfg * c_l + (1 - cfg) * e_l
                out_r = cfg * c_r + (1 - cfg) * e_r
            if w:
                m_l, m_r = net.predict_flow(x_l, x_r, t, mirror)
                out_l = out_l + w * (c_l - m_l)
                out_r = out_r + w * (c_r - m_r)
            return out_l, out_r

        x1_l, x1_r = fm.to_data(flow, x0_l, x0_r)
        x1_l, x1_r = net.unnormalize(x1_l, x1_r)
        fu = engine.features
        audio = torch.cat([fu.vocode(fu.decode(x1_l)), fu.vocode(fu.decode(x1_r))], dim=1)
    audio = audio[0].float().cpu()
    return audio[:, : round(engine.seq.duration * engine.seq.sampling_rate)]


@torch.inference_mode()
def check_matches_stock(engine: Engine, video_path, seed: int = 0, cfg: float = 4.5) -> bool:
    """First unit test from the brief: w = 0 must reproduce stock ViSAudio exactly."""
    from visaudio.eval_utils import generate as stock_generate

    video = load_video(engine, video_path)
    ours = generate(engine, video, seed=seed, cfg=cfg, w=0.0)

    def stock():
        rng = torch.Generator(device=engine.device).manual_seed(seed)
        with torch.amp.autocast("cuda", enabled=engine.amp, dtype=torch.bfloat16):
            return stock_generate(
                video["clip_video"][None], video["sync_video"][None], video["pe_video"][None],
                [""], feature_utils=engine.features, net=engine.net, fm=engine.fm, rng=rng,
                cfg_strength=cfg,
            )[0].float().cpu()[:, : ours.shape[1]]

    theirs = stock()
    diff = (ours - theirs).abs().max().item()
    print(f"max |ours - stock| = {diff:.3g}")
    if diff == 0:
        print("PASS: bit-identical")
        return True
    # Some GPU kernels are not bit-deterministic; measure stock against itself.
    floor = (stock() - theirs).abs().max().item()
    ok = diff <= floor
    print(f"max |stock - stock| = {floor:.3g}  ->  {'PASS (within GPU noise)' if ok else 'FAIL'}")
    return ok


def run_grid(engine: Engine, clips_dir, out_dir, *, seeds=(0, 1, 2, 3, 4), ws=(0.0,),
             cfg: float = 4.5, mirror_encoders=ENCODERS, tag: str = "") -> None:
    """For every clip x w x seed, generate original and flipped. Resumable: skips files
    that exist, so a Colab disconnect costs only the clip in progress.

    Layout: <out_dir>/<clip>/<cond>/{orig,flip}_s<seed>.flac, cond like "cfg4.5_w1.0".
    Clips ending in _flip.mp4 (from mirror.prep) are ignored; flipping happens here.
    """
    import soundfile as sf

    out = Path(out_dir)
    clips = sorted(p for p in Path(clips_dir).glob("*.mp4") if not p.stem.endswith("_flip"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({
        "seeds": list(seeds), "ws": list(ws), "cfg": cfg, "mirror_encoders": list(mirror_encoders),
        "num_steps": engine.fm.num_steps, "duration": engine.seq.duration, "amp_bf16": engine.amp,
        "gpu": torch.cuda.get_device_name(), "text": "", "tag": tag,
    }, indent=2))
    total = len(clips) * len(ws) * len(seeds) * 2
    done = 0
    torch.cuda.reset_peak_memory_stats()
    for clip in clips:
        video = load_video(engine, clip)
        versions = {"orig": video, "flip": hflip(video)}
        for w in ws:
            cond_dir = out / clip.stem / f"cfg{cfg}_w{w}{tag}"
            cond_dir.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                for name, v in versions.items():
                    done += 1
                    path = cond_dir / f"{name}_s{seed}.flac"
                    if path.exists():
                        continue
                    start = time.time()
                    audio = generate(engine, v, seed=seed, cfg=cfg, w=w,
                                     mirror_encoders=mirror_encoders)
                    sf.write(path, audio.T.numpy(), engine.seq.sampling_rate, subtype="PCM_24")
                    print(f"[{done}/{total}] {path.relative_to(out)}  {time.time() - start:.1f}s")
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"Done. Peak GPU memory: {peak:.1f} GiB")
