#!/usr/bin/env python
"""Why is every rendered target point cloud empty?

    scripts/spmem/py3db scripts/lyra/diagnose_depth.py

Runs the *inherited* VGGT lift on one cached Lyra keyframe set and on the
observed frame from the same step, and prints the intrinsic-derived depth scale
plus the resulting depth range for each.

The metric path builds the target point cloud with
``_masked_depth_to_world_pcd(..., depth_min=1e-6)``. If ``s_depth`` is large, the
scaled depth collapses below that floor, the point cloud comes back empty,
``rendered_bbox_3d`` is None, and both IoUs are hard 0.0 while chamfer silently
substitutes ``default_chamfer_from_gt``. That is exactly the signature observed:
299 detections, 299 empty point clouds.

Comparing the cached Lyra frame against the observed frame isolates the cause:
same lift, same intrinsics, only the pixels differ. If the observed frame lifts
fine and the generated one does not, the problem is that VGGT reads a different
focal length off Lyra's output, not that the lift is misconfigured.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402
from wm_baselines.world_model.dfot_vggt_model import (  # noqa: E402
    _as_tensor3x3,
    _depth_scale_from_intrinsics,
)


def load_vggt(device):
    ckpt = REPO / "checkpoints" / "vggt_spoc.pt"
    model = VGGT()
    # weights_only=True: this is the benchmark's own SPOC-finetuned VGGT
    # checkpoint from checkpoints/, but there is no reason to unpickle
    # arbitrary objects to read a state dict.
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd.get("state_dict", sd))
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[vggt] loaded {ckpt.name}  missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device).eval()


def lift(model, rgbs_255, K_gt, device, dtype=torch.bfloat16):
    """Replicates dfot_vggt_model._imagine_along_path's depth branch exactly."""
    from vggt.utils.load_fn import load_and_preprocess_images
    import tempfile
    from PIL import Image

    # _preprocess_images lives on the model class; reproduce it via the public
    # helper so this script does not depend on private methods.
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, r in enumerate(rgbs_255):
            p = f"{td}/f{i:03d}.png"
            Image.fromarray(r).save(p)
            paths.append(p)
        images = load_and_preprocess_images(paths).to(device)

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=dtype):
            tokens, ps_idx = model.aggregator(images[None])
        pose_enc = model.camera_head(tokens)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        K_est_seq = intrinsic.squeeze(0)
        s_depth = _depth_scale_from_intrinsics(
            K_est_seq, _as_tensor3x3(K_gt, device=intrinsic.device, dtype=intrinsic.dtype))
        depth_map, _ = model.depth_head(tokens, images[None], ps_idx)
        scaled = depth_map / s_depth
    return s_depth, depth_map, scaled, K_est_seq


def main() -> None:
    device = "cuda"
    model = load_vggt(device)

    gen_root = REPO / "outputs/lyra_gen/adapted1750/obj_comp"
    steps = sorted(glob.glob(str(gen_root / "*" / "step_*")))
    print(f"cached steps: {len(steps)}")

    from PIL import Image
    for step_dir in steps[:3]:
        step_dir = Path(step_dir)
        ep, st = step_dir.parent.name, step_dir.name
        npz = REPO / "outputs/spmem_inputs/obj_comp" / ep / f"{st}.npz"
        if not npz.exists():
            continue
        # allow_pickle: these .npz files are written by our own Phase A0 export
        # (scripts/spmem/export_spmem_inputs.py), not fetched from anywhere.
        d = np.load(npz, allow_pickle=True)
        K_gt = d["intrinsics"]
        if K_gt.ndim == 1:
            fx, fy, cx, cy = K_gt.tolist()[:4]
            K_gt = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        obs = d["rgb"]
        if obs.dtype != np.uint8:
            obs = np.clip(obs * 255 if obs.max() <= 1.5 else obs, 0, 255).astype(np.uint8)

        kfs = sorted(glob.glob(str(step_dir / "keyframe_*.png")),
                     key=lambda p: int(p.split("_")[-1][:-4]))
        gen = [np.asarray(Image.open(f).convert("RGB")) for f in kfs]

        print(f"\n=== {ep} / {st}   K_gt fx={K_gt[0,0]:.1f} fy={K_gt[1,1]:.1f} "
              f"cx={K_gt[0,2]:.1f} cy={K_gt[1,2]:.1f} ===")
        for name, rgbs in (("OBSERVED (1 frame)", [obs]), (f"GENERATED ({len(gen)} kf)", gen)):
            s, raw, scaled, K_est = lift(model, rgbs, K_gt, device)
            r, sc = raw.float(), scaled.float()
            print(f"  {name}")
            print(f"    s_depth        : {float(s):.6g}")
            print(f"    K_est fx (mean): {float(K_est[..., 0, 0].float().mean()):.2f}")
            print(f"    raw depth      : min={r.min():.4g} med={r.median():.4g} max={r.max():.4g}")
            print(f"    scaled depth   : min={sc.min():.4g} med={sc.median():.4g} max={sc.max():.4g}")
            print(f"    frac <= 1e-6   : {(sc <= 1e-6).float().mean().item():.4f}   <- 1.0 means empty pcd")


if __name__ == "__main__":
    main()
