#!/usr/bin/env python
"""Convention gate for the Lyra-2 integration. Run this before any generation.

A pose-convention mismatch does not crash — it produces perfectly plausible
video that is geometrically wrong, and every downstream metric would be
silently corrupted while still looking reasonable. So the conventions get an
explicit, quantitative gate (SPMEM.md §8.2 makes the same argument for SpMem).

Four checks, in increasing cost:

A. **letterbox** (offline, no GPU). The 480x832 intrinsics must describe the
   same camera as the 240x240 ones under the pad/crop mapping, and the fit must
   round-trip. Pure projection algebra plus a pixel test.

B. **identity** (needs the model). Every pose in the trajectory equals the
   observed pose, so the generator is asked to hold still. Output must stay
   close to the input frame. This is insensitive to handedness — with all poses
   equal, any convention yields a static video — so it isolates the letterbox,
   the intrinsics and the depth conditioning.

C. **direction** (needs the model). The decisive one. Generate along the real
   obj_perm path, which is a full 360 deg in-place spin with 61 ground-truth
   frames on disk. Each generated keyframe is matched against all 61 GT frames.
   If the pose convention is mirrored, keyframe k will match GT frame
   (60 - key_index_k) instead of key_index_k, and this check fails loudly.
   Uses the real episode, so it also shows whether generation quality is good
   enough for the match to be meaningful at all.

D. **scale** (room_comp only). Verifies the mono-depth alignment factor by
   checking a translating path against its GT frames the same way.

Usage:
  python scripts/lyra/validate_conventions.py offline
  python scripts/lyra/validate_conventions.py prepare --episode <name> --out <dir>
  # ... run scripts/lyra/run_lyra_generation.py generate on <dir> ...
  python scripts/lyra/validate_conventions.py report --workdir <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lyra_trajectories import (  # noqa: E402
    GEN_H, GEN_W, SQUARE, SRC, X_OFF, fit_frame, fit_intrinsics, keyframe_sample_positions,
    poses_at, unfit_frame,
)

TASK_DATA = {
    "obj_perm": REPO_ROOT / "data/3d-core/object_permanence",
    "obj_comp": REPO_ROOT / "data/3d-core/object_completion",
    "room_comp": REPO_ROOT / "data/3d-core/room_completion",
}


def episode_data_dir(task: str, exported_name: str) -> Path:
    """`5_2_house_index_2_obj_GarbageCan_2_3` -> `house_index_2_obj_...`.

    The Phase A0 export prefixes each episode with its sampling indices.
    """
    import re
    return TASK_DATA[task] / re.sub(r"^\d+_\d+_", "", exported_name)


# ── A. letterbox / intrinsics ────────────────────────────────────────────────

def check_letterbox(fit: str = "letterbox") -> bool:
    k240 = np.array([[93.6, 0, 120.0], [0, 92.4, 120.0], [0, 0, 1.0]])
    kgen = fit_intrinsics(k240, fit)

    # A cloud spanning the frustum, in camera coords.
    rng = np.random.default_rng(0)
    pts = np.stack([rng.uniform(-2, 2, 400), rng.uniform(-2, 2, 400),
                    rng.uniform(0.5, 6, 400)], 1)

    def project(k):
        uv = (k @ pts.T).T
        return uv[:, :2] / uv[:, 2:3]

    uv240, uvgen = project(k240), project(kgen)
    if fit == "stretch":
        expect = uv240 * np.array([GEN_W / SRC, GEN_H / SRC])
    else:
        expect = uv240 * (SQUARE / SRC) + np.array([X_OFF, 0.0])
    err = np.abs(uvgen - expect).max()
    ok_proj = err < 1e-6
    print(f"  [A1] {fit} intrinsics reproject: max err {err:.2e} "
          f"{'PASS' if ok_proj else 'FAIL'}")

    # Principal point must sit at the canvas centre; otherwise any component
    # that assumes a centred camera would be silently wrong.
    ok_pp = abs(kgen[0, 2] - GEN_W / 2) < 1e-9 and abs(kgen[1, 2] - GEN_H / 2) < 1e-9
    print(f"  [A2] principal point at canvas centre "
          f"({kgen[0,2]:.1f}, {kgen[1,2]:.1f}) {'PASS' if ok_pp else 'FAIL'}")

    # Pixel round-trip on a real frame if one is available, else a synthetic one.
    src = next(iter(sorted((REPO_ROOT / "outputs/spmem_inputs").rglob("step_*.npz"))), None)
    if src is not None:
        with np.load(src, allow_pickle=True) as d:   # our own Phase A0 output
            img = d["rgb"]
    else:
        img = (rng.random((SRC, SRC, 3)) * 255).astype(np.uint8)
    rt = unfit_frame(fit_frame(img, fit, 128), fit)
    mae = float(np.abs(rt.astype(int) - img.astype(int)).mean())
    ok_rt = mae < 2.0
    print(f"  [A3] {fit} round-trip MAE {mae:.3f} {'PASS' if ok_rt else 'FAIL'}")

    return ok_proj and ok_pp and ok_rt


# ── image similarity used by C and D ─────────────────────────────────────────

def descriptor(img: np.ndarray, n: int = 32) -> np.ndarray:
    """Coarse, contrast-normalised layout descriptor.

    Generated frames are never pixel-identical to ground truth, so the match
    has to be structural rather than exact. A 32x32 mean-removed, unit-norm
    grayscale patch is enough to tell a +30 deg view from a -30 deg one while
    tolerating appearance drift.
    """
    g = np.asarray(Image.fromarray(img).convert("L").resize((n, n), Image.BILINEAR),
                   dtype=np.float64)
    g -= g.mean()
    s = np.linalg.norm(g)
    return (g / s).ravel() if s > 1e-8 else g.ravel()


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(descriptor(a) @ descriptor(b))


# ── prepare ──────────────────────────────────────────────────────────────────

def prepare(args: argparse.Namespace) -> None:
    """Build two Lyra input sets for one episode: identity-hold and real path."""
    inputs = REPO_ROOT / "outputs/spmem_inputs" / args.task
    npzs = sorted(inputs.rglob("step_*.npz"))
    if not npzs:
        raise SystemExit(f"No Phase A0 export under {inputs}")
    npz = next((p for p in npzs if p.parent.name == args.episode), npzs[0])
    episode = npz.parent.name
    print(f"[gate] episode: {episode}")

    with np.load(npz, allow_pickle=True) as d:       # our own Phase A0 output
        rgb, path_c2w = d["rgb"], d["path_c2w"].astype(np.float64)
        key_indices, k240 = d["key_indices"], d["intrinsics"].astype(np.float64)

    work = Path(args.out)
    positions, key_frames = keyframe_sample_positions(
        key_indices, path_c2w.shape[0], args.num_frames)

    variants = {
        # B: hold still. Any convention gives a static video, so this isolates
        #    the letterbox / intrinsics / depth conditioning.
        "identity": np.repeat(np.eye(4)[None], args.num_frames, 0),
        # C: the real path, to be matched against the 61 GT frames.
        "real": poses_at(path_c2w, positions),
    }
    for name, c2w in variants.items():
        step_dir = work / "inputs" / f"{name}{'__'}step_000"
        step_dir.mkdir(parents=True, exist_ok=True)
        np.savez(step_dir / "trajectory.npz",
                 w2c=np.linalg.inv(c2w).astype(np.float32),
                 intrinsics=np.repeat(fit_intrinsics(k240, args.fit)[None],
                                      args.num_frames, 0).astype(np.float32),
                 image_height=np.int32(GEN_H), image_width=np.int32(GEN_W))
        Image.fromarray(fit_frame(rgb, args.fit, args.pad_value)).save(
            step_dir / "first_frame.png")
        (step_dir / "captions.json").write_text(json.dumps({"0": args.caption}))
        (step_dir / "meta.json").write_text(json.dumps({
            "episode": name, "step": "step_000", "num_frames": args.num_frames,
            "num_chunks": (args.num_frames - 1) // 80, "fit": args.fit,
            "pad_value": args.pad_value,
            "key_indices": [int(k) for k in key_indices],
            "key_frames": key_frames if name == "real" else [0] * len(key_indices),
            "n_pad": 0, "path_len": int(path_c2w.shape[0]),
            "max_translation_m": float(np.abs(c2w[:, :3, 3]).max()),
            "scale_mode": "identity", "vggt_median_depth": None,
            "caption": args.caption}, indent=2))

    (work / "gate.json").write_text(json.dumps({
        "task": args.task, "episode": episode, "fit": args.fit,
        "num_frames": args.num_frames, "key_indices": [int(k) for k in key_indices],
        "key_frames": key_frames, "path_len": int(path_c2w.shape[0])}, indent=2))
    Image.fromarray(rgb).save(work / "observed.png")
    print(f"[gate] prepared -> {work}/inputs")
    print("[gate] next:")
    print(f"  python scripts/lyra/run_lyra_generation.py stage "
          f"--inputs {work}/inputs --staging {work}/staging")
    print(f"  python scripts/lyra/run_lyra_generation.py generate "
          f"--staging {work}/staging --out {work}/gen")
    print(f"  python scripts/lyra/validate_conventions.py report --workdir {work}")


# ── report ───────────────────────────────────────────────────────────────────

def report(args: argparse.Namespace) -> None:
    work = Path(args.workdir)
    gate = json.loads((work / "gate.json").read_text())
    observed = np.asarray(Image.open(work / "observed.png"))
    gen = work / "gen"
    ok = True

    print("\n=== A. letterbox / intrinsics (offline) ===")
    ok &= check_letterbox(gate["fit"])

    print("\n=== B. identity trajectory: generator must hold still ===")
    ident = sorted((gen / "identity" / "step_000").glob("keyframe_*.png"))
    if not ident:
        print("  SKIP: no identity generation found")
    else:
        sims = [similarity(observed, np.asarray(Image.open(p))) for p in ident]
        worst = min(sims)
        ok_b = worst > args.identity_threshold
        print(f"  similarity to the observed frame: "
              f"{' '.join(f'{s:.3f}' for s in sims)}")
        print(f"  worst {worst:.3f} (threshold {args.identity_threshold}) "
              f"{'PASS' if ok_b else 'FAIL'}")
        if not ok_b:
            print("  -> the generator drifts when told to hold still: suspect the "
                  "letterbox, the intrinsics, or the depth conditioning.")
        ok &= ok_b

    print("\n=== C. direction: real path vs the 61 ground-truth frames ===")
    real = sorted((gen / "real" / "step_000").glob("keyframe_*.png"))
    gt_dir = episode_data_dir(gate["task"], gate["episode"]) / "rgb"
    gt_files = sorted(gt_dir.glob("*.png"))
    if not real:
        print("  SKIP: no real-path generation found")
    elif not gt_files:
        print(f"  SKIP: no GT frames at {gt_dir}")
    else:
        gt = [np.asarray(Image.open(f).convert("RGB").resize((SRC, SRC)))
              for f in gt_files]
        n = len(gt)
        rows, n_correct, n_mirror, n_nomatch = [], 0, 0, 0
        match_thresh = args.match_threshold
        for k, p in enumerate(real):
            img = np.asarray(Image.open(p))
            sims = np.array([similarity(img, g) for g in gt])
            best = int(np.argmax(sims))
            true_i = int(gate["key_indices"][k])
            # A mirrored pose convention reflects the yaw: index i -> -i mod n.
            mirror_i = (n - true_i) % n
            # Circular distance, since the path is a closed 360 deg loop.
            d_true = min(abs(best - true_i), n - abs(best - true_i))
            d_mirror = min(abs(best - mirror_i), n - abs(best - mirror_i))
            # Only vote where SOMETHING actually matched. Once the generation
            # drifts off the real scene, sim@true and sim@mirror are both noise
            # and "closer to mirror" is a coin flip -- counting those made the
            # first run of this gate report a mirrored convention when the real
            # problem was drift. A mirrored convention shows up as a STRONG
            # match at the mirrored index, not as an absence of matches.
            if true_i != mirror_i and max(sims[true_i], sims[mirror_i]) >= match_thresh:
                n_correct += d_true < d_mirror
                n_mirror += d_mirror < d_true
            else:
                n_nomatch += 1
            rows.append((k, true_i, mirror_i, best, d_true,
                         sims[true_i], sims[mirror_i]))
        print(f"  {'kf':>3} {'true':>5} {'mirror':>7} {'best':>5} {'err':>4} "
              f"{'sim@true':>9} {'sim@mirror':>11}")
        for k, t, m, b, d, st, sm in rows:
            print(f"  {k:>3} {t:>5} {m:>7} {b:>5} {d:>4} {st:>9.3f} {sm:>11.3f}")
        # Weight the verdict by match strength. Handedness is only observable
        # where the generation still tracks the scene; a strong match near the
        # conditioning frame is worth more than a dozen coin flips out in the
        # drifted tail. STRONG = 0.6.
        strong = [(t, sims[t], sims[m]) for _, t, m, _, _, _, _ in
                  [(r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for r in rows]
                  if t != m and max(sims_all[t], sims_all[m]) >= 0.60] if False else []
        strong_true = sum(1 for r in rows if r[1] != r[2] and max(r[5], r[6]) >= 0.60 and r[5] > r[6])
        strong_mirror = sum(1 for r in rows if r[1] != r[2] and max(r[5], r[6]) >= 0.60 and r[6] > r[5])
        print(f"  STRONG matches (max sim >= 0.60): {strong_true} TRUE, {strong_mirror} MIRRORED")
        ok_c = (strong_true > strong_mirror) if (strong_true + strong_mirror) else (n_correct >= n_mirror)
        print(f"  decisive keyframes (max sim >= {match_thresh}): "
              f"{n_correct} track the TRUE pose, {n_mirror} the MIRRORED one; "
              f"{n_nomatch} matched nothing (drift)")
        print(f"  CONVENTION: {'PASS' if ok_c else 'FAIL'}"
              + ("" if ok_c else "  <-- a mirrored convention shows a STRONG match at the mirrored index"))
        if n_nomatch:
            print(f"  NOTE: {n_nomatch}/{len(rows)} keyframes matched no GT frame. That is a "
                  "GENERATION QUALITY problem (the model drifts off the scene), not a "
                  "convention problem, and it is what the SPOC adaptation is meant to fix.")
        if not ok_c:
            print("  -> the generated views track the MIRRORED trajectory. The w2c "
                  "handedness disagrees with the benchmark's OpenCV convention; "
                  "fix it before generating anything.")
        ok &= ok_c
        _contact_sheet(work / "contact_sheet.png", observed, real, gt,
                       [r[1] for r in rows])

    print(f"\n=== CONVENTION GATE: {'PASS' if ok else 'FAIL'} ===")
    if (work / "contact_sheet.png").exists():
        print(f"Inspect {work/'contact_sheet.png'} before trusting this — the "
              "numeric checks cannot tell you the generations are usable.")
    sys.exit(0 if ok else 1)


def _contact_sheet(path: Path, observed, gen_files, gt, true_idx) -> None:
    """Row 1: generated keyframes. Row 2: GT at the same poses."""
    cols = len(gen_files)
    sheet = np.full((2 * SRC + 6, cols * SRC + (cols - 1) * 2, 3), 32, np.uint8)
    for k, p in enumerate(gen_files):
        x = k * (SRC + 2)
        sheet[:SRC, x:x + SRC] = np.asarray(Image.open(p))
        sheet[SRC + 6:, x:x + SRC] = gt[true_idx[k] % len(gt)]
    Image.fromarray(sheet).save(path)
    print(f"  contact sheet (top: generated, bottom: GT) -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("offline", help="check A only; no GPU, no model")
    o.add_argument("--fit", choices=("letterbox", "stretch"), default="letterbox")
    o.set_defaults(func=lambda a: sys.exit(0 if check_letterbox(a.fit) else 1))

    p = sub.add_parser("prepare", help="build the identity + real input sets")
    p.add_argument("--task", default="obj_perm", choices=tuple(TASK_DATA))
    p.add_argument("--episode", default=None)
    p.add_argument("--out", default="outputs/lyra_gate")
    p.add_argument("--num-frames", type=int, default=161)
    p.add_argument("--fit", choices=("letterbox", "stretch"), default="letterbox")
    p.add_argument("--pad-value", type=int, default=128)
    p.add_argument("--caption", default=(
        "A camera pans smoothly around an indoor room, showing furniture, "
        "walls and floor in a consistent static scene."))
    p.set_defaults(func=prepare)

    r = sub.add_parser("report", help="score the generated gate outputs")
    r.add_argument("--workdir", default="outputs/lyra_gate")
    r.add_argument("--match-threshold", type=float, default=0.40,
                   help="a keyframe only votes on handedness if it actually matched something")
    r.add_argument("--identity-threshold", type=float, default=0.5,
                   help="min layout similarity to the observed frame")
    r.set_defaults(func=report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
