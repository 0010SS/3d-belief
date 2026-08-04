#!/usr/bin/env python
"""Which obj_comp episodes still need to be evaluated, and which are truncated.

    python scripts/lyra/eval_status.py            # human summary
    python scripts/lyra/eval_status.py --indices  # comma-separated indices, for sharding

Why this exists rather than just testing for the trace directory: the rollout
workspace wraps each episode in a bare ``except: continue`` that *still calls
save()*, so a transient Gemini 503 leaves a perfectly well-formed episode
directory containing a ``final_log.json`` and a partial run of metrics files.

That is not a cosmetic problem. ``obj_comp_metrics.py:_discover_metric_files``
keeps an episode based on its **last** ``metrics_*.json`` and averages over the
files it kept, so a truncated episode is scored at whatever step it happened to
die on. A 503 storm would therefore not fail loudly -- it would quietly produce
a plausible table computed over the wrong steps.

So completeness is defined against the Phase A0 export, which is the authority
on how many steps an episode has: an episode is done iff it has exactly as many
``metrics_*.json`` files as it has exported ``step_*.npz`` files. The rollout and
the export both terminate on the same ``task_manager.is_done()`` in an open-loop
benchmark, so those counts must agree.
"""
import argparse
import glob
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="outputs/spmem_inputs/obj_comp")
    ap.add_argument("--trace", default="outputs/spoc_obj_completion_lyra2_vggt")
    ap.add_argument("--gen", default="outputs/lyra_gen/adapted1750/obj_comp")
    ap.add_argument("--indices", action="store_true",
                    help="print only the comma-separated incomplete indices")
    ap.add_argument("--no-gen-check", action="store_true",
                    help="skip the cached-generation check; required for rows "
                         "whose generator runs live (e.g. DFoT-VGGT), which have "
                         "no keyframe cache to compare against")
    args = ap.parse_args()

    export, trace, gen = (REPO / args.export, REPO / args.trace, REPO / args.gen)

    done, todo, partial, ungenerated = [], [], [], []
    for ep_dir in sorted(p for p in export.iterdir() if p.is_dir()):
        ep = ep_dir.name
        idx = int(ep.split("_")[0])
        want = len(glob.glob(str(ep_dir / "step_*.npz")))
        if not want:
            continue
        # strict-mode replay will refuse an ungenerated step, so an episode
        # missing generations can never complete -- surface it rather than
        # retrying it forever.
        if not args.no_gen_check:
            have_gen = len(glob.glob(str(gen / ep / "step_*" / "keyframe_0.png")))
            if have_gen < want:
                ungenerated.append((idx, ep, have_gen, want))
                continue
        have = len(glob.glob(str(trace / ep / "trace" / "metrics" / "metrics_*.json")))
        if have == want:
            done.append(idx)
        elif have == 0:
            todo.append(idx)
        else:
            partial.append((idx, have, want))

    incomplete = sorted(todo + [p[0] for p in partial])
    if args.indices:
        print(",".join(str(i) for i in incomplete))
        return

    total = len(done) + len(incomplete) + len(ungenerated)
    print(f"episodes: {total}")
    print(f"  complete    : {len(done)}")
    print(f"  not started : {len(todo)}")
    print(f"  TRUNCATED   : {len(partial)}   <- would be scored at the wrong step")
    for idx, have, want in partial[:12]:
        print(f"      ep {idx}: {have}/{want} metrics")
    if ungenerated:
        print(f"  UNGENERATED : {len(ungenerated)}  <- cannot complete; generation missing")
        for idx, ep, have, want in ungenerated[:12]:
            print(f"      ep {idx} ({ep}): {have}/{want} generated")


if __name__ == "__main__":
    main()
