#!/usr/bin/env python3
"""Download Tinker checkpoints (LoRA adapters) to checkpoints_tinker/<tag>/.

Same flow as tinker_cookbook.weights.download, but does NOT renew the TTL of the temporary
export (that call needs the Project Manager role, which this shared class key lacks) and
does not try to delete it (also Project-Manager only; it expires on its own after 1 h).

  python scripts/tinker_download.py --watch      # poll runs_tinker/qwen3-8b/*_student/{checkpoints,states}.json
  python scripts/tinker_download.py --path tinker://... --tag name
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tinker
from tinker_cookbook.weights import _download as D
import pyrage as _pyrage  # noqa: F401  (dependency of tinker_cookbook.weights)

OUT = ROOT / "checkpoints_tinker"
RUNS = ROOT / "runs_tinker" / "qwen3-8b"


def download(path: str, out: Path):
    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    from tinker_cookbook.weights._download import _pyrage as pr
    ident = pr.x25519.Identity.generate()
    tcl = sc.create_training_client_from_state(path, user_metadata={"created_by": "tinker_download.py"}).result()
    exp = tcl.save_weights_external("download", ttl_seconds=3600,
                                    age_encryption_recipients=[str(ident.to_public())]).result().path
    D._download_external_weights(rc, exp, out, renew_ttl_seconds=None, decrypt_key=str(ident))
    try:
        sc.close("success").result()
    except Exception:
        pass
    return exp


def size(p: Path):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def fetch(tag, path):
    out = OUT / tag
    if (out / ".done").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            exp = download(path, out)
            (out / ".done").write_text(json.dumps({"tinker_path": path, "export": exp, "bytes": size(out)}))
            files = {f.name: f.stat().st_size for f in out.iterdir() if f.is_file() and not f.name.startswith(".")}
            print(f"OK {tag} {size(out)/1e6:.1f} MB {files}", flush=True)
            return
        except Exception as e:
            print(f"FAIL {tag} attempt {attempt}: {e!r}", flush=True)
            if "402" in repr(e) or "billing" in repr(e).lower():
                print("BILLING BLOCK", flush=True); sys.exit(3)
            time.sleep(10)


def inventory():
    items = []
    for d in sorted(RUNS.glob("*_student")):
        for fn, key, kind in (("checkpoints.json", "sampler_path", "sampler"), ("states.json", "state_path", "state")):
            f = d / fn
            if f.exists():
                for c in json.loads(f.read_text()):
                    suffix = f"ep{c['epoch']}" if kind == "sampler" else f"state_s{c['step']}"
                    items.append((kind, f"{d.name}_{suffix}", c[key]))
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true")
    p.add_argument("--path"); p.add_argument("--tag")
    p.add_argument("--kinds", default="sampler", help="comma list: sampler,state")
    p.add_argument("--expect", type=int, default=0, help="stop watching when this many sampler ckpts done")
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.path:
        fetch(a.tag, a.path); return
    kinds = set(a.kinds.split(","))
    while True:
        inv = inventory()
        (OUT / "inventory.json").write_text(json.dumps([{"kind": k, "tag": t, "tinker_path": p} for k, t, p in inv], indent=2))
        for k, t, pth in inv:
            if k in kinds:
                fetch(t, pth)
        done = sum((OUT / t / ".done").exists() for k, t, _ in inv if k == "sampler")
        if not a.watch or (a.expect and done >= a.expect):
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
