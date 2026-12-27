"""Persistent warm worker subprocess for OpenBlender-SkinTokens-CRT.

Keeps `bpy_server_entry.py` and the SkinTokens/Qwen3/SkinVAE models loaded in memory
across consecutive rig jobs so repeat runs skip ~20-35s of cold startup.
Protocol:
  - Noisy model/tqdm stdout is redirected to stderr.
  - Original stdout carries strictly one-line JSON responses:
      startup:  {"ready": true}  or  {"ready": false, "error": "..."}
      per-job:  {"ok": true}     or  {"ok": false, "error": "..."}
  - Requests arrive as one-line JSON on stdin:
      {"cmd": "rig", "input": "...", "output": "...", "params": {...}}
      {"cmd": "quit"}
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path


def _emit(proto_out, payload: dict) -> None:
    proto_out.write(json.dumps(payload) + "\n")
    proto_out.flush()


def main() -> int:
    proto_out = sys.stdout
    sys.stdout = sys.stderr

    if len(sys.argv) < 3:
        _emit(proto_out, {"ready": False, "error": "Usage: skintokens_worker.py <workspace> <model_ckpt>"})
        return 2

    workspace = os.path.abspath(sys.argv[1])
    model_ckpt = os.path.abspath(sys.argv[2])
    if workspace not in sys.path:
        sys.path.insert(0, workspace)
    os.chdir(workspace)

    server_proc = None
    try:
        import demo
        import torch

        server_proc = demo.start_bpy_server()
        demo.wait_for_bpy_server()
        demo.load_model(model_ckpt, None)
        _emit(proto_out, {"ready": True})

        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except Exception as exc:
                _emit(proto_out, {"ok": False, "error": f"Invalid JSON request: {exc}"})
                continue

            cmd = req.get("cmd")
            if cmd == "quit":
                _emit(proto_out, {"ok": True})
                break
            if cmd != "rig":
                _emit(proto_out, {"ok": False, "error": f"Unknown command: {cmd!r}"})
                continue

            try:
                in_path = Path(req["input"]).resolve()
                out_path = Path(req["output"]).resolve()
                params = req.get("params") or {}
                demo.run_rig(
                    [in_path],
                    int(params["top_k"]),
                    float(params["top_p"]),
                    float(params["temperature"]),
                    float(params["repetition_penalty"]),
                    int(params["num_beams"]),
                    bool(params["use_skeleton"]),
                    bool(params["use_transfer"]),
                    bool(params["use_postprocess"]),
                    [out_path],
                    model_ckpt,
                    None,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _emit(proto_out, {"ok": True})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                _emit(proto_out, {"ok": False, "error": str(exc)})
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        _emit(proto_out, {"ready": False, "error": str(exc)})
        return 1
    finally:
        if server_proc is not None:
            try:
                server_proc.terminate()
                server_proc.wait(timeout=5)
            except Exception:
                try:
                    server_proc.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
