# OpenBlender-SkinTokens (CRT)

ComfyUI wrapper for [SkinTokens / TokenRig](https://github.com/VAST-AI-Research/SkinTokens)
(VAST-AI-Research): unified autoregressive auto-rigging. Feed it a mesh, get back a rigged
`.glb` with a full skeleton hierarchy and skinning weights.

## Nodes

| Node | Description |
| --- | --- |
| **SkinTokens GLB Loader** | Picks a `.glb` / `.gltf` / `.obj` / `.fbx` from the input folder (with upload button), or takes a direct file path via the optional `path` string, and outputs the absolute path as `model_file`. |
| **SkinTokens Model Downloader** | One-click setup: downloads the SkinTokens source, both checkpoints (`articulation_xl_quantization_256_token_4`, `skin_vae_2_10_32768`) from HuggingFace and the Qwen3-0.6B config. Outputs the workspace path. |
| **SkinTokens Auto-Rig** | Runs TokenRig on the input mesh and outputs `model_file`, a path relative to the ComfyUI output directory, ready for the native **Preview3D** node. |

Example graph:

```
GLB Loader -> Auto-Rig -> Preview3D
Model Downloader /      (optional wire)
```

The rigged file is written to `ComfyUI/output/skintokens/<name>_rigged.glb`.
Re-running the same input overwrites the previous result.

## Installation

1. Install requirements into the ComfyUI environment:

   ```
   pip install -r requirements.txt
   ```

2. Restart ComfyUI. The first `Auto-Rig` or `Model Downloader` execution downloads
   ~4 GB of checkpoints into `custom_nodes/OpenBlender-SkinTokens-CRT/SkinTokens/`.

   No flash-attn needed: the pack patches SkinTokens to run all attention through
   PyTorch SDPA at download time.

## Notes

- NVIDIA GPU with at least 14 GB VRAM (upstream requirement).
- Inference runs in a separate process using ComfyUI's own Python; progress is streamed to
  the console. The model reloads per run, so each rig takes a while.
- Python 3.11+ recommended (matches upstream; `bpy>=4.2` resolves to a matching wheel).
- The optional `use_postprocess` (voxel skin) needs `open3d`, which has no wheels for
  Python 3.13 — leave it off there, or install open3d on Python 3.11/3.12.
- On the embedded Windows portable, the pack shims SkinTokens' entry scripts at download
  time because its `_pth` config omits script directories from `sys.path`.
