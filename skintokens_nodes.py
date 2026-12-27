import os
import uuid
from pathlib import Path

import folder_paths

from skintokens_runner import SkinTokensError, ensure_workspace, rig_mesh


MESH_EXTENSIONS = {".glb", ".gltf", ".obj", ".fbx"}
OUTPUT_SUBDIR = "skintokens"


def _input_mesh_files():
    base = Path(folder_paths.get_input_directory())
    return sorted(
        p.relative_to(base).as_posix()
        for p in base.rglob("*")
        if p.suffix.lower() in MESH_EXTENSIONS
    )


def _resolve_mesh(model_file):
    path = model_file.strip()
    if not path:
        raise ValueError("No mesh selected")
    if not os.path.isabs(path):
        path = folder_paths.get_annotated_filepath(path)
    if not os.path.exists(path):
        raise ValueError(f"Mesh file not found: {model_file}")
    return path

class SkinTokensGLBLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_file": (["none"] + _input_mesh_files(), {"mesh_upload": True}),
            },
            "optional": {
                "path": ("STRING", {
                    "default": "",
                    "tooltip": "Direct path to a mesh file; overrides the picker above when set",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("model_file",)
    FUNCTION = "load"
    CATEGORY = "SkinTokens"

    @classmethod
    def _chosen(cls, model_file, path):
        return (path or "").strip() or (None if model_file == "none" else model_file)

    @classmethod
    def IS_CHANGED(cls, model_file, path="", **kwargs):
        chosen = cls._chosen(model_file, path)
        if not chosen:
            return ""
        try:
            return os.path.getmtime(_resolve_mesh(chosen))
        except (ValueError, OSError):
            return ""

    @classmethod
    def VALIDATE_INPUTS(cls, model_file, path=""):
        chosen = cls._chosen(model_file, path)
        if not chosen:
            return "No mesh selected"
        if os.path.exists(chosen):
            return True
        if not os.path.isabs(chosen) and folder_paths.exists_annotated_filepath(chosen):
            return True
        return f"Invalid mesh file: {chosen}"

    def load(self, model_file, path=""):
        chosen = self._chosen(model_file, path)
        if not chosen:
            raise ValueError("No mesh selected")
        return (_resolve_mesh(chosen),)


class SkinTokensModelDownloader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("skintokens_model",)
    FUNCTION = "download"
    CATEGORY = "SkinTokens"

    def download(self):
        return (ensure_workspace(),)


class SkinTokensAutoRig:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_file": ("STRING", {
                    "default": "",
                    "forceInput": True,
                    "tooltip": "Mesh to rig, from the SkinTokens GLB Loader",
                }),
                "skintokens_model": ("STRING", {
                    "default": "",
                    "tooltip": "SkinTokens workspace from the Model Downloader node; "
                               "leave empty to auto-download into this pack's folder",
                }),
                "top_k": ("INT", {"default": 5, "min": 1, "max": 200, "step": 1}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.1, "max": 1.0, "step": 0.01}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 2.0, "step": 0.05}),
                "repetition_penalty": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 3.0, "step": 0.1}),
                "num_beams": ("INT", {"default": 10, "min": 1, "max": 20, "step": 1}),
                "use_skeleton": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Keep the skeleton already present in the mesh, generate skin only",
                }),
                "use_transfer": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Re-export the original mesh so textures and scale are preserved",
                }),
                "use_postprocess": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Voxel-based skin postprocessing",
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("model_file",)
    FUNCTION = "rig"
    CATEGORY = "SkinTokens"
    OUTPUT_NODE = True

    def rig(self, model_file, skintokens_model, top_k, top_p, temperature,
            repetition_penalty, num_beams, use_skeleton, use_transfer, use_postprocess):
        src = _resolve_mesh(model_file)
        workspace = skintokens_model.strip() or ensure_workspace()
        if not os.path.exists(os.path.join(workspace, "demo.py")):
            raise SkinTokensError(f"Invalid SkinTokens workspace: {workspace}")

        stem = Path(src).stem
        out_name = f"{stem}_{uuid.uuid4().hex[:8]}_rigged.glb"
        out_rel = f"{OUTPUT_SUBDIR}/{out_name}"
        out_abs = os.path.join(folder_paths.get_output_directory(), OUTPUT_SUBDIR, out_name)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)

        params = {
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
            "num_beams": num_beams,
            "use_skeleton": use_skeleton,
            "use_transfer": use_transfer,
            "use_postprocess": use_postprocess,
        }
        rig_mesh(src, out_abs, params)
        # Preview3D resolves the string as [subfolder/]filename inside the output directory
        return {"ui": {"result": [out_rel]}, "result": (out_rel,)}


NODE_CLASS_MAPPINGS = {
    "SkinTokensGLBLoader": SkinTokensGLBLoader,
    "SkinTokensModelDownloader": SkinTokensModelDownloader,
    "SkinTokensAutoRig": SkinTokensAutoRig,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SkinTokensGLBLoader": "SkinTokens GLB Loader",
    "SkinTokensModelDownloader": "SkinTokens Model Downloader",
    "SkinTokensAutoRig": "SkinTokens Auto-Rig",
}
