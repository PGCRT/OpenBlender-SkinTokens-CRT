import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

PACK_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.join(PACK_DIR, "SkinTokens")

HF_REPO_ID = "VAST-AI/SkinTokens"
MODEL_CKPT = "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt"
CHECKPOINTS = (
    MODEL_CKPT,
    "experiments/skin_vae_2_10_32768/last.ckpt",
)
LLM_REPO_ID = "Qwen/Qwen3-0.6B"
REPO_ZIP_URL = "https://codeload.github.com/VAST-AI-Research/SkinTokens/zip/refs/heads/main"


class SkinTokensError(RuntimeError):
    pass


def _code_ready():
    return all(os.path.exists(os.path.join(WORKSPACE, f)) for f in ("demo.py", os.path.join("src", "model", "tokenrig.py")))


def ensure_workspace():
    if not _code_ready():
        _download_code()
    _make_entry_scripts()
    _patch_bpy_spawn()
    _patch_attention()
    _download_models()
    return WORKSPACE


def _make_entry_scripts():
    # The embedded python's ._pth config omits script directories from sys.path,
    # so upstream scripts cannot find their own "src" package without a shim.
    template = (
        "import os, sys, runpy\n"
        "root = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, root)\n"
        "runpy.run_path(os.path.join(root, %s), run_name='__main__')\n"
    )
    for name in ("demo_entry.py", "bpy_server_entry.py"):
        target = os.path.join(WORKSPACE, name)
        with open(target, "w", encoding="utf-8") as f:
            f.write(template % repr(name.replace("_entry.py", ".py")))


def _patch_bpy_spawn():
    path = os.path.join(WORKSPACE, "demo.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if "bpy_server_entry.py" in src:
        return
    needle = 'args=[sys.executable, "bpy_server.py"]'
    if needle not in src:
        raise SkinTokensError("Could not patch SkinTokens demo.py: spawn line not found")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src.replace(needle, 'args=[sys.executable, "bpy_server_entry.py"]'))


_FA_IMPORT_BLOCK = """try:
    from flash_attn_interface import flash_attn_func # type: ignore
except Exception as e:
    from flash_attn.flash_attn_interface import flash_attn_func as _flash_attn_func
    def flash_attn_func(*args, **kwargs):
        res = _flash_attn_func(*args, **kwargs)
        return res, None
"""

_SDPA_FA_SHIM = """# ComfyUI-SkinTokens: SDPA replaces flash-attn
def flash_attn_func(q, k, v, causal=False, **kwargs):
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal)
    return out.transpose(1, 2), None
"""

# Upstream hardcodes flash-attention; route everything through torch SDPA instead.
ATTENTION_PATCHES = (
    ("src/model/tokenrig.py", (
        (_FA_IMPORT_BLOCK, "# flash-attn removed by ComfyUI-SkinTokens, not used in this file\n"),
        ('attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"'),
    )),
    ("src/model/skin_vae_model.py", (
        (_FA_IMPORT_BLOCK, _SDPA_FA_SHIM),
    )),
    ("src/model/skin_vae/attention_processor.py", (
        ("""try:
    from flash_attn_interface import flash_attn_func
except Exception as e:
    def flash_attn_func(q, k, v):
        q = q.permute(0, 2, 1, 3)  # (B, H, L, D)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        if q.shape[1] != k.shape[1]:
            repeat_factor = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return out.permute(0, 2, 1, 3), None  # (B, L, H, D)
""", """# ComfyUI-SkinTokens: SDPA replaces flash-attn
def flash_attn_func(q, k, v):
    q = q.permute(0, 2, 1, 3)  # (B, H, L, D)
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)

    if q.shape[1] != k.shape[1]:
        repeat_factor = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)

    out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return out.permute(0, 2, 1, 3), None  # (B, L, H, D)
"""),
    )),
    ("src/model/skin_vae/autoencoders/miche_transformer_blocks.py", (
        ("""try:
    from flash_attn_interface import flash_attn_func
    print("use flash attention 3.")
    _use_flash3 = True
except:
    print("use flash attention 2.")
    _use_flash3 = False
""", ""),
        ("""def flash_attention(q, k, v):
    with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=False):
        if _use_flash3:
            out, _ = flash_attn_func(q.contiguous(), k.contiguous(), v.contiguous())
            # out = flash_attn_func(q, k, v)

            # q_ = q.transpose(1, 2)
            # k_ = k.transpose(1, 2)
            # v_ = v.transpose(1, 2)

            # # print(q.shape, k.shape, v.shape)
            # out_ = F.scaled_dot_product_attention(q_, k_, v_)
            # out_ = out_.transpose(1, 2)

            # # print(torch.abs(out - out_).mean())
            # assert torch.abs(out - out_).mean() < 1e-2, f"the error {torch.abs(out - out_).mean()} is  too large"

            # out = out_

            # print("use flash_atten 3")
        else:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2)
            # print("use flash atten 2")

    return out
""", """# ComfyUI-SkinTokens: SDPA replaces flash-attn
def flash_attention(q, k, v):
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)
"""),
    )),
    ("src/model/michelangelo/models/modules/transformer_blocks.py", (
        ('if use_flash3.is_use:\n    from flash_attn_interface import flash_attn_func\n    print("use flash attention 3.")\nelse:\n    print("use flash attention 2.")\n', ""),
        ('def flash_attention(q, k, v):\n    with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=False):\n        if use_flash3.is_use:\n            out, _ = flash_attn_func(q.contiguous(), k.contiguous(), v.contiguous())\n            # out = flash_attn_func(q, k, v)\n\n            # q_ = q.transpose(1, 2)\n            # k_ = k.transpose(1, 2)\n            # v_ = v.transpose(1, 2)\n\n            # # print(q.shape, k.shape, v.shape)\n            # out_ = F.scaled_dot_product_attention(q_, k_, v_)\n            # out_ = out_.transpose(1, 2)\n\n            # # print(torch.abs(out - out_).mean())\n            # assert torch.abs(out - out_).mean() < 1e-2, f"the error {torch.abs(out - out_).mean()} is  too large"\n\n            # out = out_\n\n            # print("use flash_atten 3")\n        else:\n            q = q.transpose(1, 2)\n            k = k.transpose(1, 2)\n            v = v.transpose(1, 2)\n            out = F.scaled_dot_product_attention(q, k, v)\n            out = out.transpose(1, 2)\n            # print("use flash atten 2")\n\n    return out\n', '# ComfyUI-SkinTokens: SDPA replaces flash-attn\ndef flash_attention(q, k, v):\n    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))\n    return out.transpose(1, 2)\n'),
    )),
    ("src/server/spec.py", (
        ('_attn_implementation="flash_attention_2"', '_attn_implementation="sdpa"'),
    )),
)

# diffusers >=0.4x removed LayerNorm re-export from diffusers.models.normalization.
COMPAT_PATCHES = (
    ("src/model/skin_vae/autoencoders/autoencoder_kl_tripo2.py", (
        ("from diffusers.models.normalization import LayerNorm", "from torch.nn import LayerNorm"),
    )),
    ("src/model/skin_vae/transformers/tripo2_transformer.py", (
        (
            "from diffusers.models.normalization import (\n"
            "    AdaLayerNormContinuous,\n"
            "    FP32LayerNorm,\n"
            "    LayerNorm,\n"
            ")",
            "from diffusers.models.normalization import (\n"
            "    AdaLayerNormContinuous,\n"
            "    FP32LayerNorm,\n"
            ")\n"
            "from torch.nn import LayerNorm",
        ),
    )),
)


def _patch_attention():
    for rel, patches in ATTENTION_PATCHES:
        path = os.path.join(WORKSPACE, rel)
        with open(path, encoding="utf-8") as f:
            src = f.read()
        already = "ComfyUI-SkinTokens" in src or (
            "flash_attn" not in src and "flash_attention_2" not in src
        )
        if already:
            continue
        for needle, repl in patches:
            if needle not in src:
                raise SkinTokensError(f"Could not patch {rel} for SDPA: pattern not found")
            src = src.replace(needle, repl)
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)
    for rel, patches in COMPAT_PATCHES:
        path = os.path.join(WORKSPACE, rel)
        with open(path, encoding="utf-8") as f:
            src = f.read()
        changed = False
        for needle, repl in patches:
            if needle in src:
                src = src.replace(needle, repl)
                changed = True
        if changed:
            with open(path, "w", encoding="utf-8") as f:
                f.write(src)
    return WORKSPACE


def rig_mesh(input_path, output_path, params):
    ensure_workspace()
    args = [
        sys.executable,
        os.path.join(WORKSPACE, "demo_entry.py"),
        "--input", os.path.abspath(input_path),
        "--output", os.path.abspath(output_path),
        "--model_ckpt", os.path.join(WORKSPACE, MODEL_CKPT),
        "--top_k", str(int(params["top_k"])),
        "--top_p", str(float(params["top_p"])),
        "--temperature", str(float(params["temperature"])),
        "--repetition_penalty", str(float(params["repetition_penalty"])),
        "--num_beams", str(int(params["num_beams"])),
    ]
    for flag in ("use_skeleton", "use_transfer", "use_postprocess"):
        if params[flag]:
            args.append("--" + flag)

    print(f"[SkinTokens] Rigging {input_path}")
    # ComfyUI runs with the cudaMallocAsync allocator, which cannot share CUDA
    # tensor handles with the dataloader worker process (shareIpcHandle).
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    proc = subprocess.Popen(
        args,
        cwd=WORKSPACE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tail_lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        tail_lines.append(line.rstrip())
        if len(tail_lines) > 40:
            tail_lines.pop(0)
    ret = proc.wait()
    if ret != 0:
        tail = "\n".join(tail_lines[-12:])
        raise SkinTokensError(
            f"SkinTokens exited with code {ret}:\n{tail}" if tail else f"SkinTokens exited with code {ret}"
        )
    if not os.path.exists(output_path):
        raise SkinTokensError("SkinTokens finished but produced no output file")
    print(f"[SkinTokens] Exported {output_path}")


def _download_code():
    print("[SkinTokens] Downloading SkinTokens source from GitHub ...")
    staging = os.path.join(PACK_DIR, "_staging")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        os.makedirs(staging)
        archive = os.path.join(staging, "repo.zip")
        urllib.request.urlretrieve(REPO_ZIP_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(staging)
        extracted = os.path.join(staging, "SkinTokens-main")
        if not os.path.exists(extracted):
            raise SkinTokensError("Unexpected SkinTokens archive layout")
        if os.path.exists(WORKSPACE):
            shutil.rmtree(WORKSPACE, ignore_errors=True)
        try:
            os.rename(extracted, WORKSPACE)
        except OSError:
            shutil.copytree(extracted, WORKSPACE)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _download_models():
    from huggingface_hub import hf_hub_download, snapshot_download

    for name in CHECKPOINTS:
        if os.path.exists(os.path.join(WORKSPACE, name)):
            continue
        print(f"[SkinTokens] Downloading {name} ...")
        hf_hub_download(repo_id=HF_REPO_ID, filename=name, local_dir=WORKSPACE)

    llm_dir = os.path.join(WORKSPACE, "models", "Qwen3-0.6B")
    if not os.path.exists(os.path.join(llm_dir, "config.json")):
        print("[SkinTokens] Downloading Qwen3-0.6B config ...")
        snapshot_download(
            repo_id=LLM_REPO_ID,
            local_dir=llm_dir,
            ignore_patterns=["*.bin", "*.safetensors"],
        )
