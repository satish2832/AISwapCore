"""
Dev-only Phase 2 script:
1. Inspects official alphaface_demo.pt and arcface_w600k_r50_pytorch.pt (CPU-safe, no CUDA required).
2. Verifies whether HyperSwap Studio's existing arcface_w600k_r50.onnx matches arcface_w600k_r50_pytorch.pt.
3. Exports AlphaFace Swapper(target[1,3,256,256], source[1,512]) -> output[1,3,256,256] to ONNX (opset 17).
4. Compares PyTorch vs ONNX Runtime outputs on identical official sample images and prints numerical diff.
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(REPO_ROOT, "research", "alphaface_raw")
MODELS_DIR = os.path.join(REPO_ROOT, "research", "alphaface_models")
OUT_DIR = os.path.join(REPO_ROOT, "research", "alphaface_validation")
os.makedirs(OUT_DIR, exist_ok=True)

# Stub torchvision (only used by training-only VGGPerceptualLoss in Models_Swapper_Units_AdIN.py)
import types
if "torchvision" not in sys.modules:
    tv = types.ModuleType("torchvision")
    tv.models = types.ModuleType("torchvision.models")
    tv.transforms = types.ModuleType("torchvision.transforms")
    tv.transforms.functional = types.ModuleType("torchvision.transforms.functional")
    sys.modules["torchvision"] = tv
    sys.modules["torchvision.models"] = tv.models
    sys.modules["torchvision.transforms"] = tv.transforms
    sys.modules["torchvision.transforms.functional"] = tv.transforms.functional

# Import official Swapper modules (without triggering .cuda() or VGG downloads)
sys.path.insert(0, RAW_DIR)
import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

units = load_module("Swapper_Units_AdIN", os.path.join(RAW_DIR, "Models_Swapper_Units_AdIN.py"))
arc_mod = load_module("arcface_resnet", os.path.join(RAW_DIR, "Models_arcface_resnet.py"))


class SwapperCpu(nn.Module):
    """Exact copy of Models/Swapper_AlphaFace.py::Swapper without .cuda()."""
    def __init__(self, source_dim=512):
        super().__init__()
        self.source_dim = source_dim
        self.E = units.Encoder(source_dim)
        self.G = units.Decoder(1024, 3)

    def forward(self, target, source):
        feat = self.E(target, source)
        return self.G(feat)


def main():
    ckpt_path = os.path.join(MODELS_DIR, "alphaface_demo.pt")
    arc_pt_path = os.path.join(MODELS_DIR, "arcface_w600k_r50_pytorch.pt")
    emp_path = os.path.join(MODELS_DIR, "emp.npy")
    arc_onnx_path = os.path.join(REPO_ROOT, "research", "models", "arcface_w600k_r50.onnx")
    onnx_out_path = os.path.join(MODELS_DIR, "alphaface_256.onnx")

    print("=== 1. Inspect alphaface_demo.pt ===")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print("Top-level keys:", list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt))
    swapper_sd = ckpt["swapper"] if isinstance(ckpt, dict) and "swapper" in ckpt else ckpt
    print(f"Swapper state_dict tensors: {len(swapper_sd)}")

    swapper = SwapperCpu(512)
    missing, unexpected = swapper.load_state_dict(swapper_sd, strict=False)
    print(f"load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print("  missing (first 10):", missing[:10])
    if unexpected:
        print("  unexpected (first 10):", unexpected[:10])
    total_params = sum(p.numel() for p in swapper.parameters())
    print(f"Swapper total parameters: {total_params:,} ({total_params * 4 / 1024 / 1024:.1f} MB FP32)")
    swapper.eval()

    print("\n=== 2. Inspect emp.npy & ArcFace PyTorch vs ONNX parity ===")
    emp = np.load(emp_path).astype(np.float32)
    print(f"emp.npy: shape={emp.shape}, dtype={emp.dtype}, min={emp.min():.4f}, max={emp.max():.4f}")

    src_img = Image.open(os.path.join(RAW_DIR, "sample_src_001023.png")).convert("RGB").resize((112, 112), Image.BILINEAR)
    src_arr = (np.asarray(src_img, dtype=np.float32) / 127.5) - 1.0
    src_nchw = np.transpose(src_arr, (2, 0, 1))[None, ...].astype(np.float32)

    arc_pt = arc_mod.resnet50()
    arc_sd = torch.load(arc_pt_path, map_location="cpu", weights_only=False)
    arc_pt.load_state_dict(arc_sd, strict=True)
    arc_pt.eval()
    with torch.no_grad():
        raw_pt = arc_pt(torch.from_numpy(src_nchw)).numpy()
        z_pt = raw_pt @ emp
        z_pt = z_pt / np.linalg.norm(z_pt, axis=1, keepdims=True)

    if os.path.exists(arc_onnx_path):
        sess_arc = ort.InferenceSession(arc_onnx_path, providers=["CPUExecutionProvider"])
        inp_name = sess_arc.get_inputs()[0].name
        raw_ort = sess_arc.run(None, {inp_name: src_nchw})[0]
        raw_cos = float(np.dot(raw_pt.ravel(), raw_ort.ravel()) / (np.linalg.norm(raw_pt) * np.linalg.norm(raw_ort)))
        raw_max_diff = float(np.max(np.abs(raw_pt - raw_ort)))
        z_ort = raw_ort @ emp
        z_ort = z_ort / np.linalg.norm(z_ort, axis=1, keepdims=True)
        z_cos = float(np.dot(z_pt.ravel(), z_ort.ravel()))
        print(f"ArcFace PT vs existing ONNX: raw_cos={raw_cos:.6f}, raw_max_diff={raw_max_diff:.6f}, post_emp_cos={z_cos:.6f}")
    else:
        print("Existing arcface_w600k_r50.onnx not found at", arc_onnx_path)

    print("\n=== 3. Export Swapper to ONNX (opset 17) ===")
    tgt_img = Image.open(os.path.join(RAW_DIR, "sample_tgt_000004.png")).convert("RGB").resize((256, 256), Image.BILINEAR)
    tgt_nchw = (np.transpose(np.asarray(tgt_img, dtype=np.float32), (2, 0, 1))[None, ...] / 255.0).astype(np.float32)

    t_target = torch.from_numpy(tgt_nchw)
    t_source = torch.from_numpy(z_pt.astype(np.float32))

    with torch.no_grad():
        t0 = time.perf_counter()
        pt_out = swapper(t_target, t_source).numpy()
        pt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"PyTorch CPU inference: {pt_ms:.1f} ms | output shape={pt_out.shape}, range=[{pt_out.min():.4f}, {pt_out.max():.4f}]")

    # Export using legacy TorchScript exporter (dynamo=False) for clean static opset 17 compatibility
    export_kwargs = dict(
        input_names=["target", "source"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(swapper, (t_target, t_source), onnx_out_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(swapper, (t_target, t_source), onnx_out_path, **export_kwargs)

    size_mb = os.path.getsize(onnx_out_path) / (1024 * 1024)
    print(f"Exported: {onnx_out_path} ({size_mb:.1f} MB)")
    onnx.checker.check_model(onnx_out_path)
    print("onnx.checker.check_model: OK")

    print("\n=== 4. Verify PyTorch vs ONNX Runtime parity ===")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_out_path, sess_options=so, providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    ort_out = sess.run(None, {"target": tgt_nchw, "source": z_pt.astype(np.float32)})[0]
    ort_ms = (time.perf_counter() - t0) * 1000.0

    diff = np.abs(pt_out - ort_out)
    print(f"ONNX Runtime CPU inference: {ort_ms:.1f} ms")
    print(f"PyTorch vs ORT diff: max={diff.max():.6f}, mean={diff.mean():.6f}, p99={np.percentile(diff, 99):.6f}")

    def save_rgb(arr, name):
        img = np.clip(np.transpose(arr[0], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(OUT_DIR, name))

    save_rgb(pt_out, "parity_pt_sample.png")
    save_rgb(ort_out, "parity_ort_sample.png")
    print("Saved parity_pt_sample.png and parity_ort_sample.png")


if __name__ == "__main__":
    main()
