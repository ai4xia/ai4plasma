#!/usr/bin/env python3
"""Stage 1: Consolidate ep276 backbone/out + probe_mlp_best.pt and verify numerical equivalence."""
import json
from pathlib import Path
import torch

from data.masking import _random_probe_plane
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_phase_d_sliding_pilot import load_model
from models.unet3d import UNet3D
from train_masked_unet3d import build_sliding_reuse_input
from visualize_mask_patterns_unet3d import normalize

OUT_DIR = Path("runs/general_v12_highoverlap_mlp_consolidated")
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR = Path("evaluations/unified_mlp_fromscratch_20261129")
EVAL_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    src_ckpt_path = Path("runs/general_v12_k2to4_trajconsistent_highoverlap_ep272to276/checkpoint_ep276.pt")
    probe_ckpt_path = Path("evaluations/frozen_representation_uncertainty_probe_20261129/checkpoints/probe_mlp_best.pt")

    ck_src = torch.load(src_ckpt_path, map_location="cpu", weights_only=False)
    ck_probe = torch.load(probe_ckpt_path, map_location="cpu", weights_only=False)

    # Build unified state_dict
    new_sd = {k: v.clone() for k, v in ck_src["model"].items() if not k.startswith("variance_out.")}
    for k, v in ck_probe["state_dict"].items():
        new_k = "variance_out." + k.replace("net.", "")
        new_sd[new_k] = v.clone()

    new_args = dict(ck_src["args"])
    new_args["variance_head_type"] = "mlp"

    consolidated = {
        "model": new_sd,
        "epoch": int(ck_src["epoch"]),
        "args": new_args,
        "stats": ck_src["stats"],
        "split_path": ck_src.get("split_path"),
        "split_sha256": ck_src.get("split_sha256"),
        "curriculum_state": ck_src.get("curriculum_state"),
        "lr_schedule": ck_src.get("lr_schedule"),
        "consolidation_metadata": {
            "backbone_source": str(src_ckpt_path),
            "backbone_epoch": int(ck_src["epoch"]),
            "variance_head_source": str(probe_ckpt_path),
            "variance_head_probe_epoch": int(ck_probe["epoch"]),
            "variance_head_probe_val_gkl_1to4": float(ck_probe["val_gkl_1to4"]),
            "variance_head_type": "mlp",
            "variance_head_arch": "Conv3d(24, 32, 1) -> SiLU -> Conv3d(32, 4, 1)",
        },
    }
    out_ckpt = OUT_DIR / "model.pt"
    torch.save(consolidated, out_ckpt)
    print(f"Saved consolidated checkpoint to {out_ckpt}")

    # Verify independent loading & numerical equivalence vs two-checkpoint C0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_cons, mean_c, std_c, _ = load_model(out_ckpt, device)
    assert m_cons.variance_head_type == "mlp"
    assert all(torch.isfinite(p).all() for p in m_cons.parameters()), "Non-finite parameter found!"

    # Build reference C0 directly from the two source checkpoints
    _, mean_s, std_s, _ = load_model(src_ckpt_path, device)
    assert torch.equal(mean_c, mean_s) and torch.equal(std_c, std_s)
    m_c0 = UNet3D(
        in_channels=8, out_channels=4,
        base_channels=int(new_args["base_channels"]),
        channel_mults=tuple(new_args["channel_mults"]),
        architecture=str(new_args["model_version"]),
        use_attention=bool(new_args["use_attention"]),
        spatial_only_pooling=bool(new_args["spatial_only_pooling"]),
        uncertainty_aware=bool(new_args["uncertainty_aware"]),
        variance_head_type="mlp",
    ).to(device)
    m_c0.load_state_dict({k: v for k, v in ck_src["model"].items() if not k.startswith("variance_out.")}, strict=False)
    m_c0.variance_out.load_state_dict({k.replace("net.", ""): v for k, v in ck_probe["state_dict"].items()}, strict=True)
    m_c0.eval()

    # Check parameter-by-parameter equality
    for k, p in m_cons.state_dict().items():
        assert torch.equal(p.cpu(), m_c0.state_dict()[k].cpu()), f"Param mismatch: {k}"

    # Verify single-forward and closed-loop K=2, 4, 8 on a real validation run
    split = json.loads(Path("split.json").read_text())
    ds = VPICWindowDataset(
        h5_dir=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"),
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(split["val_runs"]),
    )
    T, X, Z = 24, 154, 62
    rname = next(r for r in sorted(split["val_runs"]) if ds.get_run_length(r) >= T + 7 * 6)
    L = ds.get_run_length(rname)
    full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean_c, std_c)
    gm = torch.Generator("cpu").manual_seed(12345)
    pb = _random_probe_plane(1, 1, X, Z, int(round(X * Z * 0.5)), gm)[0]
    pd_p = _random_probe_plane(1, 1, X, Z, int(round(X * Z * 0.5)), gm)[0]
    mk = torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)
    all_n = torch.randn((1, 4, L, X, Z), generator=torch.Generator("cpu").manual_seed(54321), dtype=torch.float32).to(device)

    results = {}
    with torch.no_grad():
        pp_c = pv_c = pp_0 = pv_0 = None
        for k in range(8):
            tk = k * 6
            wk = full_norm[:, :, tk : tk + T]
            nk = all_n[:, :, tk : tk + T]
            if k == 0:
                iv = 1.0 - mk
                ik_c = ik_0 = torch.cat([torch.where(iv > 0.5, nk, wk), iv], dim=1)
            else:
                ik_c, _ = build_sliding_reuse_input(wk, mk, pp_c, pv_c, slide_step=6, noise_b=nk, reuse_gradient_scale=0.0)
                ik_0, _ = build_sliding_reuse_input(wk, mk, pp_0, pv_0, slide_step=6, noise_b=nk, reuse_gradient_scale=0.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pk_c, vk_c = m_cons(ik_c)
                pk_0, vk_0 = m_c0(ik_0)
            dm = float((pk_c.float() - pk_0.float()).abs().max().item())
            dv = float((vk_c.float() - vk_0.float()).abs().max().item())
            if (k + 1) in (1, 2, 4, 8):
                results[k + 1] = (dm, dv)
                print(f"K={k+1}: max_mean_diff={dm:.2e}, max_var_diff={dv:.2e}")
            assert dm < 1e-5 and dv < 1e-5, f"Equivalence failed at K={k+1}: dm={dm}, dv={dv}"
            pp_c, pv_c, pp_0, pv_0 = pk_c, vk_c, pk_0, vk_0

    ds.close()
    print("STAGE 1 VERIFICATION PASSED!")


if __name__ == "__main__":
    main()
