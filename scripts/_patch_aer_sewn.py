"""One-shot patch: wire make_fit_refine / fit_conv_mode into aer.py (UTF-8 safe)."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AER = ROOT / "model" / "backbone" / "aer" / "aer.py"


def main() -> None:
    # Always start from clean git blob
    blob = subprocess.check_output(["git", "show", "HEAD:model/backbone/rifter/aer.py"])
    t = blob.decode("utf-8")

    t = t.replace("model.backbone.rifter", "model.backbone.aer")
    t = t.replace(
        "from model.backbone.aer.fitconv import FiTConv2d",
        "from model.backbone.aer.fitconv import ClassicFiTConv2d, FiTConv2d, SewnFiTConv2d, make_fit_refine",
    )
    t = t.replace(
        "RIFTER-Net AER evidence-routing backbone (vendored for RAID-Net reproducibility).",
        "Dual-stream AER evidence-routing backbone for RAID-Net.",
    )

    classic_refine = (
        "self.refine = FiTConv2d(out_channels, out_channels, "
        "num_points=fit_conv_points, direction_adaptive=True)"
    )
    sewn_refine = """self.refine = make_fit_refine(
            out_channels,
            out_channels,
            mode=fit_conv_mode,
            num_points=fit_conv_points,
            direction_adaptive=True,
            knot_kernel=knot_kernel,
        )"""
    assert t.count(classic_refine) == 2, t.count(classic_refine)
    t = t.replace(classic_refine, sewn_refine)

    classic_shared = """self.shared_refine = (
            FiTConv2d(out_channels, out_channels, num_points=fit_conv_points, direction_adaptive=True)
            if self.use_consistency_guided
            else None
        )"""
    sewn_shared = """self.shared_refine = (
            make_fit_refine(
                out_channels,
                out_channels,
                mode=fit_conv_mode,
                num_points=fit_conv_points,
                direction_adaptive=True,
                knot_kernel=knot_kernel,
            )
            if self.use_consistency_guided
            else None
        )"""
    assert t.count(classic_shared) == 2, t.count(classic_shared)
    t = t.replace(classic_shared, sewn_shared)

    # RGBDetail signature
    rgb_sig_old = """        use_consistency_guided=False,
        use_reparam=False,
        deploy_reparam=False,
    ):
        super().__init__()
        self.deg_weight = float(deg_weight)
        self.topo_fit_weight = float(topo_fit_weight)
        self.use_consistency_guided = bool(use_consistency_guided)
        self.deg_prior = (
            GradientDirectionPrior(cell_size=prior_cell_size, hidden_channels=prior_hidden_channels)
            if use_prior_fit_conv
            else None
        )
        self.topo_prior = TopologyDirectionPrior() if use_topo_fit_conv else None
        self.stem = ConvBNAct(in_channels, out_channels, 3, use_reparam=use_reparam, deploy=deploy_reparam)
        self.diff_proj = nn.Sequential("""
    rgb_sig_new = rgb_sig_old.replace(
        "deploy_reparam=False,\n    ):",
        'deploy_reparam=False,\n        fit_conv_mode="classic",\n        knot_kernel=None,\n    ):',
    )
    assert rgb_sig_old in t
    t = t.replace(rgb_sig_old, rgb_sig_new, 1)

    ir_sig_old = """        use_reparam=False,
        deploy_reparam=False,
        freq_size=8,
    ):
        super().__init__()
        self.deg_weight = float(deg_weight)
        self.topo_fit_weight = float(topo_fit_weight)
        self.use_consistency_guided = bool(use_consistency_guided)
        self.deg_prior = (
            GradientDirectionPrior(cell_size=prior_cell_size, hidden_channels=prior_hidden_channels)
            if use_prior_fit_conv
            else None
        )
        self.topo_prior = TopologyDirectionPrior() if use_topo_fit_conv else None
        self.stem = ConvBNAct(in_channels, out_channels, 3, use_reparam=use_reparam, deploy=deploy_reparam)
        self.contrast_proj = nn.Sequential("""
    ir_sig_new = ir_sig_old.replace(
        "freq_size=8,\n    ):",
        'freq_size=8,\n        fit_conv_mode="classic",\n        knot_kernel=None,\n    ):',
    )
    assert ir_sig_old in t
    t = t.replace(ir_sig_old, ir_sig_new, 1)

    plain_old = """        use_reparam=False,
        deploy_reparam=False,
    ):
        super().__init__()
        self.topo_prior = TopologyDirectionPrior() if (use_fit_conv and directional_fit_conv and use_topo_fit_conv) else None
        self.topo_fit_weight = float(topo_fit_weight)
        refine = (
            FiTConv2d(
                out_channels,
                out_channels,
                num_points=fit_conv_points,
                direction_adaptive=directional_fit_conv,
            )
            if use_fit_conv
            else ConvBNAct(out_channels, out_channels, 3, use_reparam=use_reparam, deploy=deploy_reparam)
        )"""
    plain_new = """        use_reparam=False,
        deploy_reparam=False,
        fit_conv_mode="classic",
        knot_kernel=None,
    ):
        super().__init__()
        self.topo_prior = TopologyDirectionPrior() if (use_fit_conv and directional_fit_conv and use_topo_fit_conv) else None
        self.topo_fit_weight = float(topo_fit_weight)
        refine = (
            make_fit_refine(
                out_channels,
                out_channels,
                mode=fit_conv_mode,
                num_points=fit_conv_points,
                direction_adaptive=directional_fit_conv,
                knot_kernel=knot_kernel,
            )
            if use_fit_conv
            else ConvBNAct(out_channels, out_channels, 3, use_reparam=use_reparam, deploy=deploy_reparam)
        )"""
    assert plain_old in t
    t = t.replace(plain_old, plain_new)

    t = t.replace(
        "if isinstance(self.block[1], FiTConv2d):",
        "if isinstance(self.block[1], (ClassicFiTConv2d, SewnFiTConv2d)):",
    )

    t = t.replace(
        """    use_reparam=False,
    deploy_reparam=False,
    gate_descriptor_freq_size=8,
):
    if conv_type in [None, "auto"]:""",
        """    use_reparam=False,
    deploy_reparam=False,
    gate_descriptor_freq_size=8,
    fit_conv_mode="classic",
    knot_kernel=None,
):
    if conv_type in [None, "auto"]:""",
    )

    t = t.replace(
        """            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )
    if conv_type == "ir_thermal_fit_conv":""",
        """            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
            fit_conv_mode=fit_conv_mode,
            knot_kernel=knot_kernel,
        )
    if conv_type == "ir_thermal_fit_conv":""",
    )

    t = t.replace(
        """            deploy_reparam=deploy_reparam,
            freq_size=gate_descriptor_freq_size,
        )
    if conv_type == "directional_fit_conv":""",
        """            deploy_reparam=deploy_reparam,
            freq_size=gate_descriptor_freq_size,
            fit_conv_mode=fit_conv_mode,
            knot_kernel=knot_kernel,
        )
    if conv_type == "directional_fit_conv":""",
    )

    t = t.replace(
        """            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )
    if conv_type == "fit_conv":
        return PlainEncoderBlock(
            in_channels,
            out_channels,
            use_fit_conv=True,
            fit_conv_points=fit_conv_points,
            directional_fit_conv=False,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )
    return PlainEncoderBlock(
        in_channels,
        out_channels,
        use_fit_conv=False,
        fit_conv_points=fit_conv_points,
        directional_fit_conv=False,
        use_reparam=use_reparam,
        deploy_reparam=deploy_reparam,
    )""",
        """            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
            fit_conv_mode=fit_conv_mode,
            knot_kernel=knot_kernel,
        )
    if conv_type == "fit_conv":
        return PlainEncoderBlock(
            in_channels,
            out_channels,
            use_fit_conv=True,
            fit_conv_points=fit_conv_points,
            directional_fit_conv=False,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
            fit_conv_mode=fit_conv_mode,
            knot_kernel=knot_kernel,
        )
    return PlainEncoderBlock(
        in_channels,
        out_channels,
        use_fit_conv=False,
        fit_conv_points=fit_conv_points,
        directional_fit_conv=False,
        use_reparam=use_reparam,
        deploy_reparam=deploy_reparam,
        fit_conv_mode=fit_conv_mode,
        knot_kernel=knot_kernel,
    )""",
    )

    t = t.replace(
        """    if conv_type == "directional_fit_conv":
        return PlainEncoderBlock(
            in_channels,
            out_channels,
            use_fit_conv=True,
            fit_conv_points=fit_conv_points,
            directional_fit_conv=True,
            use_topo_fit_conv=use_topo_fit_conv,
            topo_fit_weight=topo_fit_weight,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )""",
        """    if conv_type == "directional_fit_conv":
        return PlainEncoderBlock(
            in_channels,
            out_channels,
            use_fit_conv=True,
            fit_conv_points=fit_conv_points,
            directional_fit_conv=True,
            use_topo_fit_conv=use_topo_fit_conv,
            topo_fit_weight=topo_fit_weight,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
            fit_conv_mode=fit_conv_mode,
            knot_kernel=knot_kernel,
        )""",
    )

    t = t.replace(
        """        use_fit_conv=False,
        use_dynamic_sample=False,
        fit_conv_points=5,
        dysample_groups=4,
        use_directional_fit_conv=False,""",
        """        use_fit_conv=False,
        use_dynamic_sample=False,
        fit_conv_points=5,
        fit_conv_mode="classic",
        knot_kernel=None,
        dysample_groups=4,
        use_directional_fit_conv=False,""",
    )

    t = t.replace(
        """        def encoder_kwargs_for(level, stable_branch=False):
            return {
                "use_fit_conv": use_fit_conv,
                "fit_conv_points": fit_conv_points,
                "directional_fit_conv": use_directional_fit_conv,
                "use_seam_suppression": False if stable_branch else use_seam_suppression,
                "use_prior_fit_conv": self.use_prior_fit_conv and (level in self.prior_levels),
                "use_topo_fit_conv": self.use_topo_fit_conv and (level in self.topo_fit_levels),
                "deg_weight": stable_prior_weight if stable_branch else detail_prior_weight,
                "topo_fit_weight": topo_fit_weight,
                "prior_cell_size": prior_cell_size,
                "prior_hidden_channels": prior_hidden_channels,
                "use_consistency_guided": self.use_consistency_guided_fit_conv and (level in self.cg_fit_levels),
                "use_reparam": use_reparam,
                "deploy_reparam": deploy_reparam,
                "gate_descriptor_freq_size": gate_descriptor_freq_size,
            }""",
        """        self.fit_conv_mode = str(fit_conv_mode or "classic")
        self.knot_kernel = knot_kernel

        def encoder_kwargs_for(level, stable_branch=False):
            return {
                "use_fit_conv": use_fit_conv,
                "fit_conv_points": fit_conv_points,
                "directional_fit_conv": use_directional_fit_conv,
                "use_seam_suppression": False if stable_branch else use_seam_suppression,
                "use_prior_fit_conv": self.use_prior_fit_conv and (level in self.prior_levels),
                "use_topo_fit_conv": self.use_topo_fit_conv and (level in self.topo_fit_levels),
                "deg_weight": stable_prior_weight if stable_branch else detail_prior_weight,
                "topo_fit_weight": topo_fit_weight,
                "prior_cell_size": prior_cell_size,
                "prior_hidden_channels": prior_hidden_channels,
                "use_consistency_guided": self.use_consistency_guided_fit_conv and (level in self.cg_fit_levels),
                "use_reparam": use_reparam,
                "deploy_reparam": deploy_reparam,
                "gate_descriptor_freq_size": gate_descriptor_freq_size,
                "fit_conv_mode": self.fit_conv_mode,
                "knot_kernel": self.knot_kernel,
            }""",
    )

    ast.parse(t)
    AER.write_text(t, encoding="utf-8", newline="\n")
    print(f"OK wrote {AER} bytes={AER.stat().st_size} make_fit_refine={t.count('make_fit_refine')}")


if __name__ == "__main__":
    main()
