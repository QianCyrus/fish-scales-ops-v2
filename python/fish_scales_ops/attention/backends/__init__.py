"""The sm_120/sm_121 MXFP8 attention backends."""


def _require_sm120(name: str) -> None:
    from ..._arch import sm_major

    major = sm_major()
    if major != 12:
        raise NotImplementedError(
            f"fish_scales_ops.attention.{name} runs the sm_120/sm_121 MXFP8 attention kernel and this "
            f"device is sm_{major}x. On sm_90 and sm_100/103 fso has no native attention kernel; use "
            "fish_scales_ops.attention.flash_attn_fwd (torch SDPA)."
        )
