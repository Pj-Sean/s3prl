from pathlib import Path


def _default_repo_file(*parts):
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent.joinpath(*parts)
        if candidate.exists():
            return str(candidate)
    return None


def ctc_att_strm_custom(ckpt: str = None, *args, **kwargs):
    from .expert import UpstreamExpert

    if ckpt is None:
        ckpt = _default_repo_file("Encoder", "ctc_att_strm_0.6B_encoder.pt")
    return UpstreamExpert(ckpt=ckpt, *args, **kwargs)


def ctc_att_strm_local(*args, **kwargs):
    return ctc_att_strm_custom(*args, **kwargs)
