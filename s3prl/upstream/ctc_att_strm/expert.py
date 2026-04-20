from pathlib import Path
from typing import Dict, List, Union
import sys

import torch
import yaml
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn


def _find_repo_file(*parts) -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent.joinpath(*parts)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find repo file: {'/'.join(parts)}")


def _strip_module_prefix(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[7:]
        normalized[key] = value
    return normalized


class UpstreamExpert(nn.Module):
    def __init__(self, ckpt: str = None, model_config: str = None, **kwargs):
        super().__init__()
        self.name = "[CTC-ATT STRM UpstreamExpert]"

        if model_config is None:
            model_config = str(_find_repo_file("Encoder", "third_party", "train.yaml"))
        if ckpt is None:
            ckpt = str(_find_repo_file("Encoder", "ctc_att_strm_0.6B_encoder.pt"))

        self.ckpt_path = Path(ckpt).resolve()
        self.model_config_path = Path(model_config).resolve()
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.ckpt_path}")
        if not self.model_config_path.is_file():
            raise FileNotFoundError(f"Model config not found: {self.model_config_path}")

        salween_src = _find_repo_file("Encoder", "third_party", "salween_src")
        if str(salween_src) not in sys.path:
            sys.path.insert(0, str(salween_src))

        from salween.model.conformer.conformer import ConformerModel
        from salween.model.conformer.encoder import _run_encoder_layer
        from salween.model.conformer.mask import make_pad_mask
        from salween.preproc.feature.framefft import FrameWinFft
        from salween.preproc.feature.kaldifea import KaldiFbankFeature

        self._run_encoder_layer = _run_encoder_layer
        self._make_pad_mask = make_pad_mask

        with self.model_config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        model_cfg = config["model"]
        self.model = ConformerModel(model_cfg)

        checkpoint = torch.load(self.ckpt_path, map_location="cpu")
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        load_result = self.model.load_state_dict(_strip_module_prefix(state_dict), strict=False)
        if len(load_result.missing_keys) > 0 and any(
            not key.startswith(("decoder.", "out_layer.", "s2t_map.")) for key in load_result.missing_keys
        ):
            raise RuntimeError(
                "Unexpected missing keys when loading CTC-ATT checkpoint: "
                + ", ".join(load_result.missing_keys[:20])
            )
        if len(load_result.unexpected_keys) > 0:
            raise RuntimeError(
                "Unexpected keys when loading CTC-ATT checkpoint: "
                + ", ".join(load_result.unexpected_keys[:20])
            )
        self.model.eval()

        wav_input_cfg = config.get("dataset", {}).get("inputs", [{}])[0]
        framefft_cfg = next(
            item for item in config["preproc"] if item["class"].endswith("FrameWinFft")
        )
        fbank_cfg = next(
            item for item in config["preproc"] if item["class"].endswith("KaldiFbankFeature")
        )

        self.frame_fft = FrameWinFft(
            wav_input_cfg,
            sample_rate=wav_input_cfg.get("sample_rate"),
            frame_len_ms=framefft_cfg.get("frame_len_ms", 25),
            frame_shift_ms=framefft_cfg.get("frame_shift_ms", 10),
            snip_edges=framefft_cfg.get("snip_edges", True),
            pad_head=framefft_cfg.get("pad_head", False),
            pad_tail=framefft_cfg.get("pad_tail", False),
            dither=framefft_cfg.get("dither", 0),
            pre_emph=framefft_cfg.get("pre_emph", 0.97),
            window_func=framefft_cfg.get("window_func", "povey"),
            convert_to_float32=framefft_cfg.get("convert_to_float32", True),
        )
        self.frame_fft.is_training = False

        self.fbank = KaldiFbankFeature(
            wav_input_cfg,
            fft_size=fbank_cfg["fft_size"],
            sample_rate=wav_input_cfg.get("sample_rate"),
            fbank_num=fbank_cfg.get("fbank_num", 80),
            low_freq=fbank_cfg.get("low_freq", 120),
            high_freq=fbank_cfg.get("high_freq", -200),
            subsample=fbank_cfg.get("subsample", False),
            subsample_rate_ratio=fbank_cfg.get(
                "subsample_rate_ratio", {"rates": [4000, 8000], "ratio": [0.05, 0.1]}
            ),
        )
        self.fbank.is_training = False

        encoder = self.model.encoder
        if encoder.encoders_branch is None or len(encoder.encoders_branch) == 0 or encoder.encoders_branch[0] is None:
            raise RuntimeError("The configured CTC-ATT encoder does not expose branch0 layers.")

        self.num_trunk_layers = len(encoder.encoders)
        self.num_branch0_layers = len(encoder.encoders_branch[0])
        self.num_hidden_states = self.num_trunk_layers + self.num_branch0_layers
        self.downsample_rate = (
            self.frame_fft.frame_shift_samples * encoder.embed.subsampling_rate
        )

    def _move_preprocessors_to_device(self, device: torch.device):
        self.frame_fft.window = self.frame_fft.window.to(device)
        self.frame_fft.dither = self.frame_fft.dither.to(device)
        self.frame_fft.pre_emph = self.frame_fft.pre_emph.to(device)
        self.fbank.eps = self.fbank.eps.to(device)
        self.fbank.mel = [mel.to(device) for mel in self.fbank.mel]

    def _wav_to_fbank(self, wavs: List[Tensor]):
        device = wavs[0].device
        self._move_preprocessors_to_device(device)

        wavs = [wav.float().view(-1) for wav in wavs]
        wav_lengths = torch.LongTensor([len(wav) for wav in wavs]).to(device)
        padded_wavs = pad_sequence(wavs, batch_first=True)

        stft, feat_lengths = self.frame_fft.process((padded_wavs, wav_lengths.clone()), None)
        feats, feat_lengths = self.fbank.process((stft, feat_lengths), None)
        feat_lengths = torch.as_tensor(feat_lengths, dtype=torch.long, device=device)
        return feats, feat_lengths

    def _extract_hidden_states(self, feats: Tensor, feat_lengths: Tensor) -> List[Tensor]:
        encoder = self.model.encoder
        masks = ~self._make_pad_mask(feat_lengths).unsqueeze(1)

        xs = feats
        if encoder.global_cmvn is not None:
            xs = encoder.global_cmvn(xs)
        else:
            xs = xs.transpose(1, 2)
            xs = encoder.fe_bn(xs)
            xs = xs.transpose(2, 1)

        xs, pos_emb, masks = encoder.embed(xs, masks)
        mask_pad = masks
        # Benchmark with deterministic full-context attention instead of training-time dynamic chunks.
        chunk_masks = masks

        hidden_states = []
        for layer in encoder.encoders:
            xs, chunk_masks = self._run_encoder_layer(
                layer, xs, chunk_masks, pos_emb, mask_pad, encoder.export_module
            )
            hidden_states.append(xs)

        xs_branch = xs
        for layer in encoder.encoders_branch[0]:
            xs_branch, chunk_masks = self._run_encoder_layer(
                layer, xs_branch, chunk_masks, pos_emb, mask_pad, encoder.export_module
            )
            hidden_states.append(xs_branch)

        if len(hidden_states) != self.num_hidden_states:
            raise RuntimeError(
                f"Expected {self.num_hidden_states} hidden states, got {len(hidden_states)}."
            )
        return hidden_states

    def get_downsample_rates(self, key: str) -> int:
        return self.downsample_rate

    def forward(self, wavs: List[Tensor]) -> Dict[str, Union[Tensor, List[Tensor]]]:
        feats, feat_lengths = self._wav_to_fbank(wavs)
        hidden_states = self._extract_hidden_states(feats, feat_lengths)

        return {
            "hidden_states": hidden_states,
            "last_hidden_state": hidden_states[-1],
        }
