"""Generate review audio from a StyleTTS2 checkpoint."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import sys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-audio")
    parser.add_argument("--repo", help="Path to the official StyleTTS2 repository")
    parser.add_argument("--diffusion-steps", type=int, default=5)
    return parser


def _load_checkpoint(torch, checkpoint: str, model):
    try:
        params_whole = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        params_whole = torch.load(checkpoint, map_location="cpu")
    params = params_whole.get("net", params_whole) if isinstance(params_whole, dict) else params_whole
    if not isinstance(params, dict):
        raise ValueError(f"Checkpoint does not contain a StyleTTS2 net dictionary: {checkpoint}")
    for key in model:
        if key not in params:
            continue
        try:
            model[key].load_state_dict(params[key])
        except RuntimeError:
            state_dict = OrderedDict(
                (name[7:] if name.startswith("module.") else name, value)
                for name, value in params[key].items()
            )
            model[key].load_state_dict(state_dict, strict=False)
    for key in model:
        model[key].eval()


def _phonemizer():
    try:
        from phonemizer.backend import EspeakBackend
    except ImportError:
        from .adapters import espeak_phonemizer
        return espeak_phonemizer()
    backend = EspeakBackend(
        language="en-us", preserve_punctuation=True, with_stress=True
    )

    def phonemize(text: str) -> str:
        return backend.phonemize([text])[0]

    return phonemize


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo = Path(args.repo).expanduser().resolve() if args.repo else Path.cwd().resolve()
    if not (repo / "train_finetune.py").is_file():
        raise FileNotFoundError(f"StyleTTS2 repository not found: {repo}")
    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    import yaml

    from models import build_model, load_ASR_models, load_F0_models
    from text_utils import TextCleaner
    from Utils.PLBERT.util import load_plbert
    from Modules.diffusion.sampler import ADPM2Sampler, DiffusionSampler, KarrasSchedule
    from utils import length_to_mask, recursive_munch

    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text_aligner = load_ASR_models(config.get("ASR_path", False), config.get("ASR_config", False))
    pitch_extractor = load_F0_models(config.get("F0_path", False))
    plbert = load_plbert(config.get("PLBERT_dir", False))
    model_params = recursive_munch(config["model_params"])
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)
    for key in model:
        model[key].to(device)
    _load_checkpoint(torch, args.checkpoint, model)

    sampler = DiffusionSampler(
        model.diffusion.diffusion,
        sampler=ADPM2Sampler(),
        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
        clamp=False,
    )
    text_cleaner = TextCleaner()
    phonemize = _phonemizer()
    to_mel = torchaudio.transforms.MelSpectrogram(
        n_mels=80, n_fft=2048, win_length=1200, hop_length=300
    )

    def preprocess(wave):
        wave_tensor = torch.from_numpy(wave).float()
        mel_tensor = to_mel(wave_tensor)
        return (torch.log(1e-5 + mel_tensor.unsqueeze(0)) + 4) / 4

    def compute_style(path: str):
        wave, _ = librosa.load(path, sr=24000)
        audio, _ = librosa.effects.trim(wave, top_db=30)
        mel_tensor = preprocess(audio).to(device)
        with torch.no_grad():
            ref_s = model.style_encoder(mel_tensor.unsqueeze(1))
            ref_p = model.predictor_encoder(mel_tensor.unsqueeze(1))
        return torch.cat([ref_s, ref_p], dim=1)

    reference = compute_style(args.reference_audio) if args.reference_audio else None
    if model_params.multispeaker and reference is None:
        raise ValueError("A multispeaker StyleTTS2 checkpoint needs --reference-audio")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        text = request["text"]
        phonemized = phonemize(text.strip().replace('"', ""))
        tokens = text_cleaner(phonemized)
        tokens.insert(0, 0)
        tokens = torch.LongTensor(tokens).to(device).unsqueeze(0)
        with torch.no_grad():
            input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
            text_mask = length_to_mask(input_lengths).to(device)
            t_en = model.text_encoder(tokens, input_lengths, text_mask)
            bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
            d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
            sampler_args = {
                "noise": torch.randn((1, 256)).unsqueeze(1).to(device),
                "embedding": bert_dur,
                "embedding_scale": 1,
                "num_steps": args.diffusion_steps,
            }
            if model_params.multispeaker:
                sampler_args["features"] = reference
            s_pred = sampler(**sampler_args).squeeze(1)
            s = s_pred[:, 128:]
            ref = s_pred[:, :128]
            if reference is not None:
                ref = 0.3 * ref + 0.7 * reference[:, :128]
                s = 0.7 * s + 0.3 * reference[:, 128:]
            d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
            x, _ = model.predictor.lstm(d)
            duration = model.predictor.duration_proj(x)
            duration = torch.sigmoid(duration).sum(axis=-1)
            pred_dur = torch.round(duration.squeeze()).clamp(min=1)
            pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
            c_frame = 0
            for index in range(pred_aln_trg.size(0)):
                pred_aln_trg[index, c_frame:c_frame + int(pred_dur[index].data)] = 1
                c_frame += int(pred_dur[index].data)
            en = (d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(device))
            if model_params.decoder.type == "hifigan":
                asr_new = torch.zeros_like(en)
                asr_new[:, :, 0] = en[:, :, 0]
                asr_new[:, :, 1:] = en[:, :, 0:-1]
                en = asr_new
            F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
            asr = (t_en @ pred_aln_trg.unsqueeze(0).to(device))
            if model_params.decoder.type == "hifigan":
                asr_new = torch.zeros_like(asr)
                asr_new[:, :, 0] = asr[:, :, 0]
                asr_new[:, :, 1:] = asr[:, :, 0:-1]
                asr = asr_new
            out = model.decoder(
                asr, F0_pred, N_pred, ref.squeeze().unsqueeze(0)
            )
        wav = out.squeeze().cpu().numpy()[..., :-50]
        index = len(list(output_dir.glob("*.wav")))
        audio_path = output_dir / f"{index}.wav"
        sf.write(str(audio_path), wav, 24000, subtype="PCM_16")
        audio_path.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
