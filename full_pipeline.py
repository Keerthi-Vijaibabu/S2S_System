import argparse
import json
import math
from math import gcd
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModel

SAMPLE_RATE = 16000
HUBERT_ID = 'utter-project/mHuBERT-147'
HUBERT_LAYER = 11
MAX_OUTPUT_UNITS = 1500
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class UnitTransformer(nn.Module):
    def __init__(self, vocab_size=1003, d_model=256, nhead=4, num_layers=4,
                 dim_feedforward=1024, dropout=0.1, max_len=2048, pad_id=1000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position = nn.Embedding(max_len, d_model)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead, num_encoder_layers=num_layers,
            num_decoder_layers=num_layers, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.output = nn.Linear(d_model, vocab_size)
        self.d_model = d_model
        self.pad_id = pad_id

    def embed(self, tokens):
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device).unsqueeze(0)
        return self.embedding(tokens) * math.sqrt(self.d_model) + self.position(positions)

    def forward(self, src, tgt):
        src_pad = src.eq(self.pad_id)
        tgt_pad = tgt.eq(self.pad_id)
        mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(1), device=tgt.device
        )
        x = self.transformer(
            src=self.embed(src), tgt=self.embed(tgt), tgt_mask=mask,
            src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad
        )
        return self.output(x)


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for d in dilations:
            self.convs1.append(nn.Conv1d(
                channels, channels, kernel_size, dilation=d,
                padding=(kernel_size * d - d) // 2
            ))
            self.convs2.append(nn.Conv1d(
                channels, channels, kernel_size, padding=kernel_size // 2
            ))

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            y = F.leaky_relu(x, 0.1)
            y = c1(y)
            y = F.leaky_relu(y, 0.1)
            y = c2(y)
            x = x + y
        return x


class UnitHiFiGAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(1000, 256)
        self.pre = nn.Conv1d(256, 512, 7, padding=3)
        rates = [5, 4, 4, 4]
        kernels = [10, 8, 8, 8]
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        channels = 512
        for rate, kernel in zip(rates, kernels):
            next_channels = channels // 2
            self.ups.append(nn.ConvTranspose1d(
                channels, next_channels, kernel_size=kernel, stride=rate,
                padding=(kernel - rate + 1) // 2,
                output_padding=(kernel - rate) % 2
            ))
            self.resblocks.append(nn.ModuleList([
                ResBlock(next_channels, k, (1, 3, 5)) for k in (3, 7, 11)
            ]))
            channels = next_channels
        self.post = nn.Conv1d(channels, 1, 7, padding=3)

    def forward(self, units):
        x = self.embedding(units).transpose(1, 2)
        x = self.pre(x)
        for up, blocks in zip(self.ups, self.resblocks):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            x = sum(block(x) for block in blocks) / len(blocks)
        x = F.leaky_relu(x, 0.1)
        x = self.post(x)
        return torch.tanh(x).squeeze(1)


def load_audio(path):
    audio, sr = sf.read(str(path), dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        divisor = gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, sr // divisor).astype(np.float32)
    return audio


def extract_features(audio):
    print('Loading mHuBERT...')
    processor = AutoFeatureExtractor.from_pretrained(HUBERT_ID)
    model = AutoModel.from_pretrained(HUBERT_ID).to(DEVICE).eval()
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors='pt')
    inputs = {key: val.to(DEVICE) for key, val in inputs.items()}
    with torch.inference_mode():
        result = model(**inputs, output_hidden_states=True)
        features = result.hidden_states[HUBERT_LAYER][0].float().cpu().numpy()
    del model, result, inputs
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return features


def tamil_units_from_features(features, model_path):
    obj = joblib.load(model_path)
    kmeans = obj['model'] if isinstance(obj, dict) and 'model' in obj else obj
    units = kmeans.predict(features.astype(np.float32)).astype(int).tolist()
    if not units or min(units) < 0 or max(units) >= 1000:
        raise ValueError('Tamil K-means returned invalid unit IDs')
    return units


def consecutive_dedup(units):
    return [unit for i, unit in enumerate(units) if i == 0 or unit != units[i - 1]]


def translate_units(tamil_units, checkpoint_path, heads, dedup_source,
                    add_source_eos, embedding_scale, max_output_units):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    pad = int(checkpoint['pad_id'])
    bos = int(checkpoint['bos_id'])
    eos = int(checkpoint['eos_id'])
    model = UnitTransformer(
        vocab_size=int(checkpoint['vocab_size']), pad_id=pad, nhead=heads
    ).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    if not embedding_scale:
        model.embed = lambda tokens: model.embedding(tokens) + model.position(
            torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
        )
    source = consecutive_dedup(tamil_units) if dedup_source else list(tamil_units)
    if add_source_eos:
        source.append(eos)
    if len(source) > model.position.num_embeddings:
        raise ValueError('Tamil sequence exceeds positional embedding length')
    src = torch.tensor([source], dtype=torch.long, device=DEVICE)
    generated = torch.tensor([[bos]], dtype=torch.long, device=DEVICE)
    ended = False
    with torch.inference_mode():
        for _ in range(min(max_output_units, model.position.num_embeddings - 1)):
            logits = model(src, generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token = int(next_token.item())
            if token == eos:
                ended = True
                break
            generated = torch.cat([generated, next_token], dim=1)

            # Detect repeated token cycles
            sequence = generated[0].tolist()

            for cycle_length in range(1, 9):
                repetitions = 8
                window = cycle_length * repetitions

                if len(sequence) < window + 1:
                    continue

                tail = sequence[-window:]
                pattern = tail[:cycle_length]

                if pattern * repetitions == tail:
                    print(
                        f"WARNING: Repetition loop detected "
                        f"(cycle length={cycle_length}, "
                        f"pattern={pattern})"
                    )
                    break
            else:
                continue

            break

    raw = generated[0].tolist()[1:]
    clean = [u for u in raw if 0 <= u < 1000]
    print(f'Translator checkpoint epoch: {checkpoint.get("epoch", "unknown")}')
    print(f'Source units after preprocessing: {len(source)}')
    print(f'Generated units: {len(clean)}; EOS reached: {ended}')
    return clean, ended


def synthesize(units, checkpoint_path, duration):
    if not units:
        raise ValueError('Translator generated no usable English units')
    if duration < 1:
        raise ValueError('Duration must be at least 1')
    expanded = np.repeat(np.asarray(units, dtype=np.int64), duration)
    if expanded.max() >= 1000 or expanded.min() < 0:
        raise ValueError('Vocoder requires IDs 0..999')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    state = checkpoint['generator'] if 'generator' in checkpoint else checkpoint
    generator = UnitHiFiGAN().to(DEVICE)
    generator.load_state_dict(state, strict=True)
    generator.eval()
    print(f'HiFi-GAN checkpoint epoch: {checkpoint.get("epoch", "unknown")}')
    print(f'Expanded units: {len(expanded)}')
    tokens = torch.from_numpy(expanded).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        audio = generator(tokens)[0].cpu().numpy()
    return audio, expanded.tolist()


def play_audio(original_path, translated_path):
    try:
        import sounddevice as sd
    except ImportError:
        print('Playback unavailable: install sounddevice with pip install sounddevice')
        return
    for label, path in [('Original Tamil', original_path), ('Translated English', translated_path)]:
        audio, sr = sf.read(str(path), dtype='float32', always_2d=True)
        print(f'Playing {label}: {path} ({len(audio) / sr:.2f}s)')
        try:
            sd.play(audio, sr)
            sd.wait()
        except Exception as exc:
            print(f'Playback failed for {label}: {exc}')


def main():
    parser = argparse.ArgumentParser(description='Tamil WAV -> English WAV using unit translation')
    parser.add_argument('--audio', required=True)
    parser.add_argument('--tamil-kmeans', default='pretrained_models/tamil_kmeans.joblib')
    parser.add_argument('--checkpoint', default='pretrained_models/best_model.pt')
    parser.add_argument('--generator', default='pretrained_models/best_generator.pt')
    parser.add_argument('--output', default='translated_units.json')
    parser.add_argument('--wav-output', default='translated_english.wav')
    parser.add_argument('--duration', type=int, default=2)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dedup-source', action='store_true')
    parser.add_argument('--source-eos', action='store_true')
    parser.add_argument('--no-embedding-scale', action='store_true')
    parser.add_argument('--max-output-units', type=int, default=MAX_OUTPUT_UNITS)
    parser.add_argument('--no-play', action='store_true')
    args = parser.parse_args()
    for name in ('audio', 'tamil_kmeans', 'checkpoint', 'generator'):
        path = Path(getattr(args, name))
        if not path.is_file():
            parser.error(f'{name} not found: {path}')
    print('Device:', DEVICE)
    print('Reading original Tamil audio...')
    original = load_audio(args.audio)
    print(f'Original audio: {len(original) / SAMPLE_RATE:.2f}s at {SAMPLE_RATE}Hz')
    features = extract_features(original)
    print('mHuBERT features:', features.shape)
    tamil_units = tamil_units_from_features(features, args.tamil_kmeans)
    print('Tamil unit count:', len(tamil_units))
    english_units, ended = translate_units(
        tamil_units, args.checkpoint, args.heads, args.dedup_source,
        args.source_eos, not args.no_embedding_scale, args.max_output_units
    )
    audio, expanded = synthesize(english_units, args.generator, args.duration)
    wav_path = Path(args.wav_output)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), audio, SAMPLE_RATE)
    json_path = Path(args.output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({
        'input_audio': str(args.audio), 'tamil_units': tamil_units,
        'english_units': english_units, 'expanded_english_units': expanded,
        'eos_reached': ended, 'duration_repeat': args.duration,
        'translated_wav': str(wav_path)
    }, indent=2), encoding='utf-8')
    print(f'\nOriginal Tamil: {args.audio} ({len(original) / SAMPLE_RATE:.2f}s)')
    print(f'Translated English: {wav_path} ({len(audio) / SAMPLE_RATE:.2f}s)')
    print(f'Unit JSON: {json_path}')
    if not args.no_play:
        play_audio(args.audio, wav_path)


if __name__ == '__main__':
    main()
