
import argparse
import base64
import html
import io
import json
import math
from collections import Counter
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_RATE = 16000
HUBERT_ID = "utter-project/mHuBERT-147"
HUBERT_LAYER = 11

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR = Path("s2st_demo_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_OUTPUT_UNITS = 1500


# ============================================================
# PRINTING UTILITIES
# ============================================================

def section(title):
    print("\n" + "=" * 75, flush=True)
    print(title, flush=True)
    print("=" * 75, flush=True)


def show_array(name, array, limit=30):
    arr = np.asarray(array)

    print(f"\n{name}", flush=True)
    print("Shape:", arr.shape, flush=True)
    print("Data type:", arr.dtype, flush=True)
    print("First values:", arr.flatten()[:limit].tolist(), flush=True)


def show_units(name, units, limit=50):
    units = list(units)

    print(f"\n{name}", flush=True)
    print("Total units:", len(units), flush=True)
    print("First units:", units[:limit], flush=True)
    print("Unique units:", len(set(units)), flush=True)
    print(
        "Most frequent:",
        Counter(units).most_common(10),
        flush=True
    )


def save_json(filename, data):
    path = OUTPUT_DIR / filename

    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    print("Saved:", path, flush=True)


# ============================================================
# MODEL 1: UNIT TRANSFORMER
# Matches the architecture of your existing translation code
# ============================================================

class UnitTransformer(nn.Module):

    def __init__(
        self,
        vocab_size=1003,
        d_model=256,
        nhead=4,
        num_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        max_len=2048,
        pad_id=1000
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id
        )

        self.position = nn.Embedding(
            max_len,
            d_model
        )

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.output = nn.Linear(
            d_model,
            vocab_size
        )

        self.d_model = d_model
        self.pad_id = pad_id

    def embed(self, tokens):

        length = tokens.shape[1]

        positions = torch.arange(
            length,
            device=tokens.device
        ).unsqueeze(0)

        return (
            self.embedding(tokens)
            * math.sqrt(self.d_model)
            + self.position(positions)
        )

    def forward(self, src, tgt):

        src_pad = src.eq(self.pad_id)
        tgt_pad = tgt.eq(self.pad_id)

        mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(1),
            device=tgt.device
        )

        x = self.transformer(
            src=self.embed(src),
            tgt=self.embed(tgt),
            tgt_mask=mask,
            src_key_padding_mask=src_pad,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad
        )

        return self.output(x)


# ============================================================
# MODEL 2: HIFI-GAN VOCODER
# ============================================================

class ResBlock(nn.Module):

    def __init__(
        self,
        channels,
        kernel_size=3,
        dilations=(1, 3, 5)
    ):
        super().__init__()

        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()

        for d in dilations:

            self.convs1.append(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    dilation=d,
                    padding=(kernel_size * d - d) // 2
                )
            )

            self.convs2.append(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    padding=kernel_size // 2
                )
            )

    def forward(self, x):

        for c1, c2 in zip(
            self.convs1,
            self.convs2
        ):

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

        self.pre = nn.Conv1d(
            256,
            512,
            7,
            padding=3
        )

        rates = [5, 4, 4, 4]
        kernels = [10, 8, 8, 8]

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        channels = 512

        for rate, kernel in zip(
            rates,
            kernels
        ):

            next_channels = channels // 2

            self.ups.append(
                nn.ConvTranspose1d(
                    channels,
                    next_channels,
                    kernel_size=kernel,
                    stride=rate,
                    padding=(kernel - rate + 1) // 2,
                    output_padding=(kernel - rate) % 2
                )
            )

            self.resblocks.append(
                nn.ModuleList([
                    ResBlock(next_channels, k)
                    for k in (3, 7, 11)
                ])
            )

            channels = next_channels

        self.post = nn.Conv1d(
            channels,
            1,
            7,
            padding=3
        )

    def forward(self, units):

        x = self.embedding(units).transpose(1, 2)
        x = self.pre(x)

        for up, blocks in zip(
            self.ups,
            self.resblocks
        ):

            x = F.leaky_relu(x, 0.1)
            x = up(x)

            x = sum(
                block(x) for block in blocks
            ) / len(blocks)

        x = F.leaky_relu(x, 0.1)
        x = self.post(x)

        return torch.tanh(x).squeeze(1)


# ============================================================
# STAGE 1: LOAD TAMIL AUDIO
# ============================================================

def load_audio(path):

    section("STAGE 1: ORIGINAL TAMIL AUDIO")

    audio, sr = sf.read(
        str(path),
        dtype="float32",
        always_2d=True
    )

    audio = audio.mean(axis=1)

    print("Original sample rate:", sr)
    print("Original samples:", len(audio))

    if sr != SAMPLE_RATE:

        divisor = gcd(sr, SAMPLE_RATE)

        audio = resample_poly(
            audio,
            SAMPLE_RATE // divisor,
            sr // divisor
        ).astype(np.float32)

    print("Final sample rate:", SAMPLE_RATE)
    print("Duration:", len(audio) / SAMPLE_RATE)
    print("Amplitude min:", float(audio.min()))
    print("Amplitude max:", float(audio.max()))

    show_array(
        "Actual audio waveform samples",
        audio
    )

    return audio


# ============================================================
# STAGE 2: mHuBERT FEATURE EXTRACTION
# ============================================================

def extract_features(audio):

    section("STAGE 2: mHuBERT FEATURE EXTRACTION")

    print("Loading:", HUBERT_ID)

    processor = AutoFeatureExtractor.from_pretrained(
        HUBERT_ID
    )

    model = AutoModel.from_pretrained(
        HUBERT_ID
    ).to(DEVICE).eval()

    inputs = processor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )

    inputs = {
        k: v.to(DEVICE)
        for k, v in inputs.items()
    }

    with torch.inference_mode():

        result = model(
            **inputs,
            output_hidden_states=True
        )

        features = (
            result.hidden_states[HUBERT_LAYER][0]
            .float()
            .cpu()
            .numpy()
        )

    print("Feature shape:", features.shape)
    print("Feature mean:", float(features.mean()))
    print("Feature std:", float(features.std()))
    print("NaN count:", int(np.isnan(features).sum()))
    print("Inf count:", int(np.isinf(features).sum()))

    print("\nFirst 3 frames, first 12 dimensions:")

    print(
        np.array2string(
            features[:3, :12],
            precision=4
        )
    )

    np.save(
        OUTPUT_DIR / "hubert_features.npy",
        features
    )

    del model, result, inputs

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return features


# ============================================================
# STAGE 3: TAMIL K-MEANS UNIT GENERATION
# ============================================================

def generate_tamil_units(features, model_path):

    section("STAGE 3: TAMIL K-MEANS UNITS")

    obj = joblib.load(model_path)

    kmeans = (
        obj["model"]
        if isinstance(obj, dict) and "model" in obj
        else obj
    )

    units = kmeans.predict(
        features.astype(np.float32)
    ).astype(int).tolist()

    if not units or min(units) < 0 or max(units) >= 1000:
        raise ValueError("Invalid Tamil K-means units")

    show_units(
        "Actual Tamil discrete speech units",
        units
    )

    save_json(
        "tamil_units.json",
        units
    )

    return units


# ============================================================
# STAGE 4: TRANSLATE TAMIL UNITS TO ENGLISH UNITS
# ============================================================

def consecutive_dedup(units):

    return [
        u for i, u in enumerate(units)
        if i == 0 or u != units[i - 1]
    ]


def translate_units(
    tamil_units,
    checkpoint_path,
    heads=4,
    dedup_source=False,
    add_source_eos=False,
    embedding_scale=True,
    max_output_units=MAX_OUTPUT_UNITS,
    debug_every=1
):

    section("STAGE 4: TRANSFORMER TRANSLATION")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    pad = int(checkpoint["pad_id"])
    bos = int(checkpoint["bos_id"])
    eos = int(checkpoint["eos_id"])

    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("PAD token:", pad)
    print("BOS token:", bos)
    print("EOS token:", eos)

    model = UnitTransformer(
        vocab_size=int(checkpoint["vocab_size"]),
        pad_id=pad,
        nhead=heads
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    if not embedding_scale:

        model.embed = lambda tokens: (
            model.embedding(tokens)
            + model.position(
                torch.arange(
                    tokens.shape[1],
                    device=tokens.device
                ).unsqueeze(0)
            )
        )

    source = (
        consecutive_dedup(tamil_units)
        if dedup_source
        else list(tamil_units)
    )

    if add_source_eos:
        source.append(eos)

    if len(source) > model.position.num_embeddings:
        raise ValueError("Source sequence too long")

    show_units(
        "Transformer input Tamil units",
        source
    )

    src = torch.tensor(
        [source],
        dtype=torch.long,
        device=DEVICE
    )

    generated = torch.tensor(
        [[bos]],
        dtype=torch.long,
        device=DEVICE
    )

    predictions = []
    ended = False

    print("\nGENERATING ENGLISH UNITS")
    print("-" * 75)

    with torch.inference_mode():

        for step in range(
            min(
                max_output_units,
                model.position.num_embeddings - 1
            )
        ):

            logits = model(src, generated)

            probabilities = torch.softmax(
                logits[:, -1, :],
                dim=-1
            )

            top_probs, top_ids = torch.topk(
                probabilities,
                k=min(5, probabilities.shape[-1]),
                dim=-1
            )

            token = int(top_ids[0, 0].item())
            confidence = float(top_probs[0, 0].item())

            top5 = [
                {
                    "unit": int(idx),
                    "probability": round(float(prob), 6)
                }
                for idx, prob in zip(
                    top_ids[0].tolist(),
                    top_probs[0].tolist()
                )
            ]

            predictions.append({
                "step": step + 1,
                "predicted_unit": token,
                "confidence": confidence,
                "top5": top5
            })

            if (
                step % debug_every == 0
                or token == eos
            ):

                print(
                    f"Step {step + 1:04d} | "
                    f"Unit {token:04d} | "
                    f"Confidence {confidence:.4f} | "
                    f"Top 5: {top5}",
                    flush=True
                )

            if token == eos:
                ended = True
                break

            generated = torch.cat(
                [
                    generated,
                    torch.tensor(
                        [[token]],
                        dtype=torch.long,
                        device=DEVICE
                    )
                ],
                dim=1
            )

            # Stop if an 8-fold repeating pattern is detected.
            sequence = generated[0].tolist()
            repetition_found = False

            for cycle_length in range(1, 9):

                repetitions = 8
                window = cycle_length * repetitions

                if len(sequence) < window + 1:
                    continue

                tail = sequence[-window:]
                pattern = tail[:cycle_length]

                if pattern * repetitions == tail:

                    print(
                        "WARNING: Repetition loop detected:",
                        pattern,
                        flush=True
                    )

                    repetition_found = True
                    break

            if repetition_found:
                break

    raw_units = generated[0].tolist()[1:]

    english_units = [
        u for u in raw_units
        if 0 <= u < 1000
    ]

    show_units(
        "Generated English units",
        english_units
    )

    print("EOS reached:", ended)

    save_json(
        "transformer_predictions.json",
        predictions
    )

    save_json(
        "english_units.json",
        english_units
    )

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return english_units, predictions, ended


# ============================================================
# STAGE 5: HIFI-GAN AUDIO SYNTHESIS
# ============================================================

def synthesize(units, checkpoint_path, duration=2):

    section("STAGE 5: HIFI-GAN SYNTHESIS")

    if not units:
        raise ValueError("No English units generated")

    if duration < 1:
        raise ValueError("Duration must be >= 1")

    expanded = np.repeat(
        np.asarray(units, dtype=np.int64),
        duration
    )

    show_units(
        "Expanded English units",
        expanded.tolist()
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    state = (
        checkpoint["generator"]
        if "generator" in checkpoint
        else checkpoint
    )

    generator = UnitHiFiGAN().to(DEVICE)

    generator.load_state_dict(
        state,
        strict=True
    )

    generator.eval()

    print("Generator checkpoint epoch:",
          checkpoint.get("epoch"))

    tokens = torch.from_numpy(
        expanded
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        audio = generator(tokens)[0].cpu().numpy()

    print("Generated samples:", len(audio))
    print("Duration:", len(audio) / SAMPLE_RATE)
    print("Min amplitude:", float(audio.min()))
    print("Max amplitude:", float(audio.max()))

    show_array(
        "Generated waveform samples",
        audio
    )

    sf.write(
        str(OUTPUT_DIR / "translated_english.wav"),
        audio,
        SAMPLE_RATE
    )

    save_json(
        "expanded_english_units.json",
        expanded.tolist()
    )

    return audio, expanded.tolist()


# ============================================================
# VISUALIZATION UTILITIES
# ============================================================

def plot_to_base64():

    buffer = io.BytesIO()

    plt.savefig(
        buffer,
        format="png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close()

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def waveform_plot(audio, title):

    plt.figure(figsize=(12, 2.5))

    times = np.arange(len(audio)) / SAMPLE_RATE

    # Downsample plotted points for large audio.
    stride = max(1, len(audio) // 12000)

    plt.plot(
        times[::stride],
        audio[::stride],
        linewidth=0.7
    )

    plt.title(title)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(alpha=0.2)

    return plot_to_base64()


def feature_plot(features):

    plt.figure(figsize=(12, 4))

    plt.imshow(
        features.T,
        aspect="auto",
        origin="lower",
        cmap="viridis"
    )

    plt.colorbar(label="Feature value")
    plt.title("Actual mHuBERT Feature Matrix")
    plt.xlabel("Frame index")
    plt.ylabel("Feature dimension")

    return plot_to_base64()


def units_plot(units, title):

    plt.figure(figsize=(12, 2.8))

    plt.plot(
        np.arange(len(units)),
        units,
        linewidth=1
    )

    plt.title(title)
    plt.xlabel("Sequence position")
    plt.ylabel("Unit ID")
    plt.ylim(-20, 1020)
    plt.grid(alpha=0.2)

    return plot_to_base64()


def confidence_plot(predictions):

    plt.figure(figsize=(12, 2.8))

    values = [
        p["confidence"]
        for p in predictions
    ]

    plt.plot(
        range(1, len(values) + 1),
        values
    )

    plt.title("Transformer Prediction Confidence")
    plt.xlabel("Generated token position")
    plt.ylabel("Top-token probability")
    plt.ylim(0, 1)
    plt.grid(alpha=0.2)

    return plot_to_base64()


def audio_to_base64(audio):

    buffer = io.BytesIO()

    sf.write(
        buffer,
        audio,
        SAMPLE_RATE,
        format="WAV"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def unit_text(units):

    return " ".join(str(u) for u in units)


# ============================================================
# GENERATE HTML PRESENTATION
# ============================================================

def create_html(
    original,
    features,
    tamil_units,
    english_units,
    expanded_units,
    predictions,
    translated,
    ended,
    audio_path
):

    section("STAGE 6: CREATING VISUAL DEMO")

    original_wave = waveform_plot(
        original,
        "Original Tamil Speech Waveform"
    )

    feature_image = feature_plot(features)

    tamil_image = units_plot(
        tamil_units,
        "Tamil K-means Unit Sequence"
    )

    english_image = units_plot(
        english_units,
        "Generated English Unit Sequence"
    )

    confidence_image = confidence_plot(predictions)

    translated_wave = waveform_plot(
        translated,
        "Generated English Speech Waveform"
    )

    original_audio = audio_to_base64(original)
    translated_audio = audio_to_base64(translated)

    def img(data):
        return (
            '<img src="data:image/png;base64,'
            + data
            + '">'
        )

    def audio_player(data):
        return (
            '<audio controls src="data:audio/wav;base64,'
            + data
            + '"></audio>'
        )

    def code_block(text):
        return (
            "<pre>"
            + html.escape(str(text))
            + "</pre>"
        )

    def stage(number, title, description, content):
        return f"""
        <section>
            <div class="stage">STAGE {number}</div>
            <h2>{title}</h2>
            <p>{description}</p>
            {content}
        </section>
        """

    tamil_preview = unit_text(tamil_units[:100])
    english_preview = unit_text(english_units[:100])
    expanded_preview = unit_text(expanded_units[:100])

    feature_preview = np.array2string(
        features[:5, :12],
        precision=4
    )

    prediction_preview = json.dumps(
        predictions[:15],
        indent=2
    )

    content = ""

    content += stage(
        1,
        "Original Tamil Speech",
        "The original Tamil waveform is loaded and resampled to 16 kHz.",
        f"""
        <p><b>Input:</b> {html.escape(str(audio_path))}</p>
        <p><b>Duration:</b> {len(original)/SAMPLE_RATE:.2f} seconds</p>
        {audio_player(original_audio)}
        {img(original_wave)}
        <details>
          <summary>View numerical waveform samples</summary>
          {code_block(original[:100].tolist())}
        </details>
        """
    )

    content += stage(
        2,
        "mHuBERT Feature Extraction",
        "The pretrained speech encoder converts the waveform into continuous numerical feature vectors.",
        f"""
        <p><b>Feature matrix:</b> {features.shape}</p>
        <p><b>Layer:</b> {HUBERT_LAYER}</p>
        {img(feature_image)}
        <h3>Actual extracted feature values</h3>
        {code_block(feature_preview)}
        <p>Full feature matrix saved in hubert_features.npy.</p>
        """
    )

    content += stage(
        3,
        "Tamil K-means Quantization",
        "Each mHuBERT frame is assigned a discrete cluster ID.",
        f"""
        <p><b>Number of units:</b> {len(tamil_units)}</p>
        <p><b>Unique units:</b> {len(set(tamil_units))}</p>
        {img(tamil_image)}
        <h3>Actual Tamil unit IDs</h3>
        {code_block(tamil_preview)}
        <details>
          <summary>Show all Tamil units</summary>
          {code_block(unit_text(tamil_units))}
        </details>
        """
    )

    content += stage(
        4,
        "Transformer Speech Unit Translation",
        "The Transformer predicts English-side discrete speech units autoregressively from the Tamil-side units.",
        f"""
        <h3>Tamil input units</h3>
        {code_block(tamil_preview)}
        <h3>Generated English units</h3>
        {code_block(english_preview)}
        <p><b>Generated units:</b> {len(english_units)}</p>
        <p><b>EOS reached:</b> {ended}</p>
        {img(english_image)}
        {img(confidence_image)}
        <h3>Actual token predictions and probabilities</h3>
        {code_block(prediction_preview)}
        <details>
          <summary>Show all English units</summary>
          {code_block(unit_text(english_units))}
        </details>
        <details>
          <summary>Show all token predictions</summary>
          {code_block(json.dumps(predictions, indent=2))}
        </details>
        """
    )

    content += stage(
        5,
        "HiFi-GAN Speech Synthesis",
        "Predicted English units are expanded and converted into an audio waveform by the trained generator.",
        f"""
        <p><b>Expanded unit count:</b> {len(expanded_units)}</p>
        <h3>Expanded units</h3>
        {code_block(expanded_preview)}
        {img(translated_wave)}
        <p><b>Output duration:</b> {len(translated)/SAMPLE_RATE:.2f} seconds</p>
        <h3>Generated English audio</h3>
        {audio_player(translated_audio)}
        <details>
          <summary>Show all expanded units</summary>
          {code_block(unit_text(expanded_units))}
        </details>
        """
    )

    content += stage(
        6,
        "End-to-End Result",
        "Listen to the input Tamil speech and the generated output speech.",
        f"""
        <div class="compare">
          <div>
            <h3>Original Tamil</h3>
            {audio_player(original_audio)}
          </div>
          <div>
            <h3>Generated English</h3>
            {audio_player(translated_audio)}
          </div>
        </div>
        <p>
          These are the actual outputs of the loaded models.
          The numerical units are not text transcriptions.
          Speech intelligibility and translation accuracy
          must be assessed separately.
        </p>
        """
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tamil to English S2ST Demo</title>

<style>
body {{
    margin: 0;
    font-family: Arial, sans-serif;
    background: #0b1020;
    color: #e5e7eb;
    line-height: 1.6;
}}

header {{
    text-align: center;
    padding: 60px 20px;
    background: linear-gradient(135deg, #172554, #312e81);
}}

header h1 {{
    font-size: 38px;
    margin-bottom: 10px;
}}

header p {{
    font-size: 18px;
    color: #cbd5e1;
}}

main {{
    max-width: 1100px;
    margin: auto;
    padding: 24px;
}}

section {{
    background: #151e32;
    padding: 32px;
    margin-bottom: 28px;
    border-radius: 16px;
    border: 1px solid #334155;
}}

.stage {{
    color: #93c5fd;
    font-weight: bold;
    letter-spacing: 2px;
}}

h2 {{
    font-size: 27px;
    color: #ffffff;
}}

h3 {{
    color: #bfdbfe;
}}

img {{
    width: 100%;
    height: auto;
    background: white;
    border-radius: 10px;
    margin: 16px 0;
}}

pre {{
    background: #020617;
    border: 1px solid #334155;
    color: #86efac;
    padding: 18px;
    border-radius: 10px;
    overflow-x: auto;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    max-height: 350px;
    overflow-y: auto;
}}

audio {{
    width: 100%;
    margin: 12px 0;
}}

summary {{
    cursor: pointer;
    padding: 12px;
    color: #93c5fd;
    font-weight: bold;
}}

details {{
    margin: 12px 0;
}}

.compare {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
}}

.compare > div {{
    background: #020617;
    padding: 20px;
    border-radius: 12px;
}}

@media(max-width: 700px) {{
    .compare {{
        grid-template-columns: 1fr;
    }}
}}

@media print {{
    body {{
        background: white;
        color: black;
    }}
    section {{
        background: white;
        color: black;
        break-inside: avoid;
    }}
    h2, h3 {{
        color: black;
    }}
}}
</style>
</head>

<body>

<header>
    <h1>Tamil → English Speech-to-Speech Translation</h1>
    <p>Visualizing the Actual Intermediate Model Outputs</p>
    <p>mHuBERT → K-means → Unit Transformer → HiFi-GAN</p>
</header>

<main>
{content}
</main>

</body>
</html>
"""

    output = OUTPUT_DIR / "S2ST_DEMO.html"

    output.write_text(
        page,
        encoding="utf-8"
    )

    print("\nHTML presentation created:", output.resolve())

    return output


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audio",
        required=True
    )

    parser.add_argument(
        "--tamil-kmeans",
        required=True
    )

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--generator",
        required=True
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=2
    )

    parser.add_argument(
        "--heads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--dedup-source",
        action="store_true"
    )

    parser.add_argument(
        "--source-eos",
        action="store_true"
    )

    parser.add_argument(
        "--no-embedding-scale",
        action="store_true"
    )

    parser.add_argument(
        "--max-output-units",
        type=int,
        default=MAX_OUTPUT_UNITS
    )

    parser.add_argument(
        "--debug-every",
        type=int,
        default=1
    )

    args = parser.parse_args()

    for name in (
        "audio",
        "tamil_kmeans",
        "checkpoint",
        "generator"
    ):
        if not Path(getattr(args, name)).is_file():
            parser.error(
                f"File not found: {getattr(args, name)}"
            )

    if args.debug_every < 1:
        parser.error("--debug-every must be >= 1")

    print("Device:", DEVICE)

    original = load_audio(args.audio)

    features = extract_features(original)

    tamil_units = generate_tamil_units(
        features,
        args.tamil_kmeans
    )

    english_units, predictions, ended = translate_units(
        tamil_units,
        args.checkpoint,
        heads=args.heads,
        dedup_source=args.dedup_source,
        add_source_eos=args.source_eos,
        embedding_scale=not args.no_embedding_scale,
        max_output_units=args.max_output_units,
        debug_every=args.debug_every
    )

    translated, expanded_units = synthesize(
        english_units,
        args.generator,
        duration=args.duration
    )

    save_json(
        "demo_summary.json",
        {
            "input_audio": args.audio,
            "sample_rate": SAMPLE_RATE,
            "original_duration": len(original) / SAMPLE_RATE,
            "feature_shape": list(features.shape),
            "tamil_unit_count": len(tamil_units),
            "english_unit_count": len(english_units),
            "expanded_unit_count": len(expanded_units),
            "eos_reached": ended,
            "translated_duration": len(translated) / SAMPLE_RATE
        }
    )

    report = create_html(
        original,
        features,
        tamil_units,
        english_units,
        expanded_units,
        predictions,
        translated,
        ended,
        args.audio
    )

    section("DEMO COMPLETE")

    print("Open this file in Chrome:")
    print(report.resolve())


if __name__ == "__main__":
    main()
