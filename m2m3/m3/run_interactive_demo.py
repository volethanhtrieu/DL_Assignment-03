
import csv
import json
import sys
from pathlib import Path
from _m3_paths import DATA_ROOT, REPO_ROOT

import gradio as gr
import torch
from torchvision import models
from transformers import AutoModel, AutoTokenizer

HERE = DATA_ROOT
ROOT = HERE.parent
REPO = REPO_ROOT

sys.path.insert(0, str(REPO / "m2m3"))
import experiment as exp

RUNS = HERE / "Results/runs/primary"
FEATURES = HERE / "Features/features/primary"

SEED = 42
MODELS = ("image", "text", "concat", "fixed_gate", "gated")
DISPLAY = {
    "image": "Image-only",
    "text": "Text-only",
    "concat": "Concatenation",
    "fixed_gate": "Fixed Gate",
    "gated": "Learned Gated Fusion",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def class_name(index):
    return exp.CLASSES[index].replace("_", " ").title()


print("Loading original M3 encoders...", flush=True)

weights = models.ResNet18_Weights.IMAGENET1K_V1
image_encoder = models.resnet18(weights=weights)
image_encoder.fc = torch.nn.Identity()
image_encoder.eval().to(DEVICE)

image_transform = weights.transforms()

tokenizer = AutoTokenizer.from_pretrained(
    exp.TEXT_MODEL,
    revision=exp.TEXT_REVISION,
)
text_encoder = AutoModel.from_pretrained(
    exp.TEXT_MODEL,
    revision=exp.TEXT_REVISION,
).eval().to(DEVICE)

heads = {}

for name in MODELS:
    path = RUNS / name / f"seed_{SEED}"
    run = json.loads(
        (path / "run.json").read_text(encoding="utf-8")
    )

    assert run["model"] == name
    assert run["seed"] == SEED
    assert run["smoke_only"] is False

    checkpoint = torch.load(
        path / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["model"] == name
    assert checkpoint["seed"] == SEED
    assert checkpoint["best_epoch"] == run["best_epoch"]

    head = exp.Head(name)
    head.load_state_dict(checkpoint["state_dict"])
    head.eval().to(DEVICE)
    heads[name] = head

print("Loaded 5 original M3 checkpoints.", flush=True)


def verify_saved_predictions():
    """Use saved dev features only; no test evaluation."""
    data = exp.load_features(
        FEATURES / "dev.npz",
        expected_split="dev",
    )

    indices = list(range(16))
    image_vectors = torch.as_tensor(
        data["image"][indices], dtype=torch.float32,
        device=DEVICE,
    )
    text_vectors = torch.as_tensor(
        data["text"][indices], dtype=torch.float32,
        device=DEVICE,
    )

    with torch.inference_mode():
        for name in MODELS:
            path = (
                RUNS / name / f"seed_{SEED}"
                / "dev_predictions.csv"
            )

            with path.open(
                encoding="utf-8", newline=""
            ) as f:
                expected = {
                    row["row_id"]: int(row["y_pred"])
                    for row in csv.DictReader(f)
                }

            predictions = heads[name](
                image_vectors, text_vectors
            ).argmax(dim=-1).cpu().tolist()

            for i, predicted in zip(indices, predictions):
                row_id = str(data["row_ids"][i])
                if predicted != expected[row_id]:
                    raise RuntimeError(
                        f"Checkpoint mismatch: {name}, {row_id}"
                    )

    print(
        "DEMO CHECKPOINT VALIDATION PASS: "
        "16 dev samples x 5 models",
        flush=True,
    )


verify_saved_predictions()


@torch.inference_mode()
def predict(image, tweet):
    if image is None:
        raise gr.Error("Please upload an image.")

    if not tweet or not tweet.strip():
        raise gr.Error("Please enter tweet text.")

    normalized = exp.normalise_text(tweet)
    if not normalized:
        raise gr.Error(
            "Tweet contains no usable text after preprocessing."
        )

    # Same image preprocessing as M1/M2.
    image_tensor = image_transform(
        image.convert("RGB")
    ).unsqueeze(0).to(DEVICE)

    image_features = image_encoder(image_tensor)

    # Same text normalization, tokenization and pooling.
    tokens = tokenizer(
        normalized,
        max_length=exp.MAX_TOKENS,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    ids = tokens["input_ids"].to(DEVICE)
    mask = tokens["attention_mask"].to(DEVICE)

    hidden = text_encoder(
        input_ids=ids,
        attention_mask=mask,
    ).last_hidden_state

    expanded_mask = mask.unsqueeze(-1).to(hidden.dtype)

    text_features = (
        (hidden * expanded_mask).sum(dim=1)
        / expanded_mask.sum(dim=1).clamp(min=1)
    )

    comparison = []
    gated_scores = None
    learned_gate = None

    for name in MODELS:
        logits, gate = heads[name](
            image_features,
            text_features,
            return_gate=True,
        )

        probabilities = torch.softmax(
            logits, dim=-1
        ).cpu().numpy()[0]

        prediction = int(probabilities.argmax())
        confidence = float(probabilities[prediction])

        if name == "gated":
            learned_gate = float(gate.item())
            gated_scores = {
                class_name(i): float(probabilities[i])
                for i in range(exp.NUM_CLASSES)
            }

        gate_value = {
            "image": "N/A",
            "text": "N/A",
            "concat": "N/A",
            "fixed_gate": "0.500 (fixed)",
        }.get(name)

        if name == "gated":
            gate_value = f"{learned_gate:.3f} (learned)"

        comparison.append([
            DISPLAY[name],
            class_name(prediction),
            f"{confidence:.3f}",
            gate_value,
        ])

    g = learned_gate

    gate_html = f"""
    <div style="padding:18px;border:1px solid #ddd;
                border-radius:12px;font-family:Arial">
      <h3>Learned Gate — Seed 42</h3>
      <div style="display:flex;height:28px;overflow:hidden;
                  border-radius:6px">
        <div style="width:{100*g:.2f}%;
                    background:#4779C0"></div>
        <div style="width:{100*(1-g):.2f}%;
                    background:#D4A65E"></div>
      </div>
      <p><b>Image coefficient:</b> {g:.3f}</p>
      <p><b>Text coefficient:</b> {1-g:.3f}</p>
      <p style="color:#666;font-size:13px">
        These are fusion coefficients, not causal
        attribution or calibrated importance.
      </p>
    </div>
    """

    return comparison, gated_scores, gate_html



from html import escape
from time import perf_counter
from collections import Counter


CSS = """
body, .gradio-container {
    background: linear-gradient(135deg,#e5f1fa,#e2f3f4,#f4f8fc) !important;
}
.gradio-container {
    width: 100% !important;
    max-width: none !important;
    --body-text-color: #17324d;
    --body-background-fill: #edf5fa;
    --block-background-fill: transparent;
}
#cf-dashboard {
    width: min(1380px, 96%) !important;
    max-width: 1380px !important;
    margin: 20px auto !important;
    gap: 20px !important;
}
.hero-panel {
    padding: 32px;
    border-radius: 28px;
    background: linear-gradient(125deg,#0b2a4a,#1769aa,#16a6b6);
    box-shadow: 0 16px 38px #17324d20;
}
.hero-panel * {
    color: white !important;
}
.hero-panel h1 {
    font-size: clamp(32px,4vw,54px) !important;
    margin: 10px 0 !important;
    letter-spacing: -1.5px;
}
.eyebrow {
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
}
.glass-panel {
    padding: 24px !important;
    border-radius: 28px !important;
    background: rgba(255,255,255,.82) !important;
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    border: 1px solid white !important;
    box-shadow: 0 12px 36px #17324d0d;
    gap: 16px !important;
}
.glass-panel .form,
.glass-panel .group {
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
    gap: 12px !important;
}
.glass-panel h2 {
    color: #0b2a4a !important;
    font-size: 21px !important;
}
.kpi-grid, .model-grid {
    display: grid;
    gap: 14px;
}
.kpi-grid {
    grid-template-columns: repeat(4,minmax(0,1fr));
}
.model-grid {
    grid-template-columns: repeat(5,minmax(0,1fr));
}
.metric, .model-card {
    background: rgba(255,255,255,.86);
    border: 1px solid #d8e6ef;
    border-radius: 22px;
    padding: 20px;
    color: #17324d;
    overflow-wrap: anywhere;
}
.metric strong {
    display: block;
    font-size: 30px;
    color: #1769aa;
    margin-bottom: 5px;
}
.model-card h3 {
    color: #17324d !important;
    font-size: 14px !important;
}
.model-card strong {
    display: block;
    font-size: 18px;
    margin: 12px 0;
}
.model-card.learned {
    background: #e6f5f5;
    border: 1px solid #16a6b6;
}
#cf-inputs, #cf-results, #cf-actions {
    display: grid !important;
    gap: 18px !important;
}
#cf-inputs, #cf-results {
    grid-template-columns: repeat(2,minmax(0,1fr));
}
#cf-actions {
    grid-template-columns: 3fr 1fr;
}
#cf-inputs > *, #cf-results > *, #cf-actions > * {
    min-width: 0 !important;
    width: 100% !important;
}
.cf-field {
    border-radius: 22px !important;
    background: #ffffff !important;
    border: 1px solid #dbe7ef !important;
    overflow: hidden;
}
#run-inference, #reset-inference,
#run-inference button, #reset-inference button {
    border-radius: 999px !important;
    min-height: 52px !important;
    font-weight: 700 !important;
    transition: transform .18s, box-shadow .18s;
}
#run-inference, #run-inference button {
    background: linear-gradient(110deg,#0b2a4a,#1769aa,#16a6b6) !important;
    color: white !important;
    border: 0 !important;
}
#reset-inference, #reset-inference button {
    background: #f1f7fb !important;
    color: #17324d !important;
    border: 1px solid #c9deeb !important;
}
#run-inference:hover, #reset-inference:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px #17324d18;
}
.score-track {
    height: 12px;
    background: #e5edf4;
    border-radius: 999px;
    overflow: hidden;
    margin: 8px 0 16px;
}
.score-fill {
    height: 100%;
    background: linear-gradient(90deg,#1769aa,#16a6b6);
}
.score-label {
    display: flex;
    justify-content: space-between;
    gap: 12px;
}
.status-line {
    padding: 14px 18px;
    border-radius: 16px;
    background: #e8f3fa;
    color: #17324d;
}
@media(max-width:1050px) {
    .model-grid {
        grid-template-columns: repeat(3,minmax(0,1fr));
    }
}
@media(max-width:700px) {
    #cf-dashboard {width: 96% !important;}
    .hero-panel, .glass-panel {padding: 18px !important;}
    .kpi-grid {grid-template-columns: repeat(2,minmax(0,1fr));}
    .model-grid, #cf-inputs, #cf-results, #cf-actions {
        grid-template-columns: 1fr !important;
    }
}
"""

EMPTY = '<div class="status-line">Awaiting inference.</div>'

def dashboard_predict(image, tweet):
    started = perf_counter()

    comparison, scores, gate_html = predict(image, tweet)

    elapsed = (perf_counter() - started) * 1000

    cards = []

    for model, label, score, gate in comparison:
        style = "model-card learned" if model == DISPLAY["gated"] else "model-card"

        cards.append(f"""
        <div class="{style}">
            <h3>{escape(model)}</h3>
            <strong>{escape(label)}</strong>
            <p>Top score: {float(score):.1%}</p>
            <small>Image gate: {escape(gate)}</small>
        </div>
        """)

    cards_html = '<div class="model-grid">' + "".join(cards) + '</div>'

    bars = []

    for label, value in sorted(scores.items(), key=lambda x: -x[1]):
        bars.append(f"""
        <div class="score-label">
            <span>{escape(label)}</span>
            <b>{value:.1%}</b>
        </div>
        <div class="score-track">
            <div class="score-fill" style="width:{100*value:.4f}%"></div>
        </div>
        """)

    scores_html = "".join(bars)

    gate_html = gate_html.replace("#4779C0", "#1769aa")
    gate_html = gate_html.replace("#D4A65E", "#16a6b6")

    counts = Counter(row[1] for row in comparison)
    agreement = max(counts.values())

    unimodal_agreement = (
        "Agree" if comparison[0][1] == comparison[1][1]
        else "Disagree"
    )

    status = f"""
    <div class="status-line">
        <b>Inference complete</b> |
        Backend time: {elapsed:.1f} ms |
        Largest agreement: {agreement}/5 models |
        Unimodal predictions: {unimodal_agreement}
    </div>
    """

    return cards_html, scores_html, gate_html, status



WAIT_MODELS = '<div class="model-grid">' + "".join(
    f'<div class="model-card{" learned" if name == "gated" else ""}">'
    f'<h3>{escape(DISPLAY[name])}</h3>'
    '<strong>Awaiting inference</strong>'
    '<small>No prediction yet</small></div>'
    for name in MODELS
) + '</div>'

WAIT_SCORES = "".join(
    f'<div class="score-label"><span>{escape(class_name(i))}</span>'
    '<span>--</span></div><div class="score-track"></div>'
    for i in range(exp.NUM_CLASSES)
)

WAIT_GATE = """
<div class="score-label"><b>Image</b><b>Text</b></div>
<div class="score-track"></div>
<p>Run inference to inspect modality coefficients.</p>
"""

with gr.Blocks(
    title="CrisisFusion | Group Goat",
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="cyan"
    ),
    css=CSS,
    fill_width=True
) as demo:

    with gr.Column(elem_id="cf-dashboard"):

        gr.HTML("""
        <div class="hero-panel">
            <div class="eyebrow">CO3133 / GROUP GOAT</div>
            <h1>CrisisFusion.</h1>
            <p>Multimodal Humanitarian Research Dashboard</p>
            <p>ResNet-18 + DistilBERT | Seed 42</p>
        </div>
        """)

        gr.HTML("""
        <div class="kpi-grid">
            <div class="metric"><strong>5</strong>Model variants</div>
            <div class="metric"><strong>7,938</strong>Dataset pairs</div>
            <div class="metric"><strong>79.86%</strong>Learned gate test Macro-F1</div>
            <div class="metric"><strong>3</strong>Experimental seeds</div>
        </div>
        """)

        with gr.Column(elem_classes=["glass-panel"]):
            gr.Markdown("## 01. Input modalities")

            with gr.Row(elem_id="cf-inputs"):
                with gr.Column(min_width=0):
                    image_input = gr.Image(
                        type="pil", image_mode="RGB",
                        label="Image modality", height=280,
                        elem_classes=["cf-field"]
                    )
                with gr.Column(min_width=0):
                    tweet_input = gr.Textbox(
                        label="Text modality", lines=10,
                        placeholder="Enter a humanitarian event description...",
                        elem_classes=["cf-field"]
                    )

            with gr.Row(elem_id="cf-actions"):
                run_button = gr.Button(
                    "Run inference",
                    variant="primary",
                    elem_id="run-inference"
                )
                reset_button = gr.Button(
                    "Reset",
                    elem_id="reset-inference"
                )

            status_output = gr.HTML(value=EMPTY)

        with gr.Column(elem_classes=["glass-panel"]):
            gr.Markdown("## 02. Model comparison")
            model_output = gr.HTML(value=WAIT_MODELS)

        with gr.Row(elem_id="cf-results"):
            with gr.Column(elem_classes=["glass-panel"], min_width=0):
                gr.Markdown("## 03. Learned gate class scores")
                probability_output = gr.HTML(value=WAIT_SCORES)

            with gr.Column(elem_classes=["glass-panel"], min_width=0):
                gr.Markdown("## 04. Modality weighting")
                gate_output = gr.HTML(value=WAIT_GATE)

        with gr.Accordion("Scientific interpretation and limitations", open=False):
            gr.Markdown("""
- Softmax scores are not calibrated probabilities.
- Gate coefficients are not causal feature importance.
- Model agreement does not establish correctness.
- Backend timing is not a controlled latency benchmark.
- Demo uses seed 42; research KPIs summarize three seeds.
- Educational demonstration, not verified disaster reports.
- No retraining occurs.
            """)

    run_button.click(
        fn=dashboard_predict,
        inputs=[image_input, tweet_input],
        outputs=[
            model_output, probability_output,
            gate_output, status_output
        ]
    )

    reset_button.click(
        fn=lambda: (None, "", WAIT_MODELS, WAIT_SCORES, WAIT_GATE, EMPTY),
        inputs=[],
        outputs=[
            image_input, tweet_input,
            model_output, probability_output,
            gate_output, status_output
        ]
    )


demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    print("Launching Group Goat Demo...", flush=True)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True,
    )
