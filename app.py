"""Serve the local sentiment workspace and the notebook's exported classifier."""

import asyncio
import logging
from pathlib import Path

import torch
from aiohttp import web
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "bert-base-uncased-sentiment-model"
STATIC = ROOT / "static"
MAX_CHARS = 10_000


class Classifier:
    def __init__(self, path=MODEL_DIR, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        ).to(self.device).eval()
        config = self.model.config
        self.labels = [config.id2label[i] for i in range(config.num_labels)]
        if any(config.label2id[label] != i for i, label in enumerate(self.labels)):
            raise ValueError("Inconsistent label mappings in the exported model.")
        self.max_tokens = min(config.max_position_embeddings, self.tokenizer.model_max_length)

    def metadata(self):
        return {
            "labels": self.labels,
            "architecture": type(self.model).__name__,
            "parameters": self.model.num_parameters(),
            "device": self.device.type.upper(),
            "max_tokens": self.max_tokens,
            "max_chars": MAX_CHARS,
        }

    @torch.inference_mode()
    def predict(self, text):
        # Use the saved tokenizer's own normalization and special tokens.
        encoded = self.tokenizer(
            text, truncation=True, max_length=self.max_tokens, return_tensors="pt"
        )
        truncated = bool(encoded.encodings[0].overflowing)
        logits = self.model(**encoded.to(self.device)).logits[0]
        scores = torch.softmax(logits, dim=-1).tolist()
        return {
            "prediction": self.labels[logits.argmax().item()],
            "probabilities": dict(zip(self.labels, scores, strict=True)),
            "truncated": truncated,
        }


def create_app(classifier):
    app = web.Application(client_max_size=128 * 1024)
    inference_lock = asyncio.Lock()

    async def index(request):
        return web.FileResponse(STATIC / "index.html")

    async def info(request):
        return web.json_response(classifier.metadata())

    async def analyze(request):
        if request.content_type != "application/json":
            return web.json_response({"error": "Send JSON with a text field."}, status=415)
        try:
            body = await request.json()
        except (ValueError, LookupError):
            return web.json_response({"error": "Invalid JSON."}, status=400)
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str) or not text.strip():
            return web.json_response({"error": "Enter some text to analyze."}, status=400)
        if len(text) > MAX_CHARS:
            return web.json_response({"error": f"Use at most {MAX_CHARS:,} characters."}, status=400)
        try:
            text.encode("utf-8")
        except UnicodeError:
            return web.json_response({"error": "Invalid Unicode text."}, status=400)
        try:
            async with inference_lock:
                result = await asyncio.to_thread(classifier.predict, text)
        except Exception:
            logging.exception("Inference failed")
            return web.json_response({"error": "Analysis failed. Please try again."}, status=500)
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    app.router.add_get("/", index)
    app.router.add_get("/api/model", info)
    app.router.add_post("/api/analyze", analyze)
    app.router.add_static("/static/", STATIC)
    return app


if __name__ == "__main__":
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise SystemExit(
            f"Missing BERT weights in {MODEL_DIR}. Restore the full model export "
            "or run bert_sentiment_finetuning.ipynb through the export step. "
            "See README.md for setup instructions."
        )
    web.run_app(create_app(Classifier()), host="127.0.0.1", port=8000)
