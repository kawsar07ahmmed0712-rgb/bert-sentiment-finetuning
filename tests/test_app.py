"""Integration checks against the exported weights. Run from the repository root."""

import unittest

import torch
from aiohttp.test_utils import AioHTTPTestCase

from app import MAX_CHARS, Classifier, create_app


class SentimentTests(AioHTTPTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Keep the GPU available for a running instance of the web app.
        cls.classifier = Classifier(device="cpu")

    async def get_application(self):
        return create_app(self.classifier)

    async def analyze(self, text):
        response = await self.client.post("/api/analyze", json={"text": text})
        self.assertEqual(response.status, 200)
        return await response.json()

    async def test_saved_label_order_and_predictions(self):
        model = self.classifier.model
        meta = await (await self.client.get("/api/model")).json()
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        self.assertEqual(meta["labels"], labels)
        self.assertEqual(meta["max_tokens"], 512)

        # Same inputs and direct forward pass as in the notebook.
        for text in (
            "I am super happy today. I got it done. Finally!!😥",
            "hello, how are you?",
            "love you",
            "dont give me food",
        ):
            with self.subTest(text=text):
                encoded = self.classifier.tokenizer(text, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    logits = model(**encoded).logits[0]
                result = await self.analyze(text)
                self.assertFalse(result["truncated"])
                self.assertEqual(result["prediction"], labels[logits.argmax().item()])
                scores = result["probabilities"]
                self.assertEqual(set(scores), set(labels))
                self.assertAlmostEqual(sum(scores.values()), 1, places=6)
                for name, expected in zip(labels, logits.softmax(0).tolist(), strict=True):
                    self.assertAlmostEqual(scores[name], expected, places=5)

    async def test_token_limit_accounts_for_special_tokens(self):
        fits = await self.analyze("word " * 510)
        longer = await self.analyze("word " * 511)
        self.assertFalse(fits["truncated"])
        self.assertTrue(longer["truncated"])
        self.assertEqual(fits["prediction"], longer["prediction"])

    async def test_invalid_input(self):
        for data in ({}, [], {"text": 17}, {"text": "  "}, {"text": "x" * (MAX_CHARS + 1)}):
            response = await self.client.post("/api/analyze", json=data)
            self.assertEqual(response.status, 400)
            self.assertIn("error", await response.json())
        response = await self.client.post("/api/analyze", data="unstructured")
        self.assertEqual(response.status, 415)
        malformed = await self.client.post(
            "/api/analyze", data="{", headers={"Content-Type": "application/json"}
        )
        self.assertEqual(malformed.status, 400)


if __name__ == "__main__":
    unittest.main()
