# Sentiment Lab

Fine-tune BERT to recognize six emotions in English tweets, then explore its predictions in a local web app. The [training notebook](bert_sentiment_finetuning.ipynb) includes the original plots, training history, test results and sample predictions.

![Sentiment Lab showing the text editor and six emotion probabilities](docs/desktop.png)

[Tablet preview](docs/tablet.png) · [Mobile preview](docs/mobile.png) · [Local setup](#local-setup) · [API](#api)

## Model and results

The notebook fine-tunes `bert-base-uncased` on 16,000 examples from the [Twitter emotion dataset](https://github.com/laxmimerit/All-CSV-ML-Data-Files-Download/blob/master/twitter_multi_class_sentiment.csv). Each example has one label from **sadness, joy, love, anger, fear and surprise**.

| Metric | Saved test run |
| --- | ---: |
| Accuracy | 92.84% |
| Weighted F1 | 0.9284 |
| Test examples | 3,200 |

The stratified split reserves 11,200 examples for training and 1,600 for validation. Training ran for 10 epochs with a batch size of 64 and a learning rate of `2e-5`. The split has no fixed random seed, so reruns can produce different scores.

Performance varies by emotion. On the held-out set, joy reached an F1 of 0.95 across 1,072 examples. Surprise reached 0.80 across 115 examples. The classifier always selects one emotion, including for neutral, sarcastic or ambiguous text. Confidence is the highest softmax probability and can be high even for an incorrect prediction.

## Local setup

Use Python 3.12 and run commands from the repository root. The browser interface uses plain HTML, CSS and JavaScript. Python serves the interface and runs inference in the same process.

**The trained weights and intermediate checkpoints are excluded from Git.** A fresh clone needs the complete model export or a training run before the app can start. You can read the notebook and its saved results without running any code.

### 1. Create a virtual environment

```bash
git clone https://github.com/kawsar07ahmmed0712-rgb/bert-sentiment-finetuning.git
cd bert-sentiment-finetuning
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

### 2. Prepare the model

**If you have the export**, put the entire `bert-base-uncased-sentiment-model/` directory next to `app.py`. Keep the weights, model configuration, vocabulary and tokenizer files together. Install the inference dependencies.

```bash
python -m pip install -r requirements.txt
```

**To train from scratch**, install the training dependencies, which include the app requirements, and open the notebook.

```bash
python -m pip install -r requirements-training.txt
jupyter lab bert_sentiment_finetuning.ipynb
```

Run the cells in order through **8. Export and reload the model**. The notebook needs internet access for the dataset, base model and evaluation metric. A CUDA-enabled GPU is recommended for training. Back up any existing export and checkpoints before retraining in the same folder.

### 3. Start the workspace

```bash
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The server loads the export once, using CUDA when available and CPU otherwise. To force CPU in PowerShell, set `$env:CUDA_VISIBLE_DEVICES = "-1"` before starting the server.

The app analyzes a sample on first load. Select another example or enter text and press **Ctrl+Enter** or **⌘+Enter**. Editing clears the previous result. **Copy results** copies the prediction and class scores without the input text.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/model` | Read the architecture, parameter count, label order, device and input limits. |
| `POST /api/analyze` | Submit a JSON object with a nonempty `text` field. Receive `prediction`, `probabilities` and `truncated`. |

With the server running, try a request from Python.

```python
import json
from urllib.request import Request, urlopen

request = Request(
    "http://127.0.0.1:8000/api/analyze",
    data=json.dumps({"text": "I miss the way we used to talk for hours."}).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request) as response:
    result = json.load(response)
print(result["prediction"], result["probabilities"])
```

The service accepts up to 10,000 characters. The saved tokenizer normalizes the text and applies WordPiece tokenization. Inputs beyond 512 tokens, including special tokens, are truncated and flagged in the response. PyTorch runs the classifier in evaluation mode. The app reads labels from the exported configuration and displays softmax scores in descending order.

## Project layout

| Path | Contents |
| --- | --- |
| [bert_sentiment_finetuning.ipynb](bert_sentiment_finetuning.ipynb) | Dataset exploration, fine-tuning, evaluation and export |
| [app.py](app.py) | Model loading, inference and aiohttp routes |
| [static/](static/) | Browser interface, fonts and icons |
| [tests/](tests/) | Integration tests against the local export |
| [docs/](docs/) | Desktop, tablet and phone screenshots |
| [requirements.txt](requirements.txt) · [requirements-training.txt](requirements-training.txt) | Inference and notebook dependencies |

## Tests

With the model export in place, run the following from the repository root.

```bash
python -m unittest -v
```

The tests load the real model on CPU and start a temporary HTTP server. They compare the API with the notebook's direct forward pass, verify the label mapping and probability totals, and check invalid requests and the token boundary.

## License

The project uses the [Apache License 2.0](LICENSE). Bundled assets include [Inter](static/inter-license.txt) and a subset of [Lucide](static/lucide-license.txt).
