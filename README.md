# Humanizer

A local, chat-style app that checks text for AI writing, rewrites it to sound more human, and suggests word swaps that are **tested to lower the AI score**. Everything runs on your own computer: no accounts, no API keys, nothing sent anywhere.

![steps](https://img.shields.io/badge/runs-locally-0F6E5E)

## What it does

1. **AI check.** Scores your text with 3 free detectors that run locally: Fast-DetectGPT (gpt-neo-2.7B), Vanguard (ModernBERT) and Fakespot (RoBERTa).
2. **Humanize.** Rewrites it with the open [jialinyyzz/humanizer](https://huggingface.co/jialinyyzz/humanizer) 12B model, rechecks it, and tries again up to 3 times if it's still flagged.
3. **Polish.** Highlights words that still read as AI. Click one to pick a replacement. Each option is tested first: it's shown only if the whole text scores lower with it, no detector gets worse, and no detector flips from pass to fail. After each swap, the rest are tested again, so swaps can't go in circles.

Each paste becomes its own chat in the sidebar, saved on your machine in `chats/`.

## Limits (please read)

- Passing these 3 detectors doesn't mean passing others. In our tests, commercial detectors like ZeroGPT still flagged many rewrites, especially personal opinion essays.
- Detector scores aren't proof either way. Human writing gets flagged too.
- Word suggestions come from a synonym dictionary and a language model. Some can be the wrong sense of the word, so always check the meaning still fits.
- Please don't use this to hand in writing that isn't yours where that breaks the rules.

## Requirements

- A Mac with Apple Silicon and **32 GB of RAM** (the 12B model and the detectors are swapped in and out of memory). Other machines may work but are untested.
- About **25 GB of disk**: 12.7 GB model, about 11 GB of detectors, downloaded on first run.
- [Ollama](https://ollama.com) and Python 3.12 (with [uv](https://docs.astral.sh/uv/) or pip).

## Setup

```bash
git clone https://github.com/WesleyP2006/humanizer.git
cd humanizer

# 1. Python packages
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. The rewriting model (12.7 GB, Apache-2.0)
curl -L -o models/humanizer12b/humanizer-12b-Q8_0.gguf \
  https://huggingface.co/jialinyyzz/humanizer-GGUF/resolve/main/humanizer-12b-Q8_0.gguf
cd models/humanizer12b && ollama create humanizer -f Modelfile && cd ../..

# 3. Run
.venv/bin/python app.py
```

Then open http://127.0.0.1:8765. The first check takes a while because the detector models download (about 11 GB) and load. After that, a check takes about 10 s, each rewrite try about 1 minute, and finding word swaps about 10 s.

Low on memory? Use `humanizer-12b-Q4_K_M.gguf` (about 7 GB) in step 2 and change the `FROM` line in `models/humanizer12b/Modelfile` to match.

## Files

| File | What it is |
|---|---|
| `app.py` | Local web server and chat storage |
| `ui.html` | The page |
| `swaps.py` | Finds word swaps and proves each one lowers the score |
| `humanize.py` | Model calls and the 3 detectors (also holds older research code) |
| `calib.json` | Detector cutoffs: each flags 5% of a set of human-written essays |
| `models/humanizer12b/` | Ollama Modelfile and exact prompt format for the 12B model |

## Credits

- Rewriting model: [jialinyyzz/humanizer](https://huggingface.co/jialinyyzz/humanizer) (Apache-2.0). The Modelfile and `prompt_format.json` follow its published prompt format.
- Detectors: [Fast-DetectGPT](https://github.com/baoguangsheng/fast-detect-gpt) with [EleutherAI/gpt-neo-2.7B](https://huggingface.co/EleutherAI/gpt-neo-2.7B), [ShantanuT01/vanguard-ai-text-detector](https://huggingface.co/ShantanuT01/vanguard-ai-text-detector), [fakespot-ai/roberta-base-ai-text-detection-v1](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1).
- Word suggestions: [roberta-base](https://huggingface.co/roberta-base) and [WordNet](https://wordnet.princeton.edu/) via NLTK.
