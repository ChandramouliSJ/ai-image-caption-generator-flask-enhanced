# AI Image Caption Generator (Flask) — Enhanced Starter

This enhanced starter includes:
- Simple ImageNet-based captions using InceptionV3 (fast demo).
- Hugging Face transformer-based image captioning integration (better captions).
- Multilingual translation using `googletrans` and text-to-speech via `gtts`.
- A polished Bootstrap UI with model & language selection and audio playback.
- Placeholder training script for an encoder-decoder RNN (LSTM) with MS-COCO hints.

## Quick start

1. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # macOS / Linux
venv\Scripts\activate   # Windows PowerShell
```

2. Install requirements:
```bash
pip install -r requirements.txt
```

3. Run app:
```bash
export FLASK_APP=app.py
flask run
```

4. Open `http://127.0.0.1:5000`

## Notes
- Hugging Face model used in this starter: `nlpconnect/vit-gpt2-image-captioning` (transformers). If you prefer another model (BLIP, OFA), update `app.py` accordingly.
- RNN training script is a skeleton. Training requires MS-COCO captions + images (not included here).
- For production hosting, consider model loading optimizations and using a GPU-enabled environment for transformer inference.

