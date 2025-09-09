# model.py
# Provides multiple caption generation paths:
# - generate_caption_simple: uses InceptionV3 + ImageNet decode (fast demo)
# - generate_caption_hf: uses a Hugging Face transformer model for better captions
# - translate_text: uses googletrans for translation
# - text_to_speech_bytes: uses gTTS to return mp3 bytes for playback

import io
import numpy as np
from PIL import Image
from googletrans import Translator
from gtts import gTTS

# Simple InceptionV3 demo
try:
    from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input, decode_predictions
    from tensorflow.keras.preprocessing import image as keras_image
    _simple_model = None
    def _get_simple_model():
        global _simple_model
        if _simple_model is None:
            _simple_model = InceptionV3(weights='imagenet')
        return _simple_model
    def _load_and_preprocess(img_path, target_size=(299,299)):
        img = keras_image.load_img(img_path, target_size=target_size)
        x = keras_image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        return x
    def generate_caption_simple(img_path, top=3):
        model = _get_simple_model()
        x = _load_and_preprocess(img_path)
        preds = model.predict(x)
        decoded = decode_predictions(preds, top=top)[0]
        labels = [label.replace('_', ' ') for (_, label, prob) in decoded]
        if len(labels) == 0:
            return "An image."
        if len(labels) == 1:
            return f"A photo of a {labels[0]}."
        if len(labels) == 2:
            return f"A photo of a {labels[0]} and a {labels[1]}."
        return "A photo of " + ", ".join(labels[:-1]) + " and " + labels[-1] + "."
except Exception as e:
    def generate_caption_simple(img_path, top=3):
        return 'Simple model unavailable: ' + str(e)

# Hugging Face transformer-based captioning
# Requires transformers & torch
try:
    from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
    import torch
    HF_MODEL_NAME = 'nlpconnect/vit-gpt2-image-captioning'
    hf_model = None
    hf_processor = None
    hf_tokenizer = None

    def _load_hf():
        global hf_model, hf_processor, hf_tokenizer
        if hf_model is None:
            hf_model = VisionEncoderDecoderModel.from_pretrained(HF_MODEL_NAME)
            hf_processor = ViTImageProcessor.from_pretrained(HF_MODEL_NAME)
            hf_tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_NAME)
            if torch.cuda.is_available():
                hf_model.to('cuda')
        return hf_model, hf_processor, hf_tokenizer

    def generate_caption_hf(img_path, max_length=64, num_beams=4):
        model, processor, tokenizer = _load_hf()
        image = Image.open(img_path).convert('RGB')
        pixel_values = processor(images=image, return_tensors='pt').pixel_values
        if torch.cuda.is_available():
            pixel_values = pixel_values.to('cuda')
        output_ids = model.generate(pixel_values, max_length=max_length, num_beams=num_beams)
        preds = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return preds
except Exception as e:
    def generate_caption_hf(img_path, max_length=64, num_beams=4):
        return 'Hugging Face model unavailable: ' + str(e)

# Translation and TTS
translator = Translator()

def translate_text(text, dest='en'):
    try:
        res = translator.translate(text, dest=dest)
        return res.text
    except Exception as e:
        return text  # fallback to original if translation fails

def text_to_speech_bytes(text, lang='en'):
    try:
        tts = gTTS(text=text, lang=lang)
        bio = io.BytesIO()
        tts.write_to_fp(bio)
        return bio.getvalue()
    except Exception as e:
        return b''
