import os
from flask import Flask, render_template, request, redirect, url_for, send_file, flash
from werkzeug.utils import secure_filename
from utils import allowed_file
from model import generate_caption_simple, generate_caption_hf, translate_text, text_to_speech_bytes
import uuid

UPLOAD_FOLDER = 'static/uploads'
AUDIO_FOLDER = 'static/audio'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'devkey')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

@app.route('/', methods=['GET', 'POST'])
def index():
    caption = None
    filename = None
    audio_file = None
    model_selected = request.form.get('model') if request.method=='POST' else 'hf'
    language = request.form.get('language') if request.method=='POST' else 'en'
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No file part')
            return redirect(request.url)
        file = request.files['image']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            # choose model
            try:
                if model_selected == 'simple':
                    caption = generate_caption_simple(filepath)
                elif model_selected == 'hf':
                    caption = generate_caption_hf(filepath)
                else:
                    caption = 'RNN model not yet trained. Use HF or simple mode.'
                # translate if requested
                if language != 'en' and caption:
                    caption = translate_text(caption, dest=language)
                # generate TTS audio
                audio_bytes = text_to_speech_bytes(caption, lang=language)
                audio_name = f"{uuid.uuid4().hex}.mp3"
                audio_path = os.path.join(AUDIO_FOLDER, audio_name)
                with open(audio_path, 'wb') as f:
                    f.write(audio_bytes)
                audio_file = audio_name
            except Exception as e:
                flash(f'Error generating caption: {e}')
    return render_template('index.html', caption=caption, filename=filename, audio_file=audio_file, model_selected=model_selected, language=language)

@app.route('/audio/<path:filename>')
def audio(filename):
    return send_file(os.path.join(AUDIO_FOLDER, filename), mimetype='audio/mpeg')

if __name__ == '__main__':
    app.run(debug=True)
