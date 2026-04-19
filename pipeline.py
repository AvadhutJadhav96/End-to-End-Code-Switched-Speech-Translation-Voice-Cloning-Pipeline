import os
import torch
import torchaudio
import subprocess
from collections import Counter

import math
import numpy as np
import torchaudio.transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

SAFE_DUMMY_PATH = os.path.join(os.getcwd(), "dummy_custom.py")
if not os.path.exists(SAFE_DUMMY_PATH):
    with open(SAFE_DUMMY_PATH, 'w') as f:
        f.write("# Dummy file to keep SpeechBrain happy")

import huggingface_hub
_original_download = huggingface_hub.hf_hub_download

def _patched_download(*args, **kwargs):
    if 'use_auth_token' in kwargs:
        kwargs['token'] = kwargs.pop('use_auth_token') 
        
    filename = kwargs.get('filename')
    if not filename and len(args) >= 2:
        filename = args[1]
        
    try:
        return _original_download(*args, **kwargs)
    except Exception as e:
        if filename == "custom.py":
            return SAFE_DUMMY_PATH
        raise e

huggingface_hub.hf_hub_download = _patched_download

from transformers import WhisperProcessor, WhisperForConditionalGeneration, LogitsProcessor, LogitsProcessorList
from df.enhance import enhance, init_df, load_audio, save_audio
from speechbrain.pretrained import EncoderClassifier

def fetch_youtube_segment(url: str, start_time: str = "02:20:00", end_time: str = "02:30:00", out_path: str = "original_segment.wav"):
    print(f"Fetching audio segment from {url} ({start_time} to {end_time})...")
    command = [
        "yt-dlp",
        "--cookies", "cookies.txt",  
        "--download-sections", f"*{start_time}-{end_time}",
        "--extract-audio",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "-o", out_path,
        url
    ]
    subprocess.run(command, check=True)
    return out_path


def denoise_deepfilternet(input_path: str, output_path: str = "denoised_segment.wav"):
    print("Denoising audio with DeepFilterNet (Chunking to save VRAM)...")
    
    model, df_state, _ = init_df() 
    audio, _ = load_audio(input_path, sr=df_state.sr())
    
    chunk_size = 30 * df_state.sr()
    enhanced_chunks = []
    
    for i in range(0, audio.shape[1], chunk_size):
        chunk = audio[:, i:i+chunk_size]
        with torch.no_grad():
            enhanced_chunk = enhance(model, df_state, chunk)
        enhanced_chunks.append(enhanced_chunk.cpu())
        torch.cuda.empty_cache()

    enhanced_audio = torch.cat(enhanced_chunks, dim=1)
    save_audio(output_path, enhanced_audio, df_state.sr())
    
    del model
    del df_state
    torch.cuda.empty_cache()
    
    return output_path, 48000  

def frame_level_lid(audio_path: str, sr: int, window_size_sec: float = 0.5, hop_len_sec: float = 0.1):
    print("Running frame-level LID...")
    lid_model = EncoderClassifier.from_hparams(
        source="speechbrain/lang-id-voxlingua107-ecapa", 
        savedir="tmpdir", 
        run_opts={"device":"cuda" if torch.cuda.is_available() else "cpu"}
    )
    signal, fs = torchaudio.load(audio_path)
    if fs != lid_model.audio_normalizer.sample_rate:
        signal = torchaudio.functional.resample(signal, fs, lid_model.audio_normalizer.sample_rate)
        fs = lid_model.audio_normalizer.sample_rate
        
    window_samples = int(window_size_sec * fs)
    hop_samples = int(hop_len_sec * fs)
    total_samples = signal.shape[1]
    
    eng_idx = lid_model.hparams.label_encoder.lab2ind['en: English']
    hin_idx = lid_model.hparams.label_encoder.lab2ind['hi: Hindi']
    
    frame_predictions = []
    timestamps = []
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    for i in range(0, total_samples - window_samples, hop_samples):
        chunk = signal[:, i:i+window_samples].to(device)
        with torch.no_grad():
            predictions = lid_model.classify_batch(chunk)
            logits = predictions[0] 
            
        en_score = logits[0, eng_idx].item()
        hi_score = logits[0, hin_idx].item()
        
        lang = "en" if en_score > hi_score else "hi"
        frame_predictions.append(lang)
        timestamps.append((i / fs, (i + window_samples) / fs))
        
    del lid_model
    torch.cuda.empty_cache()
        
    return frame_predictions, timestamps


class PurePythonNgramLogitProcessor(LogitsProcessor):
    def __init__(self, tokenizer, syllabus_path, boost_factor=2.0):
        self.tokenizer = tokenizer
        self.boost_factor = boost_factor
        self.term_token_ids = self._build_ngram_vocab(syllabus_path)

    def _build_ngram_vocab(self, syllabus_path):
        print("Building Custom N-gram model from syllabus...")
        with open(syllabus_path, 'r', encoding='utf-8') as f:
            text = f.read().lower()
            
        words = [w.strip(".,!?;:()[]\"'") for w in text.split()]
        important_words = [w for w in words if len(w) > 4]
        top_terms = [item[0] for item in Counter(important_words).most_common(50)]
        
        term_ids = set()
        for term in top_terms:
            tokens = self.tokenizer.encode(" " + term, add_special_tokens=False)
            if tokens:
                term_ids.add(tokens[0])
        return list(term_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for token_id in self.term_token_ids:
            scores[:, token_id] += self.boost_factor
        return scores

def constrained_transcription(audio_path: str, syllabus_path: str):
    print("Starting constrained decoding (Chunking 10-minute file for Whisper)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(device)

    custom_processor = PurePythonNgramLogitProcessor(processor.tokenizer, syllabus_path)
    logits_processor_list = LogitsProcessorList([custom_processor])

    signal, fs = torchaudio.load(audio_path)
    if fs != 16000:
        signal = torchaudio.functional.resample(signal, fs, 16000)
    
    chunk_size = 30 * 16000
    full_transcript = []
    
    total_chunks = (signal.shape[1] // chunk_size) + 1

    for idx, i in enumerate(range(0, signal.shape[1], chunk_size)):
        print(f"Transcribing Whisper chunk {idx + 1} of {total_chunks}...")
        chunk = signal[:, i:i+chunk_size]
        
        input_features = processor(chunk.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(device)

        with torch.no_grad():
            predicted_ids = model.generate(
                input_features, 
                num_beams=5, 
                logits_processor=logits_processor_list,
                max_new_tokens=250,
                language="hi",                  
                task="transcribe",              
                repetition_penalty=1.2,         
                no_repeat_ngram_size=3          
            )
            
        chunk_transcript = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        full_transcript.append(chunk_transcript)
        torch.cuda.empty_cache()
    
    del model
    del processor
    torch.cuda.empty_cache()
    import gc
    gc.collect()

    return " ".join(full_transcript)

import re

HINGLISH_IPA_MAP = {
    r'\bhai\b': 'hɛ', r'\bkya\b': 'kjɑ', r'\bthik\b': 'tʰiːk',
    r'\bsamajh\b': 'səmədʒʱ', r'\bmodel\b': 'mɒdəl',
    r'\bstochastic\b': 'stəˈkæstɪk', r'\bcepstrum\b': 'sɛpstrəm',
    r'\baur\b': 'ɔːr', r'\blekin\b': 'leːkɪn', r'\bbahut\b': 'bəhʊt',
    r'\baccha\b': 'ətʃʰːɑ', r'\bnahi\b': 'nəhiː', r'\bhaan\b': 'hɑ̃',
    r'\bmatlab\b': 'mətləb', r'\bchalo\b': 'tʃəloː', r'\bdekho\b': 'd̪eːkʰoː',
    r'\bkyunki\b': 'kjũːki', r'\bagar\b': 'əgər', r'\bkaise\b': 'kɛseː',
    r'\byaar\b': 'jɑːr', r'\bkoi\b': 'koːi', r'\bbhi\b': 'bʱiː',
    r'\btoh\b': 't̪oː', r'\bmera\b': 'meːɾɑ', r'\bapna\b': 'əpnɑ'
}

def text_to_hinglish_ipa(transcript: str):
    print("Converting code-switched transcript to Unified IPA...")
    ipa_text = transcript.lower()
    for word, ipa in HINGLISH_IPA_MAP.items():
        ipa_text = re.sub(word, ipa, ipa_text)
    return ipa_text

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


TECHNICAL_CORPUS = {
    "stochastic processes": "यादृच्छिक प्रक्रिया (Stochastic Processes)",
    "cepstrum analysis": "सेपस्ट्रम विश्लेषण (Cepstrum Analysis)",
    "spectrograms": "स्पेक्ट्रोग्राम (Spectrograms)",
    "hidden markov models": "हिडन मार्कोव्ह मॉडेल्स (HMM)",
    "phoneme recognition": "ध्वनिग्राम ओळख (Phoneme Recognition)",
    "fourier transforms": "फूरियर ट्रान्सफॉर्म्स (Fourier Transforms)",
    "dynamic time warping": "डायनॅमिक टाइम वॉर्पिंग (DTW)",
    "logit bias": "लॉजिट बायस (Logit Bias)",
    "stochastic": "यादृच्छिक",
    "cepstrum": "सेपस्ट्रम",
    
    "mathematicians": "गणितज्ञ",
    "science and spirituality": "विज्ञान आणि अध्यात्म",
    "decision making": "निर्णय घेण्याची प्रक्रिया",
    "grassroots level": "तळागाळातील पातळीवर",
    "governance perspective": "सुशासनाचा दृष्टिकोन",
    "economic examples": "आर्थिक उदाहरणे",
    "global economies": "जागतिक अर्थव्यवस्था",
    "severe inflation": "तीव्र महागाई",
    "global theory": "जागतिक सिद्धांत",
    "information and knowledge": "माहिती आणि ज्ञान",
    
    "machine learning": "मशीन लर्निंग",
    "neural network": "न्यूरल नेटवर्क",
    "artificial intelligence": "कृत्रिम बुद्धिमत्ता (AI)",
    "deep learning": "डीप लर्निंग",
    "gradient descent": "ग्रेडियंट डिसेंट",
    "backpropagation": "बॅकप्रोपॅगेशन",
    "loss function": "लॉस फंक्शन",
    "optimization": "ऑप्टिमायझेशन",
    "transformer": "ट्रान्सफॉर्मर",
    "encoder": "एनकोडर",
    "decoder": "डिकोडर",
    "attention mechanism": "अटेन्शन मेकॅनिझम",
    "logits": "लॉजिट्स",
    "probability": "संभाव्यता (Probability)",
    "algorithm": "अल्गोरिदम",
    "hyperparameter": "हायपरपॅरामीटर",
    "normalization": "नॉर्मलायझेशन",
    "dataset": "डेटासेट",
    "training set": "ट्रेनिंग सेट",
    "validation": "व्हॅलिडेशन",
    "accuracy": "अचूकता",
    "precision": "प्रिसिजन",
    "recall": "रिकॉल",
    "f1-score": "एफ१-स्कोर (F1-Score)",
    
    "speech recognition": "स्पीच रिकग्निशन",
    "acoustic model": "अकौस्टिक मॉडेल",
    "language model": "भाषा मॉडेल",
    "feature extraction": "वैशिष्ट्य निष्कर्षण",
    "phoneme": "ध्वनिग्राम",
    "grapheme": "ग्राफीम",
    "prosody": "प्रॉसोडी",
    "fundamental frequency": "मूलभूत वारंवारता (F0)",
    "pitch": "पिच",
    "energy contour": "एनर्जी कंटूर",
    "mel-frequency cepstral coefficients": "MFCC",
    "signal to noise ratio": "सिग्नल-टू-नॉइज रेशिओ (SNR)",
    "sampling rate": "सॅम्पलिंग रेट",
    "zero-shot": "झिरो-शॉट (Zero-shot)",
    "cross-lingual": "क्रॉस-लिंग्वल (Cross-lingual)",
    "voice cloning": "व्हॉइस क्लोनिंग",
    "word error rate": "वर्ड एरर रेट (WER)",
    "mel-cepstral distortion": "मेल-सेपस्ट्रल डिस्टॉर्शन (MCD)",
    "equal error rate": "इक्वल एरर रेट (EER)",
    "adversarial noise": "अॅडव्हर्सेरियल नॉइज",
    "fast gradient sign method": "फास्ट ग्रेडियंट साईन मेथड (FGSM)"
}

def translate_to_lrl(transcript: str, target_lang: str = "mar_Deva"):
    print(f"Translating to {target_lang} using semantic replacement and NLLB-200...")
    
    processed_text = transcript.lower()
    for en_term, lrl_term in TECHNICAL_CORPUS.items():
        processed_text = processed_text.replace(en_term, lrl_term)

    
    tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        "facebook/nllb-200-distilled-600M", 
        use_safetensors=False,
        low_cpu_mem_usage=True 
    )
    target_lang_id = tokenizer.convert_tokens_to_ids(target_lang)

    words = processed_text.split()
    chunk_size = 400 
    text_chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
    
    translated_chunks = []
    
    for idx, chunk in enumerate(text_chunks):
        print(f"Translating chunk {idx + 1} of {len(text_chunks)}...")
        inputs = tokenizer(chunk, return_tensors="pt")
        
        translated_tokens = model.generate(
            **inputs, 
            forced_bos_token_id=target_lang_id, 
            max_length=1024,
            repetition_penalty=1.2,        # Prevents word looping
            no_repeat_ngram_size=3,        # Prevents phrase looping
            early_stopping=True
        )
        
        chunk_translation = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
        translated_chunks.append(chunk_translation)
        
    return " ".join(translated_chunks)

import librosa
import pyworld as pw
import numpy as np
import soundfile as sf
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from TTS.api import TTS

def generate_base_tts(text: str, speaker_ref_path: str, output_path: str = "base_tts.wav"):
    print("Generating zero-shot TTS using XTTS v2 (Chunked for stability)...")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False, gpu=torch.cuda.is_available())
    
    sentences = re.split(r'(?<=[.!?।])\s+', text)
    all_audio = []
    
    for idx, sentence in enumerate(sentences):
        sentence = sentence.strip()
        if not sentence:
            continue
            
        if len(sentence) > 200:
            chunks = [sentence[i:i+200] for i in range(0, len(sentence), 200)]
        else:
            chunks = [sentence]
            
        for chunk in chunks:
            print(f"Synthesizing chunk {idx+1}/{len(sentences)}: '{chunk[:40]}...'")
            try:
                audio_array = tts.tts(text=chunk, speaker_wav=speaker_ref_path, language="hi")
                all_audio.extend(audio_array)
            except Exception as e:
                print(f"Skipping chunk due to error: {e}")
            
    sf.write(output_path, np.array(all_audio), 24000)
    return output_path

def warp_prosody_dtw(original_audio_path: str, synth_audio_path: str, out_path: str = "output_LRL_cloned.wav"):
    print("Extracting F0 and applying Inverse DTW Prosody Warping...")
    
    y_orig, sr_orig = librosa.load(original_audio_path, sr=22050)
    y_synth, sr_synth = librosa.load(synth_audio_path, sr=22050)

    f0_orig, t_orig = pw.dio(y_orig.astype(np.float64), sr_orig)
    f0_orig = pw.stonemask(y_orig.astype(np.float64), f0_orig, t_orig, sr_orig)
    
    f0_synth, t_synth = pw.dio(y_synth.astype(np.float64), sr_synth)
    f0_synth = pw.stonemask(y_synth.astype(np.float64), f0_synth, t_synth, sr_synth)
    sp_synth = pw.cheaptrick(y_synth.astype(np.float64), f0_synth, t_synth, sr_synth)
    ap_synth = pw.d4c(y_synth.astype(np.float64), f0_synth, t_synth, sr_synth)

    distance, path = fastdtw(f0_orig.reshape(-1, 1), f0_synth.reshape(-1, 1), dist=euclidean)
    
    warped_f0_orig = np.zeros(len(f0_synth))

    for i in range(len(f0_synth)):
        mapped_orig_indices = [idx_o for idx_o, idx_s in path if idx_s == i]
        if mapped_orig_indices:
            valid_pitches = [f0_orig[idx] for idx in mapped_orig_indices if f0_orig[idx] > 0]
            if valid_pitches:
                warped_f0_orig[i] = np.mean(valid_pitches)
            else:
                warped_f0_orig[i] = 0.0

    valid_orig = warped_f0_orig > 0
    valid_synth = f0_synth > 0
    
    if valid_orig.any() and valid_synth.any():
        mean_orig, std_orig = np.mean(warped_f0_orig[valid_orig]), np.std(warped_f0_orig[valid_orig])
        mean_synth, std_synth = np.mean(f0_synth[valid_synth]), np.std(f0_synth[valid_synth])
        
        scaled_f0 = np.zeros_like(warped_f0_orig)
        scaled_f0[valid_orig] = (warped_f0_orig[valid_orig] - mean_orig) * (std_synth / std_orig) + mean_synth
        scaled_f0 = np.clip(scaled_f0, 0, None) 
        
        final_f0 = np.where(valid_orig, scaled_f0, f0_synth)
    else:
        final_f0 = f0_synth

    y_warped = pw.synthesize(final_f0, sp_synth, ap_synth, sr_synth)
    sf.write(out_path, y_warped, sr_synth)
    return out_path


def extract_lfcc_features(audio_path, chunk_duration=1.0):
    signal, sr = torchaudio.load(audio_path)
    if sr != 16000:
        signal = torchaudio.functional.resample(signal, sr, 16000)
        sr = 16000
    
    lfcc_transform = T.LFCC(
        sample_rate=sr,
        n_lfcc=20,
        speckwargs={"n_fft": 512, "hop_length": 256, "center": False}
    )
    
    chunk_samples = int(chunk_duration * sr)
    features = []
    
    for i in range(0, signal.shape[1] - chunk_samples, chunk_samples):
        chunk = signal[:, i:i+chunk_samples]
        lfcc = lfcc_transform(chunk)
        lfcc_mean = lfcc.mean(dim=2).squeeze().numpy()
        features.append(lfcc_mean)
        
    return features

def evaluate_spoof_detector(bonafide_path, spoof_path):
    print("\n--- Training & Evaluating LFCC Anti-Spoofing Classifier ---")
    
    bonafide_feats = extract_lfcc_features(bonafide_path)
    spoof_feats = extract_lfcc_features(spoof_path)
    
    X = np.array(bonafide_feats + spoof_feats)
    y = np.array([1] * len(bonafide_feats) + [0] * len(spoof_feats))
    
    if len(X) < 10:
        print("Warning: Audio files are too short to generate a robust EER.")
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    
    y_scores = clf.predict_proba(X_test)[:, 1] 
    fpr, tpr, thresholds = roc_curve(y_test, y_scores)
    
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.absolute(fnr - fpr))
    eer = fpr[eer_idx]
    
    print(f"Spoof Detection EER: {eer * 100:.2f}%")
    return eer

def adversarial_fgsm_attack(audio_path, start_sec=0, duration=5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lid_model = EncoderClassifier.from_hparams(
        source="speechbrain/lang-id-voxlingua107-ecapa",
        savedir="tmpdir",
        run_opts={"device": device}
    )
    
    fs = lid_model.audio_normalizer.sample_rate
    signal, orig_fs = torchaudio.load(audio_path)
    if orig_fs != fs:
        signal = torchaudio.functional.resample(signal, orig_fs, fs)
        
    start_sample = int(start_sec * fs)
    end_sample = start_sample + int(duration * fs)
    chunk = signal[:, start_sample:end_sample].to(device)
    
    if chunk.shape[0] > 1:
        chunk = chunk.mean(dim=0, keepdim=True)
    
    chunk.requires_grad = True
    
    eng_idx = lid_model.hparams.label_encoder.lab2ind['en: English']
    target_label = torch.tensor([eng_idx]).to(device)
    
    feats = lid_model.mods.compute_features(chunk)
    feats = lid_model.mods.mean_var_norm(feats, torch.ones(feats.shape[0], device=device))
    emb = lid_model.mods.embedding_model(feats)
    logits = lid_model.mods.classifier(emb).squeeze(1)
    
    loss = torch.nn.functional.cross_entropy(logits, target_label)
    lid_model.zero_grad()
    loss.backward()
    
    data_grad = chunk.grad.data
    sign_data_grad = data_grad.sign()
    
    signal_power = torch.sum(chunk ** 2).item()
    N = chunk.shape[1]
    max_epsilon = math.sqrt(signal_power / (10000.0 * N))
        
    epsilons = np.linspace(0.0001, max_epsilon, 20)
    success_eps = None
    
    for eps in epsilons:
        perturbed_audio = chunk + eps * sign_data_grad
        perturbed_audio = torch.clamp(perturbed_audio, -1.0, 1.0)
        
        with torch.no_grad():
            p_feats = lid_model.mods.compute_features(perturbed_audio)
            p_feats = lid_model.mods.mean_var_norm(p_feats, torch.ones(p_feats.shape[0], device=device))
            p_emb = lid_model.mods.embedding_model(p_feats)
            p_logits = lid_model.mods.classifier(p_emb).squeeze(1)
            
        pred_idx = torch.argmax(p_logits, dim=-1).item()
        
        if pred_idx == eng_idx:
            success_eps = eps
            print(f"Attack Succeeded at epsilon = {eps:.6f} (LID flipped to English)")
            torchaudio.save("adversarial_segment.wav", perturbed_audio.detach().cpu(), fs)
            break
            
        
    del lid_model
    torch.cuda.empty_cache()
    return success_eps




if __name__ == "__main__":
    syllabus_file = "syllabus.txt" 
    raw_audio = "original_segment.wav" 
    student_voice = "student_voice_ref.wav"
    
    if not os.path.exists(syllabus_file):
        print(f"Error: Please create {syllabus_file} in the same directory.")
        exit(1)
        
    if not os.path.exists(raw_audio):
        print(f"Error: {raw_audio} not found. Please ensure it is in the directory.")
        exit(1)

    if not os.path.exists(student_voice):
        print(f"Error: {student_voice} not found. Please record a 60s sample of your voice and place it in the directory.")
        exit(1)
        
    print("\n--- Starting Part I: Processing ---")
    
    clean_audio, sr = denoise_deepfilternet(raw_audio)
    frame_langs, time_bounds = frame_level_lid(clean_audio, sr)
    transcript = constrained_transcription(clean_audio, syllabus_file)
    
    print("\n--- Final Transcription ---")
    print(transcript)
    
    print("\n--- Starting Part II: Phonetic Mapping & Translation ---")
    
    ipa_transcript = text_to_hinglish_ipa(transcript)
    print("\n--- Unified IPA Output ---")
    print(ipa_transcript[:500] + "...") 
    
    lrl_translation = translate_to_lrl(transcript, target_lang="mar_Deva")
    print("\n--- Final LRL Translation ---")
    print(lrl_translation)

    print("\n--- Starting Part III: Zero-Shot Synthesis & DTW Warping ---")
    
    base_tts_path = generate_base_tts(lrl_translation, student_voice)
    
    final_cloned_audio = warp_prosody_dtw(clean_audio, base_tts_path, out_path="output_LRL_cloned.wav")
    
    print(f"\nSuccess! Final Cloned Audio saved to: {final_cloned_audio}")


    print("\n--- Starting Part IV: Adversarial Robustness & Spoofing Detection ---")
    
    evaluate_spoof_detector(bonafide_path=student_voice, spoof_path=final_cloned_audio)
    
    
    for start_t in range(0, 595, 5):
        success_eps = adversarial_fgsm_attack(audio_path=clean_audio, start_sec=start_t, duration=5)
        
        if success_eps is not None:
            print(f"Epsilon: {success_eps:.6f}")
            break
    
    
   