import os
import re
import glob
import math
import json
import time
import random
import asyncio
import numpy as np
import edge_tts
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from google import genai
from moviepy.editor import (
    VideoClip,
    AudioFileClip,
    CompositeVideoClip,
    CompositeAudioClip,
    concatenate_videoclips,
    concatenate_audioclips,
    afx,
)

if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

HISTORY_FILE = "history.json"
FONT_FILE = "NotoSansEthiopic-Bold.ttf"
MUSIC_DIR = "music"
VOICEOVER_DIR = "voiceovers"

COLOR_PURE_WHITE = (255, 255, 255, 255)
COLOR_ETHIOPIAN_GOLD = (251, 191, 36, 255)
COLOR_CRIMSON_RED = (239, 68, 68, 255)
COLOR_EMERALD_GREEN = (16, 185, 129, 255)

ACCENT_MAP = {
    "gold": COLOR_ETHIOPIAN_GOLD,
    "crimson": COLOR_CRIMSON_RED,
    "emerald": COLOR_EMERALD_GREEN,
}

VALID_ACTIONS = {
    "alone_heavy",
    "crowd_leaving",
    "deep_thought",
    "silent_support",
    "helping_hand",
    "walking_forward",
}

VALID_ENVIRONMENTS = {
    "night_street",
    "courtyard_ledge",
    "rain_alley",
    "coffee_corner",
    "open_horizon",
}

ONES_AM = {
    0: "ዜሮ", 1: "አንድ", 2: "ሁለት", 3: "ሶስት", 4: "አራት",
    5: "አምስት", 6: "ስድስት", 7: "ሰባት", 8: "ስምንት", 9: "ዘጠኝ",
}
TENS_AM = {
    10: "አሥር", 20: "ሀያ", 30: "ሰላሳ", 40: "አርባ", 50: "ሀምሳ",
    60: "ስልሳ", 70: "ሰባ", 80: "ሰማንያ", 90: "ዘጠና",
}
GEEZ_NUMERAL_VALUES = {
    "፩": 1, "፪": 2, "፫": 3, "፬": 4, "፭": 5, "፮": 6, "፯": 7, "፰": 8, "፱": 9,
    "፲": 10, "፳": 20, "፴": 30, "፵": 40, "፶": 50, "፷": 60, "፸": 70, "፹": 80, "፺": 90,
    "፻": 100,
}

PHONETIC_OVERRIDES = {
    "እንጓዛለን": "እን ጓዛለን",
    "እንጓዝ": "እን ጓዝ",
    "እንቀጥላለን": "እን ቀጥላለን",
    "እንበርታ": "እን በርታ",
    "እንረዳዳለን": "እን ረዳዳለን",
}

CURATED_FALLBACK_SCRIPTS = [
    {
        "topic_id": "People Who Shape Our Life v2",
        "amharic_title": "ወደ ሕይወት የሚመጡ ሰዎች",
        "accent_color": "gold",
        "fb_caption": "ወደ ሕይወትህ የሚመጡ ሰዎችን መቼም አትውቀስ፤ ሁሉም ዛሬ የምትሆነውን ሰው ለመቅረጽ ይረዳሉ። #የሕይወትመስመር #ስነልቦና #ሕይወት #YeHiwotMesmer #Ethiopia",
        "beats": [
            {"amharic": "ወደ ሕይወትህ የሚመጡ ሰዎችን መቼም አትውቀስ", "emotion": "reflective", "action": "deep_thought", "environment": "coffee_corner", "pause_after": 0.75},
            {"amharic": "ጥሩዎቹ ደስታን ይሰጡሃል", "emotion": "warm", "action": "silent_support", "environment": "courtyard_ledge", "pause_after": 0.75},
            {"amharic": "አስቸጋሪዎቹ ልምድ ይሰጡሃል", "emotion": "somber", "action": "alone_heavy", "environment": "rain_alley", "pause_after": 0.75},
            {"amharic": "ክፉዎቹ የማይረሱ ትምህርቶችን ያስተምሩሃል", "emotion": "somber", "action": "crowd_leaving", "environment": "night_street", "pause_after": 0.75},
            {"amharic": "ምርጦቹ ደግሞ ውብ ትዝታዎችን ያቆዩልሃል", "emotion": "warm", "action": "silent_support", "environment": "courtyard_ledge", "pause_after": 0.75},
            {"amharic": "እያንዳንዱ ሰው የራሱ ዓላማ አለው", "emotion": "reflective", "action": "deep_thought", "environment": "coffee_corner", "pause_after": 0.75},
            {"amharic": "አንዳንዶቹ በረከት ናቸው", "emotion": "warm", "action": "helping_hand", "environment": "courtyard_ledge", "pause_after": 0.75},
            {"amharic": "አንዳንዶቹ ደግሞ ትምህርት ናቸው", "emotion": "reflective", "action": "alone_heavy", "environment": "rain_alley", "pause_after": 0.75},
            {"amharic": "ነገር ግን ሁሉም ዛሬ የምትሆነውን ሰው", "emotion": "empowering", "action": "walking_forward", "environment": "open_horizon", "pause_after": 0.75},
            {"amharic": "ለመቅረጽ ይረዳሉ።", "emotion": "empowering", "action": "walking_forward", "environment": "open_horizon", "pause_after": 1.0},
        ],
    },
]


def number_to_amharic(n):
    if n < 0 or n > 9999:
        return str(n)
    if n < 10:
        return ONES_AM[n]
    if n == 10:
        return "አሥር"
    if 11 <= n <= 19:
        return f"አስራ {ONES_AM[n - 10]}"
    if n < 100:
        tens, ones = divmod(n, 10)
        base = TENS_AM[tens * 10]
        return base if ones == 0 else f"{base} {ONES_AM[ones]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        head = f"{ONES_AM[hundreds]} መቶ"
        return head if rem == 0 else f"{head} {number_to_amharic(rem)}"
    thousands, rem = divmod(n, 1000)
    head = f"{ONES_AM[thousands]} ሺህ"
    return head if rem == 0 else f"{head} {number_to_amharic(rem)}"


def geez_numeral_to_int(seq):
    total = 0
    current = 0
    for ch in seq:
        val = GEEZ_NUMERAL_VALUES.get(ch, 0)
        if val == 100:
            total += (current if current > 0 else 1) * 100
            current = 0
        else:
            current += val
    return total + current


def normalize_amharic_speech(text):
    text = re.sub(r"[፩-፻]+", lambda m: number_to_amharic(geez_numeral_to_int(m.group(0))), text)
    text = re.sub(r"\d+", lambda m: number_to_amharic(int(m.group(0))), text)
    cleaned = re.sub(r"[A-Za-z#*_~`\[\]\(\)]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.replace("።", "። ").replace("፣", "፣ ").replace("፤", "፤ ")
    return re.sub(r"\s+", " ", cleaned).strip()


def prepare_tts_phonetics(clean_amharic):
    tts_text = clean_amharic
    for word, phonetic_form in PHONETIC_OVERRIDES.items():
        tts_text = tts_text.replace(word, phonetic_form)
    tts_text = re.sub(r"ን(?=[ቋኋኳጓሟቧቷቿኗዟዷጧጯጿፏ])", "ን ", tts_text)
    tts_text = re.sub(r"(?:^|(?<=\s))እን(?=[ቀ-ቆገ-ጎከ-ኮጠ-ጦጨ-ጮጸ-ጾፀ-ፆ])", "እን ", tts_text)
    tts_text = tts_text.replace("፣", "፣ ").replace("፤", "፤ ").replace("።", "። ")
    return re.sub(r"\s+", " ", tts_text).strip()


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_history(history, topic):
    history.append(topic)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-100:], f, indent=2, ensure_ascii=False)


def get_amharic_font(size):
    if os.path.exists(FONT_FILE):
        return ImageFont.truetype(FONT_FILE, size)
    for fallback in [
        "C:\\Windows\\Fonts\\ebrima.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansEthiopic-Bold.ttf",
    ]:
        if os.path.exists(fallback):
            return ImageFont.truetype(fallback, size)
    return ImageFont.load_default()


def find_recorded_voiceover(past_topics):
    os.makedirs(VOICEOVER_DIR, exist_ok=True)
    files = []
    for ext in ("*.mp3", "*.wav", "*.m4a"):
        files.extend(sorted(glob.glob(os.path.join(VOICEOVER_DIR, ext))))

    for fpath in files:
        tag = f"voiceover:{os.path.basename(fpath)}"
        if tag not in past_topics:
            return fpath, tag
    return None, None


def load_voiceover_metadata(audio_path):
    base, _ = os.path.splitext(audio_path)
    meta_path = base + ".json"
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Could not parse sidecar metadata {meta_path}: {e}")
    return None


def generate_amharic_acting_script(past_topics):
    avoid_text = ", ".join(past_topics[-25:]) if past_topics else "ምንም የለም"
    if client is None:
        print("GEMINI_API_KEY not set — using curated Amharic acting script.")
        for item in CURATED_FALLBACK_SCRIPTS:
            if item["topic_id"] not in past_topics:
                return item
        return CURATED_FALLBACK_SCRIPTS[0]

    prompt = f"""
    You are the lead writer and animation director for 'የሕይወት መስመር' (YeHiwot Mesmer), an Amharic psychology & life-wisdom Reels channel modeled on 2D minimalist graphic-novel storytelling.

    Create a slow, deeply emotional, unhurried 24-to-28-second Amharic reflection (38-50 Amharic words total) divided into 6 sequential acting beats.
    Model the calm, reflective cadence and emotional depth on:
    "ወደ ሕይወትህ የሚመጡ ሰዎችን መቼም አትውቀስ፤ ጥሩዎቹ ደስታን ይሰጡሃል፣ አስቸጋሪዎቹ ልምድ ይሰጡሃል። ሁሉም ግን ዛሬ የምትሆነውን ሰው ለመቅረጽ ይረዳሉ።"

    STRICT AMHARIC FIDEL & PRONUNCIATION RULES:
    1. Use pure, grammatically accurate Ge'ez Fidel (ፊደል) with standard Ethiopian spelling.
    2. Spell out ALL numbers in natural Amharic words—no digits or English words.
    3. Use proper Amharic punctuation (። ፣ ፤) so every beat has a natural breath pause.
    4. Assign each beat:
       - "emotion": "somber", "reflective", "warm", or "empowering"
       - "action": "alone_heavy", "crowd_leaving", "deep_thought", "silent_support", "helping_hand", or "walking_forward"
       - "environment": "night_street", "courtyard_ledge", "rain_alley", "coffee_corner", or "open_horizon"
    5. DO NOT repeat these previous topics: [{avoid_text}].

    Return ONLY valid JSON:
    {{
      "topic_id": "Short English topic tag",
      "amharic_title": "3-to-5 word Amharic title",
      "accent_color": "gold, crimson, or emerald",
      "fb_caption": "Emotional 2-sentence Amharic caption + hashtags (#የሕይወትመስመር #ስነልቦና #ሕይወት #YeHiwotMesmer #Ethiopia)",
      "beats": [
        {{"amharic": "Beat 1 Amharic line", "emotion": "reflective", "action": "deep_thought", "environment": "coffee_corner", "pause_after": 0.9}}
      ]
    }}
    """
    models_to_try = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                print(f"Acting script generated with {model_name}")
                return json.loads(response.text)
            except Exception as e:
                print(f"{model_name} attempt {attempt + 1} failed: {e}")
                time.sleep(3)

    for item in CURATED_FALLBACK_SCRIPTS:
        if item["topic_id"] not in past_topics:
            return item
    return CURATED_FALLBACK_SCRIPTS[0]


def make_silence_wav(duration_sec, path):
    sr = 24000
    samples = np.zeros(max(1, int(sr * duration_sec)), dtype=np.int16)
    wavfile.write(path, sr, samples)
    return path


def enhance_charismatic_voice(input_audio_path, out_wav="charismatic_voice.wav"):
    """Creates a deep, resonant, low-end rich voice with smooth dynamics and warm presence."""
    clip = AudioFileClip(input_audio_path)
    sr = 44100
    temp_raw = "raw_voice_temp.wav"
    clip.write_audiofile(temp_raw, fps=sr, nbytes=2, logger=None)
    rate, data = wavfile.read(temp_raw)

    audio = data.astype(np.float64)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    peak_in = np.max(np.abs(audio))
    if peak_in > 0:
        audio = audio / peak_in

    # 1. Remove low room rumble below 72 Hz
    hp_sos = butter(3, 72.0, btype="highpass", fs=rate, output="sos")
    cleaned = sosfilt(hp_sos, audio)

    # 2. Deep chest & low-mid resonance (~195 Hz low-pass) + subtle sub-warmth
    chest_sos = butter(2, 195.0, btype="lowpass", fs=rate, output="sos")
    chest_band = sosfilt(chest_sos, cleaned)

    deep_lp = butter(2, 115.0, btype="lowpass", fs=rate, output="sos")
    deep_sub = sosfilt(deep_lp, np.tanh(cleaned * 2.1))

    # 3. Gentle vocal clarity around 2.6 kHz so deep tones remain articulate
    presence_sos = butter(2, 2600.0, btype="highpass", fs=rate, output="sos")
    presence_band = sosfilt(presence_sos, cleaned)

    shaped = cleaned + (0.78 * chest_band) + (0.22 * deep_sub) + (0.24 * presence_band)

    # 4. Warm saturation + smooth leveling for an intimate, resonant feel
    shaped = np.tanh(shaped * 1.24) / np.tanh(1.24)
    threshold = 0.30
    mag = np.abs(shaped)
    gain = np.ones_like(shaped)
    over = mag > threshold
    gain[over] = (threshold + (mag[over] - threshold) * 0.30) / np.maximum(mag[over], 1e-6)
    shaped = shaped * gain

    # 5. Subtle warm studio tail
    delay = int(rate * 0.045)
    if len(shaped) > delay:
        hall = shaped.copy()
        hall[delay:] += 0.14 * shaped[:-delay]
        shaped = 0.88 * shaped + 0.12 * hall

    max_out = np.max(np.abs(shaped)) + 1e-6
    shaped = (shaped / max_out) * 0.92
    pcm = np.int16(np.clip(shaped, -1.0, 1.0) * 32767)
    wavfile.write(out_wav, rate, pcm)
    return out_wav


def build_timings_from_recorded_audio(audio_path, beats):
    enhanced_wav = enhance_charismatic_voice(audio_path)
    sr, samples = wavfile.read(enhanced_wav)
    mono = samples.astype(np.float64) / 32768.0
    if mono.ndim > 1:
        mono = np.mean(mono, axis=1)

    total_dur = max(len(mono) / float(sr), 3.0)
    n_beats = max(1, len(beats))
    slot_dur = total_dur / n_beats

    # Compute smooth energy envelope to find where speech actually happens inside each slot
    win_s = 0.08
    hop_s = 0.02
    win_n = max(1, int(sr * win_s))
    hop_n = max(1, int(sr * hop_s))
    energies = []
    times = []
    for start_i in range(0, len(mono), hop_n):
        seg = mono[start_i : start_i + win_n]
        if len(seg) == 0:
            break
        rms = float(np.sqrt(np.mean(seg ** 2)))
        energies.append(rms)
        times.append((start_i + len(seg) * 0.5) / float(sr))

    e_arr = np.array(energies) if energies else np.array([0.0])
    t_arr = np.array(times) if times else np.array([0.0])
    noise_floor = float(np.percentile(e_arr, 25))
    peak_e = float(np.max(e_arr))
    voice_thresh = max(noise_floor * 2.2, peak_e * 0.14, 1e-4)

    beat_timings = []
    for idx, beat in enumerate(beats):
        start_t = idx * slot_dur
        end_t = (idx + 1) * slot_dur

        mask = (t_arr >= start_t) & (t_arr < end_t)
        active_t = t_arr[mask][e_arr[mask] >= voice_thresh]
        if len(active_t) >= 2:
            speech_start = max(start_t, float(active_t[0]) - 0.12)
            speech_end = min(end_t, float(active_t[-1]) + 0.25)
            if speech_end <= speech_start + 0.5:
                speech_start = start_t + slot_dur * 0.05
                speech_end = start_t + slot_dur * 0.88
        else:
            speech_start = start_t + slot_dur * 0.05
            speech_end = start_t + slot_dur * 0.88

        action = beat.get("action", "deep_thought")
        if action not in VALID_ACTIONS:
            action = "deep_thought"
        env = beat.get("environment", "night_street")
        if env not in VALID_ENVIRONMENTS:
            env = "night_street"

        beat_timings.append({
            "start": start_t,
            "speech_start": speech_start,
            "speech_end": speech_end,
            "end": end_t,
            "amharic": normalize_amharic_speech(beat["amharic"]),
            "action": action,
            "environment": env,
            "emotion": beat.get("emotion", "reflective"),
        })

    print(f"Using deep-enhanced recorded voiceover: {audio_path} ({total_dur:.1f}s across {n_beats} beats)")
    return enhanced_wav, beat_timings, total_dur


async def synthesize_calm_emotional_beats(beats, out_voice_wav="calm_narration.wav", recorded_audio_path=None):
    if recorded_audio_path and os.path.exists(recorded_audio_path):
        return build_timings_from_recorded_audio(recorded_audio_path, beats)

    # Video-first mode: pace each beat smoothly from word count so you can watch & voice over it
    beat_timings = []
    cursor = 0.0

    for beat in beats:
        display_line = normalize_amharic_speech(beat["amharic"])
        words = display_line.split()
        word_count = max(3, len(words))

        # ~0.48s per word gives calm, unhurried room for deep Amharic delivery
        speech_dur = min(11.0, max(3.6, word_count * 0.48))
        pause_dur = float(beat.get("pause_after", 0.9))

        action = beat.get("action", "deep_thought")
        if action not in VALID_ACTIONS:
            action = "deep_thought"

        env = beat.get("environment", "night_street")
        if env not in VALID_ENVIRONMENTS:
            env = "night_street"

        beat_timings.append({
            "start": cursor,
            "speech_end": cursor + speech_dur,
            "end": cursor + speech_dur + pause_dur,
            "amharic": display_line,
            "action": action,
            "environment": env,
            "emotion": beat.get("emotion", "reflective"),
        })
        cursor += speech_dur + pause_dur

    make_silence_wav(cursor, out_voice_wav)
    print(f"Visual-first timeline ready ({cursor:.1f}s across {len(beats)} beats) — ready for your voiceover.")
    return out_voice_wav, beat_timings, cursor


def _synth_classical_voice_note(freq, dur, sr=44100, velocity=0.5, is_string=False):
    n = int(sr * dur)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    t = np.linspace(0, dur, n, endpoint=False)
    if is_string:
        # Warm bowed classical string ensemble tone (cello/viola warmth)
        attack = 1.0 - np.exp(-t / 0.28)
        release = np.exp(-t / max(0.4, dur * 0.65))
        tone = (
            0.75 * np.sin(2 * np.pi * freq * t)
            + 0.30 * np.sin(2 * np.pi * (freq * 1.003) * t)
            + 0.22 * np.sin(2 * np.pi * (2 * freq) * t)
            + 0.08 * np.sin(2 * np.pi * (3 * freq) * t)
        )
        return tone * attack * release * velocity
    else:
        # Soft classical grand piano tone
        attack = 1.0 - np.exp(-t / 0.015)
        harmonics = [(1.0, 1.0, 0.85), (2.0, 0.30, 1.65), (3.0, 0.09, 2.7), (4.0, 0.03, 3.9)]
        wave = np.zeros(n, dtype=np.float64)
        for mult, amp, decay_rate in harmonics:
            wave += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t * decay_rate)
        rel = min(int(sr * 0.18), n)
        if rel > 0:
            wave[-rel:] *= np.linspace(1.0, 0.0, rel)
        return wave * attack * velocity


def generate_classical_background_music(duration_sec, beat_timings, out_wav="classical_bgm.wav"):
    """Generates an emotion-shaped classical piano + string bed that flows with the story."""
    sr = 44100
    n_exact = max(1, int(sr * duration_sec))
    total_samples = int(sr * (duration_sec + 1.5))
    mix = np.zeros(total_samples, dtype=np.float64)

    notes = {
        "C2": 65.41, "D2": 73.42, "F2": 87.31, "G2": 98.00, "A2": 110.00, "Bb2": 116.54,
        "C3": 130.81, "D3": 146.83, "E3": 164.81, "F3": 174.61, "G3": 196.00, "A3": 220.00,
        "Bb3": 233.08, "C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00,
        "A4": 440.00, "C5": 523.25, "D5": 587.33,
    }

    emotion_chords = {
        "somber": [
            ("D2", ["A3", "D4", "F4"], ["F4", "E4", "D4", "A3"]),
            ("G2", ["D3", "G3", "Bb3"], ["Bb3", "A3", "G3", "D3"]),
        ],
        "reflective": [
            ("Bb2", ["F3", "Bb3", "D4"], ["D4", "C4", "Bb3", "F3"]),
            ("A2", ["E3", "A3", "C4"], ["C4", "Bb3", "A3", "E3"]),
        ],
        "warm": [
            ("F2", ["C3", "F3", "A3"], ["A3", "G3", "F3", "C3"]),
            ("C2", ["G2", "C3", "E3"], ["E3", "D3", "C3", "G2"]),
        ],
        "empowering": [
            ("F2", ["C3", "F3", "A3"], ["F4", "E4", "C4", "A3"]),
            ("G2", ["D3", "G3", "Bb3"], ["G4", "F4", "D4", "Bb3"]),
        ],
    }

    def emotion_at_time(t_sec):
        for b in beat_timings:
            if b["start"] <= t_sec < b["end"]:
                return b.get("emotion", "reflective")
        return beat_timings[-1].get("emotion", "reflective") if beat_timings else "reflective"

    def place(start_s, freq, dur_s, vel, is_string=False):
        idx = int(start_s * sr)
        if idx >= total_samples:
            return
        w = _synth_classical_voice_note(freq, dur_s, sr=sr, velocity=vel, is_string=is_string)
        end_i = min(total_samples, idx + len(w))
        mix[idx:end_i] += w[: end_i - idx]

    bar_len = 3.4
    bar = 0
    while bar * bar_len < duration_sec:
        t0 = bar * bar_len
        emo = emotion_at_time(t0 + bar_len * 0.4)
        chords = emotion_chords.get(emo, emotion_chords["reflective"])
        bass_k, pad_keys, arp_keys = chords[bar % len(chords)]

        # Warm sustained string cushion
        string_vel = 0.16 if emo in ("warm", "empowering") else 0.12
        for pk in pad_keys:
            place(t0, notes[pk], bar_len * 1.04, vel=string_vel, is_string=True)

        # Gentle classical piano bass & melodic arpeggio
        place(t0, notes[bass_k], bar_len * 0.96, vel=0.32, is_string=False)
        for i, ak in enumerate(arp_keys):
            place(t0 + i * (bar_len / 4.0), notes[ak], 1.25, vel=0.21, is_string=False)

        bar += 1

    # Soft classical hall tail
    reverb = mix.copy()
    for delay_ms, decay in [(90, 0.30), (165, 0.22), (255, 0.14)]:
        d_samp = int(sr * delay_ms / 1000.0)
        if d_samp < total_samples:
            reverb[d_samp:] += mix[:-d_samp] * decay
    mix = (0.68 * mix + 0.32 * reverb)[:n_exact]

    peak = np.max(np.abs(mix)) + 1e-6
    mix = (mix / peak) * 0.34

    # Duck gently during active speech, swell slightly during pauses so there is zero dead silence
    duck = np.full(n_exact, 0.88, dtype=np.float64)
    for b in beat_timings:
        s_i = max(0, int(b.get("speech_start", b["start"]) * sr))
        e_i = min(n_exact, int(b["speech_end"] * sr))
        duck[s_i:e_i] = 0.48

    win = int(sr * 0.35)
    if win > 1 and n_exact > win:
        duck = np.convolve(duck, np.ones(win) / win, mode="same")
    mix *= duck

    fi = min(int(sr * 1.0), n_exact // 4)
    fo = min(int(sr * 1.8), n_exact // 3)
    if fi > 0:
        mix[:fi] *= np.linspace(0.0, 1.0, fi)
    if fo > 0:
        mix[-fo:] *= np.linspace(1.0, 0.0, fo)

    wavfile.write(out_wav, sr, np.int16(np.clip(mix, -1.0, 1.0) * 32767))
    return out_wav


def get_background_music_clip(total_dur, beat_timings):
    bgm_wav = generate_classical_background_music(total_dur, beat_timings)
    return AudioFileClip(bgm_wav)

def _draw_light_glow(base_rgba, center, radius, color_rgb, max_alpha=48):
    glow = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    cx, cy = center
    step = max(8, radius // 10)
    for r in range(radius, 8, -step):
        a = max(2, int(max_alpha * ((1.0 - r / max(1, radius)) ** 1.6)))
        gdraw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=(color_rgb[0], color_rgb[1], color_rgb[2], a))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(10, radius // 12)))
    return Image.alpha_composite(base_rgba, glow)


def _draw_city_skyline(draw, ground_y, t, progress, accent_rgb):
    warm_light = (255, 200, 72, 230)
    soft_warm = (255, 196, 68, 95)

    # Steady, unpulsed distant & mid-ground city/home buildings (no wave or flicker)
    far_buildings = [
        (-20, 520, 155, ground_y, 0),
        (150, 435, 305, ground_y, 1),
        (300, 550, 445, ground_y, 2),
        (440, 405, 595, ground_y, 3),
        (590, 485, 745, ground_y, 4),
        (740, 385, 895, ground_y, 5),
        (890, 465, 1090, ground_y, 6),
    ]
    for x1, y1, x2, y2, b_id in far_buildings:
        draw.rectangle([(x1, y1), (x2, y2)], fill=(16, 18, 23, 255), outline=(72, 77, 92, 255), width=2)
        for r_i, wy in enumerate(range(y1 + 30, y2 - 75, 48)):
            for c_i, wx in enumerate(range(x1 + 20, x2 - 26, 38)):
                # Only occasional steady warm windows; most stay switched off
                lit_here = ((b_id * 5 + r_i * 3 + c_i * 7) % 9 == 0)
                if lit_here:
                    draw.rectangle([(wx, wy), (wx + 14, wy + 20)], fill=warm_light)
                else:
                    draw.rectangle([(wx, wy), (wx + 14, wy + 20)], fill=(23, 25, 32, 255), outline=(52, 56, 68, 255), width=1)

    # Steady side buildings/homes with selective warm lights
    side_blocks = [
        (20, 595, 215, ground_y, 10),
        (865, 560, 1060, ground_y, 20),
    ]
    for x1, y1, x2, y2, seed in side_blocks:
        draw.rectangle([(x1, y1), (x2, y2)], fill=(13, 14, 18, 255), outline=(150, 156, 170, 255), width=3)
        for r_i, wy in enumerate(range(y1 + 36, y2 - 85, 62)):
            for c_i, wx in enumerate(range(x1 + 22, x2 - 34, 48)):
                draw.rectangle([(wx, wy), (wx + 22, wy + 30)], fill=(22, 24, 30, 255), outline=(110, 116, 130, 255), width=2)
                if (seed + r_i * 2 + c_i) % 5 == 0:
                    draw.rectangle([(wx + 3, wy + 3), (wx + 19, wy + 27)], fill=warm_light)

    # Quiet street lane with smooth, steady vehicle movement
    road_top = ground_y - 64
    draw.rectangle([(0, road_top), (1080, ground_y)], fill=(11, 12, 16, 255))
    draw.line([(0, road_top), (1080, road_top)], fill=(125, 130, 144, 255), width=2)
    for dash_x in range(20, 1080, 95):
        draw.line([(dash_x, road_top + 32), (dash_x + 42, road_top + 32)], fill=(130, 136, 150, 170), width=2)

    car1_x = int(-160 + ((t * 110) % 1360))
    car1_y = road_top + 14
    draw.rounded_rectangle([(car1_x, car1_y), (car1_x + 102, car1_y + 32)], radius=8, fill=(17, 19, 25, 255), outline=(230, 234, 242, 255), width=2)
    draw.polygon([(car1_x + 20, car1_y), (car1_x + 34, car1_y - 13), (car1_x + 72, car1_y - 13), (car1_x + 84, car1_y)], fill=(17, 19, 25, 255), outline=(215, 220, 232, 255))
    draw.ellipse([(car1_x + 96, car1_y + 13), (car1_x + 108, car1_y + 25)], fill=warm_light)
    draw.polygon([(car1_x + 104, car1_y + 15), (car1_x + 215, car1_y + 5), (car1_x + 215, car1_y + 33)], fill=soft_warm)

    car2_x = int(1220 - ((t * 92) % 1440))
    car2_y = road_top + 36
    draw.rounded_rectangle([(car2_x, car2_y), (car2_x + 90, car2_y + 26)], radius=7, fill=(15, 16, 21, 255), outline=(190, 196, 210, 255), width=2)
    draw.ellipse([(car2_x - 7, car2_y + 9), (car2_x + 2, car2_y + 19)], fill=warm_light)


def draw_environment_stage(img_rgba, draw, env, t, progress, ground_y, accent_rgb):
    # Steady ambient warm glow with zero wave/oscillation
    if env in ("coffee_corner", "open_horizon"):
        img_rgba = _draw_light_glow(img_rgba, (560, ground_y - 260), 320, (255, 200, 72), max_alpha=34)
    elif env == "rain_alley":
        img_rgba = _draw_light_glow(img_rgba, (280, 320), 250, (255, 200, 72), max_alpha=30)
    else:
        img_rgba = _draw_light_glow(img_rgba, (540, ground_y - 320), 300, (255, 200, 72), max_alpha=24)
    draw = ImageDraw.Draw(img_rgba)

    _draw_city_skyline(draw, ground_y, t, progress, accent_rgb)

    draw.rectangle([(0, ground_y), (1080, 1920)], fill=(14, 15, 19, 255))
    draw.line([(0, ground_y), (1080, ground_y)], fill=(185, 190, 202, 255), width=4)

    for row in range(1, 7):
        y_line = ground_y + row * 46
        shade = max(26, 52 - row * 4)
        draw.line([(0, y_line), (1080, y_line)], fill=(shade, shade + 2, shade + 8, 255), width=2)

    for col in range(-3, 11):
        x_top = col * 145
        x_bot = 540 + (x_top - 540) * 1.5
        draw.line([(x_top, ground_y), (x_bot, 1920)], fill=(44, 46, 56, 255), width=2)

    if env == "night_street":
        draw.rectangle([(650, 320), (1035, ground_y)], fill=(12, 13, 17, 255), outline=(135, 140, 154, 255), width=3)
        draw.rounded_rectangle([(745, 650), (930, ground_y)], radius=78, fill=(20, 21, 26, 255), outline=(155, 160, 175, 255), width=3)
        for wy in [360, 490]:
            for wx in [690, 815]:
                is_warm = (wx == 690 and wy == 360)
                fill_col = (255, 200, 72, 220) if is_warm else (25, 27, 33, 255)
                draw.rectangle([(wx, wy), (wx + 82, wy + 82)], fill=fill_col, outline=(145, 150, 165, 255), width=2)
                draw.line([(wx + 41, wy), (wx + 41, wy + 82)], fill=(75, 78, 88, 255), width=2)
                draw.line([(wx, wy + 41), (wx + 82, wy + 41)], fill=(75, 78, 88, 255), width=2)

    elif env == "courtyard_ledge":
        draw.rounded_rectangle([(150, ground_y - 125), (930, ground_y)], radius=8, fill=(26, 28, 35, 255), outline=(195, 200, 212, 255), width=4)
        draw.rectangle([(210, ground_y), (255, ground_y + 38)], fill=(18, 19, 24, 255), outline=(120, 125, 138, 255), width=2)
        draw.rectangle([(825, ground_y), (870, ground_y + 38)], fill=(18, 19, 24, 255), outline=(120, 125, 138, 255), width=2)

    elif env == "rain_alley":
        # Steady lamp cone (no flicker)
        draw.polygon([(250, 260), (45, ground_y), (510, ground_y)], fill=(255, 200, 72, 34))
        draw.line([(250, ground_y), (250, 260), (345, 260)], fill=(195, 200, 214, 255), width=7)
        draw.ellipse([(325, 252), (375, 274)], fill=(255, 200, 72, 240))
        for i in range(44):
            rx = (i * 97 + int(t * 140)) % 1020 + 30
            ry = (i * 157 + int(t * 680)) % (ground_y - 130) + 110
            draw.line([(rx, ry), (rx - 14, ry + 44)], fill=(150, 158, 175, 175), width=2)

    elif env == "coffee_corner":
        draw.rounded_rectangle([(455, 1035), (805, 1051)], radius=5, fill=(235, 235, 242, 255))
        draw.line([(495, 1051), (478, ground_y)], fill=(195, 195, 205, 255), width=5)
        draw.line([(765, 1051), (782, ground_y)], fill=(195, 195, 205, 255), width=5)
        draw.ellipse([(522, 1026), (582, 1036)], fill=(215, 215, 222, 255))
        draw.pieslice([(532, 998), (572, 1028)], start=0, end=180, fill=(252, 252, 255, 255))
        draw.ellipse([(632, 954), (706, 1035)], fill=(12, 13, 17, 255), outline=(252, 252, 255, 255), width=4)
        draw.polygon(
            [(656, 956), (682, 956), (688, 912), (650, 912)],
            fill=(12, 13, 17, 255),
            outline=(252, 252, 255, 255),
            width=3,
        )
        draw.line([(684, 976), (722, 958)], fill=(252, 252, 255, 255), width=4)
        draw.arc([(700, 962), (732, 1012)], start=270, end=90, fill=(255, 200, 72, 255), width=4)
        steam_off = int((t * 22) % 42)
        draw.arc([(654, 862 - steam_off), (684, 898 - steam_off)], start=90, end=270, fill=(255, 200, 72, 185), width=3)

    elif env == "open_horizon":
        for ray_i in range(-3, 4):
            ang = math.radians(-90 + ray_i * 18)
            x_end = 540 + int(math.cos(ang) * 430)
            y_end = ground_y + int(math.sin(ang) * 430)
            draw.line([(540, ground_y), (x_end, y_end)], fill=(255, 200, 72, 65), width=3)
        draw.pieslice([(445, ground_y - 95), (635, ground_y + 95)], start=180, end=360, fill=(255, 200, 72, 240))

    return img_rgba, ImageDraw.Draw(img_rgba)


def draw_character_actor(
    draw,
    cx,
    cy,
    scale=1.0,
    t=0.0,
    speaking=False,
    look_dx=0,
    look_dy=0,
    head_tilt=0,
    brow_mode="calm",
    walk_phase=0.0,
    arm_pose="rest",
    holding_note=False,
    accent_rgb=(251, 191, 36),
):
    breath = math.sin(t * 2.4) * 4.0 * scale
    bob = abs(math.sin(walk_phase)) * -10.0 * scale if walk_phase != 0.0 else breath * 0.5
    cy_anim = int(cy + bob)
    head_cy = cy_anim + int(head_tilt * scale)

    r = int(112 * scale)
    lw = max(4, int(7 * scale))

    foot_y = head_cy + r + int(320 * scale)
    draw.ellipse(
        [(cx - int(98 * scale), foot_y - int(11 * scale)), (cx + int(98 * scale), foot_y + int(15 * scale))],
        fill=(7, 8, 10, 220),
    )

    draw.ellipse([(cx - r, head_cy - r), (cx + r, head_cy + r)], fill=(10, 11, 14, 255), outline=(252, 252, 255, 255), width=lw)
    draw.arc(
        [(cx - int(26 * scale), head_cy - r - int(32 * scale)), (cx + int(32 * scale), head_cy - r + int(14 * scale))],
        start=190,
        end=350,
        fill=(252, 252, 255, 255),
        width=max(3, int(6 * scale)),
    )

    blink_cycle = t % 3.4
    is_blinking = 3.15 < blink_cycle < 3.30
    ew, eh = int(54 * scale), int(60 * scale)
    ex_off = int(12 * scale)
    ey_off = int(-18 * scale) + int(head_tilt * 0.5 * scale)

    if is_blinking:
        draw.line([(cx - ex_off - ew, head_cy + ey_off + eh // 2), (cx - ex_off, head_cy + ey_off + eh // 2)], fill=(252, 252, 255, 255), width=lw)
        draw.line([(cx + ex_off, head_cy + ey_off + eh // 2), (cx + ex_off + ew, head_cy + ey_off + eh // 2)], fill=(252, 252, 255, 255), width=lw)
    else:
        draw.ellipse([(cx - ex_off - ew, head_cy + ey_off), (cx - ex_off, head_cy + ey_off + eh)], fill=(255, 255, 255, 255))
        draw.ellipse([(cx + ex_off, head_cy + ey_off), (cx + ex_off + ew, head_cy + ey_off + eh)], fill=(255, 255, 255, 255))
        pr = int(13 * scale)
        px_l = cx - ex_off - ew // 2 + int(look_dx * scale)
        px_r = cx + ex_off + ew // 2 + int(look_dx * scale)
        py = head_cy + ey_off + eh // 2 + int(look_dy * scale)
        draw.ellipse([(px_l - pr, py - pr), (px_l + pr, py + pr)], fill=(8, 9, 12, 255))
        draw.ellipse([(px_r - pr, py - pr), (px_r + pr, py + pr)], fill=(8, 9, 12, 255))
        cl_r = max(2, int(4 * scale))
        draw.ellipse([(px_l - pr + 2, py - pr + 2), (px_l - pr + 2 + cl_r * 2, py - pr + 2 + cl_r * 2)], fill=(255, 255, 255, 255))
        draw.ellipse([(px_r - pr + 2, py - pr + 2), (px_r - pr + 2 + cl_r * 2, py - pr + 2 + cl_r * 2)], fill=(255, 255, 255, 255))

    by = head_cy + ey_off - int(12 * scale)
    if brow_mode == "worry":
        draw.line([(cx - ex_off - ew, by + int(6 * scale)), (cx - ex_off, by - int(6 * scale))], fill=(240, 240, 245, 255), width=max(3, int(4 * scale)))
        draw.line([(cx + ex_off, by - int(6 * scale)), (cx + ex_off + ew, by + int(6 * scale))], fill=(240, 240, 245, 255), width=max(3, int(4 * scale)))
    elif brow_mode == "warm":
        draw.arc([(cx - ex_off - ew, by - int(8 * scale)), (cx - ex_off, by + int(10 * scale))], start=190, end=350, fill=(240, 240, 245, 255), width=max(3, int(4 * scale)))
        draw.arc([(cx + ex_off, by - int(8 * scale)), (cx + ex_off + ew, by + int(10 * scale))], start=190, end=350, fill=(240, 240, 245, 255), width=max(3, int(4 * scale)))

    if speaking:
        mouth_h = int((5 + 5 * abs(math.sin(t * 11.0))) * scale)
        draw.ellipse(
            [(cx - int(12 * scale), head_cy + int(56 * scale)), (cx + int(12 * scale), head_cy + int(56 * scale) + mouth_h)],
            outline=(235, 235, 240, 255),
            width=max(2, int(3 * scale)),
        )

    top_y = head_cy + r + int(10 * scale)
    bot_y = top_y + int(215 * scale)
    spread = int(breath * 0.6)
    draw.polygon(
        [
            (cx - int(66 * scale) - spread, top_y),
            (cx + int(66 * scale) + spread, top_y),
            (cx + int(96 * scale) + spread, bot_y),
            (cx - int(96 * scale) - spread, bot_y),
        ],
        fill=(11, 12, 16, 255),
        outline=(252, 252, 255, 255),
        width=lw,
    )
    draw.line([(cx, top_y + int(6 * scale)), (cx - int(22 * scale), top_y + int(78 * scale))], fill=(140, 146, 160, 220), width=max(2, int(3 * scale)))
    draw.line([(cx, top_y + int(6 * scale)), (cx + int(22 * scale), top_y + int(78 * scale))], fill=(140, 146, 160, 220), width=max(2, int(3 * scale)))

    em_y = top_y + int(98 * scale)
    em_r = int(11 * scale)
    draw.ellipse([(cx - em_r, em_y - em_r), (cx + em_r, em_y + em_r)], outline=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 235), width=max(2, int(3 * scale)))

    shoulder_y = top_y + int(35 * scale)
    if arm_pose == "reach_right":
        draw.line([(cx + int(70 * scale), shoulder_y), (cx + int(185 * scale), shoulder_y + int(10 * scale))], fill=accent_rgb, width=lw + 1)
        draw.ellipse([(cx + int(176 * scale), shoulder_y - int(2 * scale)), (cx + int(202 * scale), shoulder_y + int(24 * scale))], fill=accent_rgb)
    elif arm_pose == "reach_left":
        draw.line([(cx - int(70 * scale), shoulder_y), (cx - int(185 * scale), shoulder_y + int(10 * scale))], fill=accent_rgb, width=lw + 1)
        draw.ellipse([(cx - int(202 * scale), shoulder_y - int(2 * scale)), (cx - int(176 * scale), shoulder_y + int(24 * scale))], fill=accent_rgb)
    elif arm_pose == "shoulder_comfort":
        draw.line([(cx - int(68 * scale), shoulder_y), (cx - int(175 * scale), shoulder_y - int(8 * scale))], fill=accent_rgb, width=lw + 1)

    if holding_note:
        nx, ny = cx + int(82 * scale), shoulder_y + int(42 * scale)
        draw.rectangle([(nx, ny), (nx + int(58 * scale), ny + int(40 * scale))], fill=(242, 244, 250, 255), outline=(25, 27, 34, 255), width=2)
        draw.line([(nx + 10, ny + 14), (nx + int(48 * scale), ny + 14)], fill=(70, 74, 86, 255), width=2)
        draw.line([(nx + 10, ny + 25), (nx + int(38 * scale), ny + 25)], fill=(70, 74, 86, 255), width=2)

    leg_y = bot_y + int(95 * scale)
    swing = math.sin(walk_phase) * 34 * scale if walk_phase != 0.0 else 0
    draw.line([(cx - int(34 * scale), bot_y), (cx - int(34 * scale) + int(swing), leg_y)], fill=(252, 252, 255, 255), width=lw)
    draw.line([(cx + int(34 * scale), bot_y), (cx + int(34 * scale) - int(swing), leg_y)], fill=(252, 252, 255, 255), width=lw)


def render_acting_beat_clip(beat, duration, accent_rgb):
    action = beat["action"]
    env = beat.get("environment", "night_street")
    speech_end_local = beat["speech_end"] - beat["start"]
    fade_dur = min(0.32, duration * 0.22)

    def make_frame(t):
        progress = t / max(duration, 0.1)
        speaking = t < speech_end_local
        img_rgba = Image.new("RGBA", (1080, 1920), (6, 7, 10, 255))
        draw = ImageDraw.Draw(img_rgba)
        ground_y = 1220

        img_rgba, draw = draw_environment_stage(img_rgba, draw, env, t, progress, ground_y, accent_rgb)

        if action == "alone_heavy":
            draw_character_actor(
                draw, 520, 795, scale=1.02, t=t, speaking=speaking,
                look_dx=-6, look_dy=12, head_tilt=10, brow_mode="worry", accent_rgb=accent_rgb,
            )

        elif action == "crowd_leaving":
            draw_character_actor(
                draw, 320, 815, scale=0.96, t=t, speaking=speaking,
                look_dx=14, look_dy=4, head_tilt=5, brow_mode="worry", accent_rgb=accent_rgb,
            )
            draw_character_actor(draw, 540, 865, scale=0.68, t=t, look_dx=10, accent_rgb=accent_rgb)
            away_x1 = int(660 + progress * 200)
            away_x2 = int(785 + progress * 220)
            draw_character_actor(draw, away_x1, 855, scale=0.72, t=t, walk_phase=t * 6.5, look_dx=14, accent_rgb=accent_rgb)
            draw_character_actor(draw, away_x2, 875, scale=0.62, t=t + 0.5, walk_phase=t * 6.5 + 1.2, look_dx=14, accent_rgb=accent_rgb)

        elif action == "deep_thought":
            draw_character_actor(
                draw, 355, 815, scale=0.96, t=t, speaking=speaking,
                look_dx=12, look_dy=6, head_tilt=7, brow_mode="calm", holding_note=True, accent_rgb=accent_rgb,
            )

        elif action == "silent_support":
            approach = min(1.0, progress * 1.8)
            friend_x = int(835 - approach * 185)
            draw_character_actor(
                draw, 415, 815, scale=0.96, t=t, speaking=speaking,
                look_dx=12, head_tilt=int(8 * (1 - approach)), brow_mode="warm", accent_rgb=accent_rgb,
            )
            draw_character_actor(
                draw, friend_x, 815, scale=0.96, t=t,
                walk_phase=(t * 5.0 if approach < 0.95 else 0.0),
                look_dx=-14, brow_mode="warm",
                arm_pose=("shoulder_comfort" if approach >= 0.85 else "rest"),
                accent_rgb=accent_rgb,
            )

        elif action == "helping_hand":
            draw_character_actor(
                draw, 375, 820, scale=0.95, t=t, speaking=speaking,
                look_dx=14, brow_mode="warm", arm_pose="reach_right", accent_rgb=accent_rgb,
            )
            draw_character_actor(
                draw, 705, 820, scale=0.95, t=t,
                look_dx=-14, brow_mode="warm", arm_pose="reach_left", accent_rgb=accent_rgb,
            )

        else:
            step_x = int(progress * 58)
            draw_character_actor(
                draw, 410 + step_x, 825, scale=0.93, t=t, speaking=speaking,
                walk_phase=t * 4.8, look_dx=10, brow_mode="warm", accent_rgb=accent_rgb,
            )
            draw_character_actor(
                draw, 635 + step_x, 825, scale=0.93, t=t + 0.4,
                walk_phase=t * 4.8 + 1.0, look_dx=10, brow_mode="warm", accent_rgb=accent_rgb,
            )

        zoom = 1.0 + 0.045 * progress
        zw = int(1080 / zoom)
        zh = int(1920 / zoom)
        pan_x = int((1080 - zw) * (0.45 + 0.10 * math.sin(progress * math.pi)))
        pan_y = int((1920 - zh) * 0.42)
        cropped = img_rgba.crop((pan_x, pan_y, pan_x + zw, pan_y + zh)).resize((1080, 1920), Image.Resampling.BICUBIC)

        rgb = np.array(cropped.convert("RGB"), dtype=np.float32)
        if t < fade_dur:
            rgb *= (t / max(fade_dur, 1e-4))
        elif t > duration - fade_dur:
            rgb *= max(0.0, (duration - t) / max(fade_dur, 1e-4))

        return np.clip(rgb, 0, 255).astype(np.uint8)

    return VideoClip(make_frame, duration=duration)


def build_beat_synced_captions(beat_timings, words_per_chunk=3):
    chunks = []
    for beat in beat_timings:
        words = beat["amharic"].split()
        if not words:
            continue
        sp_start = beat.get("speech_start", beat["start"])
        sp_end = max(sp_start + 0.4, beat["speech_end"])
        speak_dur = sp_end - sp_start

        weights = [max(len(w), 3) for w in words]
        total_w = sum(weights)

        cursor = sp_start
        spans = []
        for w_str, w_val in zip(words, weights):
            d = (w_val / total_w) * speak_dur
            spans.append((cursor, cursor + d, w_str))
            cursor += d

        for i in range(0, len(spans), words_per_chunk):
            batch = spans[i : i + words_per_chunk]
            start_t = batch[0][0]
            if i + words_per_chunk >= len(spans):
                end_t = min(beat["end"], sp_end + 0.25)
            else:
                end_t = batch[-1][1]
            chunks.append((start_t, max(start_t + 0.25, end_t), " ".join(x[2] for x in batch)))
    return chunks


def make_amharic_caption_clip(phrase, start, end, accent_color=COLOR_ETHIOPIAN_GOLD):
    img = Image.new("RGBA", (1020, 260), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = get_amharic_font(62)

    words = phrase.split()
    if len(words) >= 2:
        lines = [(" ".join(words[:-1]), COLOR_PURE_WHITE), (words[-1], accent_color)]
    else:
        lines = [(phrase, accent_color)]

    y = 35
    for text_line, color in lines:
        bbox = draw.textbbox((0, 0), text_line, font=font)
        w = bbox[2] - bbox[0]
        draw.text(
            ((1020 - w) // 2, y),
            text_line,
            font=font,
            fill=color,
            stroke_width=5,
            stroke_fill=(0, 0, 0, 255),
        )
        y += 90

    dur = max(end - start, 0.1)
    rgb_arr = np.array(img.convert("RGB"))
    mask_arr = np.array(img)[:, :, 3] / 255.0
    return (
        VideoClip(lambda t: rgb_arr, duration=dur)
        .set_mask(VideoClip(lambda t: mask_arr, duration=dur, ismask=True))
        .set_position(("center", 1340))
        .set_start(start)
        .set_end(end)
    )


def make_watermark_badge(duration):
    img = Image.new("RGBA", (600, 80), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = get_amharic_font(34)
    text = "የሕይወት መስመር"
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    draw.text(((600 - w) // 2, 15), text, font=font, fill=(251, 191, 36, 195))
    rgb_arr = np.array(img.convert("RGB"))
    mask_arr = np.array(img)[:, :, 3] / 255.0
    return (
        VideoClip(lambda t: rgb_arr, duration=duration)
        .set_mask(VideoClip(lambda t: mask_arr, duration=duration, ismask=True))
        .set_position(("center", 1680))
    )


def build_acting_reel(beat_timings, storyboard, voice_wav, total_dur, output_path="yehiwot_mesmer_reel.mp4"):
    accent_rgba = ACCENT_MAP.get(storyboard.get("accent_color", "gold"), COLOR_ETHIOPIAN_GOLD)
    accent_rgb = accent_rgba[:3]

    beat_clips = [
        render_acting_beat_clip(beat, max(beat["end"] - beat["start"], 0.2), accent_rgb)
        for beat in beat_timings
    ]
    video_track = concatenate_videoclips(beat_clips, method="compose")

    voice_audio = AudioFileClip(voice_wav).volumex(1.55)
    bgm_audio = get_background_music_clip(total_dur, beat_timings).volumex(0.92)
    mixed_audio = CompositeAudioClip([bgm_audio, voice_audio]).set_duration(total_dur)

    layers = [video_track, make_watermark_badge(total_dur)]
    for start, end, phrase in build_beat_synced_captions(beat_timings):
        layers.append(make_amharic_caption_clip(phrase, start, end, accent_color=accent_rgba))

    final_video = CompositeVideoClip(layers, size=(1080, 1920)).set_audio(mixed_audio)
    if output_path == "yehiwot_mesmer_reel.mp4" and os.path.basename(voice_wav) == "calm_narration.wav":
        output_path = "yehiwot_mesmer_visual_guide.mp4"

    final_video = CompositeVideoClip(layers, size=(1080, 1920)).set_audio(mixed_audio)
    final_video.write_videofile(
        output_path, fps=30, codec="libx264", audio_codec="aac", threads=2
    )
    return output_path
    final_video.write_videofile(
        output_path, fps=30, codec="libx264", audio_codec="aac", threads=2
    )
    return output_path


if __name__ == "__main__":
    os.makedirs(VOICEOVER_DIR, exist_ok=True)
    history = load_history()

    recorded_path, recorded_tag = find_recorded_voiceover(history)
    if recorded_path:
        sidecar = load_voiceover_metadata(recorded_path)
        storyboard = sidecar if sidecar and "beats" in sidecar else generate_amharic_acting_script(history)
        history_entry = recorded_tag
    else:
        storyboard = generate_amharic_acting_script(history)
        history_entry = storyboard["topic_id"]

    print("Topic:", storyboard.get("topic_id", "Recorded Episode"))
    print("Amharic Title:", storyboard.get("amharic_title", "የሕይወት መስመር"))
    for i, b in enumerate(storyboard["beats"]):
        print(f"  Beat {i+1} [{b.get('environment','night_street')} | {b['emotion']} -> {b['action']}]: {b['amharic']}")

    voice_wav, beat_timings, total_dur = asyncio.run(
        synthesize_calm_emotional_beats(storyboard["beats"], recorded_audio_path=recorded_path)
    )
    output_file = build_acting_reel(beat_timings, storyboard, voice_wav, total_dur)
    save_history(history, history_entry)
    print(f"SUCCESS! Watch your animated Reel at: {os.path.abspath(output_file)}")
    default_out = "yehiwot_mesmer_visual_guide.mp4" if os.path.basename(voice_wav) == "calm_narration.wav" else "yehiwot_mesmer_reel.mp4"
