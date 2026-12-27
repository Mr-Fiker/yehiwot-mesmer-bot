import os
import re
import glob
import math
import json
import time
import argparse
import asyncio
import numpy as np
import edge_tts
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from google import genai
from moviepy.editor import (
    VideoClip,
    VideoFileClip,
    AudioFileClip,
    CompositeAudioClip,
)

if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MOTIONS_DIR = os.path.join(ASSETS_DIR, "motions")
PRIMARY_BANNER_PATH = os.path.join(ASSETS_DIR, "primary_banner.jpg")
PRIMARY_MASCOT_PATH = os.path.join(ASSETS_DIR, "primary_mascot.jpeg")

HISTORY_FILE = os.path.join(BASE_DIR, "history.json")
FONT_FILE = os.path.join(BASE_DIR, "NotoSansEthiopic-Bold.ttf")
MUSIC_DIR = os.path.join(BASE_DIR, "music")
VOICEOVER_DIR = os.path.join(BASE_DIR, "voiceovers")

VIDEO_W = 1080
VIDEO_H = 1920
FPS = 30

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

ACTION_CLIP_MAP = {
    "deep_thought": "deep_thought.mp4",
    "alone_heavy": "alone_heavy.mp4",
    "crowd_leaving": "crowd_leaving.mp4",
    "silent_support": "silent_support.mp4",
    "helping_hand": "helping_hand.mp4",
    "walking_forward": "walking_forward.mp4",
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
        "fb_caption": (
            "ወደ ሕይወትህ የሚመጡ ሰዎችን መቼም አትውቀስ፤ ሁሉም ዛሬ የምትሆነውን ሰው ለመቅረጽ ይረዳሉ። "
            "#የሕይወትመስመር #ስነልቦና #ሕይወት #YeHiwotMesmer #Ethiopia"
        ),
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

_LOCKED_BANNER_BASE = None
_LOCKED_MASCOT_BASE = None


def verify_locked_assets() -> None:
    for path in (PRIMARY_BANNER_PATH, PRIMARY_MASCOT_PATH):
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise FileNotFoundError(f"Missing locked asset: {path}")


def _load_locked_assets():
    global _LOCKED_BANNER_BASE, _LOCKED_MASCOT_BASE
    verify_locked_assets()

    if _LOCKED_BANNER_BASE is None:
        banner = Image.open(PRIMARY_BANNER_PATH).convert("RGBA")
        bg = banner.resize((VIDEO_W, VIDEO_H), Image.Resampling.LANCZOS)
        bg = bg.filter(ImageFilter.GaussianBlur(radius=18))
        dark_overlay = Image.new("RGBA", (VIDEO_W, VIDEO_H), (8, 10, 14, 145))
        _LOCKED_BANNER_BASE = (banner, Image.alpha_composite(bg, dark_overlay))

    if _LOCKED_MASCOT_BASE is None:
        mascot = Image.open(PRIMARY_MASCOT_PATH).convert("RGBA")
        size = 460
        mascot_sq = mascot.resize((size, size), Image.Resampling.LANCZOS)
        mask = Image.new("L", (size, size), 0)
        draw_mask = ImageDraw.Draw(mask)
        draw_mask.ellipse((6, 6, size - 6, size - 6), fill=255)
        mascot_sq.putalpha(mask)

        ring = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        ring_draw = ImageDraw.Draw(ring)
        ring_draw.ellipse((4, 4, size - 4, size - 4), outline=COLOR_ETHIOPIAN_GOLD, width=5)
        _LOCKED_MASCOT_BASE = Image.alpha_composite(mascot_sq, ring)

    return _LOCKED_BANNER_BASE, _LOCKED_MASCOT_BASE


def save_beat_manifest(out_path, title_amharic, beat_timings, voice_wav_path, bgm_wav_path):
    payload = {
        "channel": "የሕይወት መስመር",
        "title": title_amharic,
        "voice_wav": voice_wav_path,
        "bgm_wav": bgm_wav_path,
        "beats": beat_timings,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def resolve_motion_clip(action: str):
    os.makedirs(MOTIONS_DIR, exist_ok=True)
    fname = ACTION_CLIP_MAP.get(action)
    if not fname:
        return None
    fpath = os.path.join(MOTIONS_DIR, fname)
    return fpath if os.path.isfile(fpath) and os.path.getsize(fpath) > 0 else None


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
    You are the lead writer and animation director for 'የሕይወት መስመር' (YeHiwot Mesmer), an Amharic psychology & life-wisdom Reels channel.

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


async def synthesize_edge_tts_fallback(beats, out_voice_wav="calm_narration.wav"):
    voice = "am-ET-MekdesNeural"
    segments = []
    for idx, beat in enumerate(beats):
        clean_line = normalize_amharic_speech(beat["amharic"])
        phonetic_line = prepare_tts_phonetics(clean_line)
        seg_path = os.path.join(BASE_DIR, f"pause_{idx}.wav")
        mp3_tmp = os.path.join(BASE_DIR, f"tts_seg_{idx}.mp3")
        try:
            communicate = edge_tts.Communicate(phonetic_line, voice=voice, rate="-8%")
            await communicate.save(mp3_tmp)
            clip = AudioFileClip(mp3_tmp)
            clip.write_audiofile(seg_path, fps=24000, nbytes=2, logger=None)
            dur = clip.duration
            clip.close()
            if os.path.exists(mp3_tmp):
                os.remove(mp3_tmp)
        except Exception as e:
            print(f"Edge TTS fallback on beat {idx} ({e}), using silence.")
            dur = max(3.6, len(clean_line.split()) * 0.48)
            make_silence_wav(dur, seg_path)
        segments.append((seg_path, dur))

    audio_clips = [AudioFileClip(p) for p, _ in segments]
    combined = CompositeAudioClip(
        [c.set_start(sum(x[1] for x in segments[:i])) for i, c in enumerate(audio_clips)]
    )
    total_dur = sum(d for _, d in segments)
    combined.duration = total_dur
    out_path = os.path.join(BASE_DIR, out_voice_wav)
    combined.write_audiofile(out_path, fps=44100, nbytes=2, logger=None)
    for c in audio_clips:
        c.close()
    return out_path, total_dur


def enhance_charismatic_voice(input_audio_path, out_wav="charismatic_voice.wav"):
    clip = AudioFileClip(input_audio_path)
    sr = 44100
    temp_raw = os.path.join(BASE_DIR, "raw_voice_temp.wav")
    clip.write_audiofile(temp_raw, fps=sr, nbytes=2, logger=None)
    clip.close()
    rate, data = wavfile.read(temp_raw)

    audio = data.astype(np.float64)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    peak_in = np.max(np.abs(audio))
    if peak_in > 0:
        audio = audio / peak_in

    hp_sos = butter(3, 72.0, btype="highpass", fs=rate, output="sos")
    cleaned = sosfilt(hp_sos, audio)

    chest_sos = butter(2, 195.0, btype="lowpass", fs=rate, output="sos")
    chest_band = sosfilt(chest_sos, cleaned)

    deep_lp = butter(2, 115.0, btype="lowpass", fs=rate, output="sos")
    deep_sub = sosfilt(deep_lp, np.tanh(cleaned * 2.1))

    presence_sos = butter(2, 2600.0, btype="highpass", fs=rate, output="sos")
    presence_band = sosfilt(presence_sos, cleaned)

    shaped = cleaned + (0.78 * chest_band) + (0.22 * deep_sub) + (0.24 * presence_band)
    shaped = np.tanh(shaped * 1.24) / np.tanh(1.24)

    threshold = 0.30
    mag = np.abs(shaped)
    gain = np.ones_like(shaped)
    over = mag > threshold
    gain[over] = (threshold + (mag[over] - threshold) * 0.30) / np.maximum(mag[over], 1e-6)
    shaped = shaped * gain

    delay = int(rate * 0.045)
    if len(shaped) > delay:
        hall = shaped.copy()
        hall[delay:] += 0.14 * shaped[:-delay]
        shaped = 0.88 * shaped + 0.12 * hall

    max_out = np.max(np.abs(shaped)) + 1e-6
    shaped = (shaped / max_out) * 0.92
    pcm = np.int16(np.clip(shaped, -1.0, 1.0) * 32767)
    out_path = os.path.join(BASE_DIR, out_wav)
    wavfile.write(out_path, rate, pcm)
    return out_path


def build_timings_from_recorded_audio(audio_path, beats):
    enhanced_wav = enhance_charismatic_voice(audio_path)
    sr, samples = wavfile.read(enhanced_wav)
    mono = samples.astype(np.float64) / 32768.0
    if mono.ndim > 1:
        mono = np.mean(mono, axis=1)

    total_dur = max(len(mono) / float(sr), 3.0)
    n_beats = max(1, len(beats))
    slot_dur = total_dur / n_beats

    win_n = max(1, int(sr * 0.08))
    hop_n = max(1, int(sr * 0.02))
    energies, times = [], []
    for start_i in range(0, len(mono), hop_n):
        seg = mono[start_i : start_i + win_n]
        if len(seg) == 0:
            break
        energies.append(float(np.sqrt(np.mean(seg ** 2))))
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

    return enhanced_wav, beat_timings, total_dur


async def synthesize_calm_emotional_beats(
    beats,
    out_voice_wav="calm_narration.wav",
    recorded_audio_path=None,
    use_tts_fallback=False,
):
    if recorded_audio_path and os.path.exists(recorded_audio_path):
        return build_timings_from_recorded_audio(recorded_audio_path, beats)

    voice_path = os.path.join(BASE_DIR, out_voice_wav)
    if use_tts_fallback:
        tts_wav, total_dur = await synthesize_edge_tts_fallback(beats, out_voice_wav=out_voice_wav)
        enhanced_wav = enhance_charismatic_voice(tts_wav)
        _, beat_timings, _ = build_timings_from_recorded_audio(enhanced_wav, beats)
        return enhanced_wav, beat_timings, total_dur

    beat_timings = []
    cursor = 0.0
    for beat in beats:
        display_line = normalize_amharic_speech(beat["amharic"])
        words = display_line.split()
        word_count = max(3, len(words))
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
            "speech_start": cursor + 0.15,
            "speech_end": cursor + speech_dur,
            "end": cursor + speech_dur + pause_dur,
            "amharic": display_line,
            "action": action,
            "environment": env,
            "emotion": beat.get("emotion", "reflective"),
        })
        cursor += speech_dur + pause_dur

    make_silence_wav(cursor, voice_path)
    return voice_path, beat_timings, cursor


def _synth_classical_voice_note(freq, dur, sr=44100, velocity=0.5, is_string=False):
    n = int(sr * dur)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    t = np.linspace(0, dur, n, endpoint=False)
    if is_string:
        attack = 1.0 - np.exp(-t / 0.28)
        release = np.exp(-t / max(0.4, dur * 0.65))
        tone = (
            0.75 * np.sin(2 * np.pi * freq * t)
            + 0.30 * np.sin(2 * np.pi * (freq * 1.003) * t)
            + 0.22 * np.sin(2 * np.pi * (2 * freq) * t)
            + 0.08 * np.sin(2 * np.pi * (3 * freq) * t)
        )
        return tone * attack * release * velocity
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

        string_vel = 0.16 if emo in ("warm", "empowering") else 0.12
        for pk in pad_keys:
            place(t0, notes[pk], bar_len * 1.04, vel=string_vel, is_string=True)

        place(t0, notes[bass_k], bar_len * 0.96, vel=0.32, is_string=False)
        for i, ak in enumerate(arp_keys):
            place(t0 + i * (bar_len / 4.0), notes[ak], 1.25, vel=0.21, is_string=False)
        bar += 1

    reverb = mix.copy()
    for delay_ms, decay in [(90, 0.30), (165, 0.22), (255, 0.14)]:
        d_samp = int(sr * delay_ms / 1000.0)
        if d_samp < total_samples:
            reverb[d_samp:] += mix[:-d_samp] * decay
    mix = (0.68 * mix + 0.32 * reverb)[:n_exact]

    peak = np.max(np.abs(mix)) + 1e-6
    mix = (mix / peak) * 0.34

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

    out_path = os.path.join(BASE_DIR, out_wav)
    wavfile.write(out_path, sr, np.int16(np.clip(mix, -1.0, 1.0) * 32767))
    return out_path


def _wrap_amharic_lines(draw, text, font, max_width):
    words = text.split()
    if not words:
        return []
    lines = []
    current = words[0]
    for w in words[1:]:
        candidate = f"{current} {w}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = w
    lines.append(current)
    return lines


def _draw_safe_captions(frame, title_amharic, caption_amharic, accent_rgba):
    draw = ImageDraw.Draw(frame)
    title_font = get_amharic_font(44)
    caption_font = get_amharic_font(56)
    footer_font = get_amharic_font(34)

    header_box = (60, 105, VIDEO_W - 60, 195)
    draw.rounded_rectangle(header_box, radius=24, fill=(10, 12, 18, 190), outline=accent_rgba, width=2)
    t_lines = _wrap_amharic_lines(draw, f"የሕይወት መስመር  •  {title_amharic}", title_font, VIDEO_W - 160)
    if t_lines:
        bbox = draw.textbbox((0, 0), t_lines[0], font=title_font)
        tx = (VIDEO_W - (bbox[2] - bbox[0])) // 2
        draw.text((tx, 124), t_lines[0], font=title_font, fill=accent_rgba)

    cap_lines = _wrap_amharic_lines(draw, caption_amharic, caption_font, VIDEO_W - 140)
    line_h = 74
    block_h = max(120, len(cap_lines) * line_h + 44)
    cap_top = 1385
    draw.rounded_rectangle(
        (56, cap_top, VIDEO_W - 56, cap_top + block_h),
        radius=28,
        fill=(8, 10, 15, 215),
        outline=(255, 255, 255, 55),
        width=2,
    )
    cy = cap_top + 22
    for idx, line in enumerate(cap_lines[:3]):
        bbox = draw.textbbox((0, 0), line, font=caption_font)
        cx = (VIDEO_W - (bbox[2] - bbox[0])) // 2
        color = accent_rgba if idx == 0 else COLOR_PURE_WHITE
        draw.text((cx + 2, cy + 2), line, font=caption_font, fill=(0, 0, 0, 220))
        draw.text((cx, cy), line, font=caption_font, fill=color)
        cy += line_h

    footer_text = "መልካም ሕይወት።  #የሕይወትመስመር"
    fbbox = draw.textbbox((0, 0), footer_text, font=footer_font)
    fx = (VIDEO_W - (fbbox[2] - fbbox[0])) // 2
    draw.text((fx, 1785), footer_text, font=footer_font, fill=(225, 228, 236, 215))
    return frame


def build_locked_asset_frame(
    t,
    duration,
    title_amharic,
    caption_amharic,
    env="night_street",
    speaking=False,
    accent_rgba=COLOR_ETHIOPIAN_GOLD,
):
    (banner_raw, bg_blurred), mascot_base = _load_locked_assets()
    frame = bg_blurred.copy()

    progress = min(1.0, max(0.0, t / max(duration, 1.0)))
    zoom = 1.0 + (0.07 * progress)
    banner_h = 560
    bw = int(VIDEO_W * zoom)
    bh = int(banner_h * zoom)
    banner_zoom = banner_raw.resize((bw, bh), Image.Resampling.LANCZOS)
    crop_x = max(0, min(bw - VIDEO_W, (bw - VIDEO_W) // 2 + int(math.sin(t * 0.35) * 20)))
    crop_y = max(0, min(bh - banner_h, (bh - banner_h) // 2))
    banner_crop = banner_zoom.crop((crop_x, crop_y, crop_x + VIDEO_W, crop_y + banner_h))

    banner_mask = Image.new("L", (VIDEO_W, banner_h), 0)
    ImageDraw.Draw(banner_mask).rounded_rectangle((28, 0, VIDEO_W - 28, banner_h), radius=32, fill=255)
    banner_crop.putalpha(banner_mask)
    frame.alpha_composite(banner_crop, (0, 230))

    pulse = 1.0 + (0.025 * math.sin(t * 2.2)) + (0.015 * abs(math.sin(t * 6.0)) if speaking else 0.0)
    ms = int(460 * pulse)
    mascot_anim = mascot_base.resize((ms, ms), Image.Resampling.LANCZOS)
    mx = (VIDEO_W - ms) // 2 + int(math.sin(t * 0.85) * 14)
    my = 855 + int(math.sin(t * 2.0) * 10)
    frame.alpha_composite(mascot_anim, (mx, my))

    if env == "rain_alley":
        rain_draw = ImageDraw.Draw(frame)
        for i in range(32):
            rx = (i * 97 + int(t * 140)) % (VIDEO_W - 60) + 30
            ry = (i * 157 + int(t * 680)) % 1200 + 210
            rain_draw.line([(rx, ry), (rx - 12, ry + 36)], fill=(255, 220, 140, 80), width=2)

    frame = _draw_safe_captions(frame, title_amharic, caption_amharic, accent_rgba)
    return frame.convert("RGB")


def render_anchored_clip(
    beat_timings,
    title_amharic,
    voice_wav_path,
    bgm_wav_path,
    out_mp4,
    accent_rgba=COLOR_ETHIOPIAN_GOLD,
    max_duration=None,
):
    verify_locked_assets()
    voice_clip = AudioFileClip(voice_wav_path)
    bgm_clip = AudioFileClip(bgm_wav_path)

    total_dur = voice_clip.duration
    if max_duration is not None:
        total_dur = min(total_dur, float(max_duration))

    voice_sub = voice_clip.subclip(0, total_dur)
    bgm_sub = bgm_clip.subclip(0, min(bgm_clip.duration, total_dur))
    final_audio = CompositeAudioClip([voice_sub, bgm_sub]).set_duration(total_dur)

    motion_clips = {}
    for b in beat_timings:
        action = b.get("action", "deep_thought")
        if action not in motion_clips:
            clip_path = resolve_motion_clip(action)
            if clip_path:
                try:
                    motion_clips[action] = VideoFileClip(clip_path)
                except Exception as e:
                    print(f"Motion clip load failed for {action}: {e}")
                    motion_clips[action] = None
            else:
                motion_clips[action] = None

    _, bg_blurred = _load_locked_assets()[0]

    def make_frame(t):
        active_beat = beat_timings[-1]
        for b in beat_timings:
            if b["start"] <= t < b["end"]:
                active_beat = b
                break

        is_speaking = (
            active_beat.get("speech_start", active_beat["start"])
            <= t
            <= active_beat["speech_end"]
        )
        action = active_beat.get("action", "deep_thought")
        motion_clip = motion_clips.get(action)

        if motion_clip is not None:
            local_t = (t - active_beat["start"]) % max(motion_clip.duration, 0.1)
            motion_frame = Image.fromarray(motion_clip.get_frame(local_t)).convert("RGBA")
            frame = bg_blurred.copy()
            motion_resized = motion_frame.resize((VIDEO_W - 80, 1080), Image.Resampling.LANCZOS)
            motion_mask = Image.new("L", (VIDEO_W - 80, 1080), 0)
            ImageDraw.Draw(motion_mask).rounded_rectangle((0, 0, VIDEO_W - 80, 1080), radius=36, fill=255)
            motion_resized.putalpha(motion_mask)
            frame.alpha_composite(motion_resized, (40, 250))
            frame = _draw_safe_captions(frame, title_amharic, active_beat["amharic"], accent_rgba)
            return np.array(frame.convert("RGB"))

        img = build_locked_asset_frame(
            t=t,
            duration=total_dur,
            title_amharic=title_amharic,
            caption_amharic=active_beat["amharic"],
            env=active_beat.get("environment", "night_street"),
            speaking=is_speaking,
            accent_rgba=accent_rgba,
        )
        return np.array(img)

    video = VideoClip(make_frame, duration=total_dur).set_audio(final_audio)
    temp_audio = os.path.join(BASE_DIR, "reel_temp_audio.m4a")
    video.write_videofile(
        out_mp4,
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        bitrate="4500k",
        audio_bitrate="192k",
        temp_audiofile=temp_audio,
        remove_temp=True,
        preset="medium",
        ffmpeg_params=["-pix_fmt", "yuv420p"],
        logger=None,
    )
    video.close()
    for mc in motion_clips.values():
        if mc is not None:
            mc.close()
    voice_clip.close()
    bgm_clip.close()
    return out_mp4


async def run_pipeline(test_seconds=None, use_tts_fallback=False, out_name="yehiwot_mesmer_reel.mp4"):
    verify_locked_assets()
    history = load_history()

    recorded_path, tag = find_recorded_voiceover(history)
    meta = load_voiceover_metadata(recorded_path) if recorded_path else None

    if meta and "beats" in meta:
        script = meta
        print(f"Loaded sidecar metadata for {recorded_path}")
    else:
        script = generate_amharic_acting_script(history)

    beats = script.get("beats", CURATED_FALLBACK_SCRIPTS[0]["beats"])
    title_amharic = script.get("amharic_title", "ወደ ሕይወት የሚመጡ ሰዎች")
    accent_rgba = ACCENT_MAP.get(script.get("accent_color", "gold"), COLOR_ETHIOPIAN_GOLD)

    voice_wav, beat_timings, total_dur = await synthesize_calm_emotional_beats(
        beats=beats,
        out_voice_wav="calm_narration.wav",
        recorded_audio_path=recorded_path,
        use_tts_fallback=use_tts_fallback,
    )
    bgm_wav = generate_classical_background_music(total_dur, beat_timings, out_wav="classical_bgm.wav")

    manifest_path = os.path.join(BASE_DIR, "manifest.json")
    save_beat_manifest(
        out_path=manifest_path,
        title_amharic=title_amharic,
        beat_timings=beat_timings,
        voice_wav_path=voice_wav,
        bgm_wav_path=bgm_wav,
    )

    out_mp4 = os.path.join(BASE_DIR, out_name)
    render_anchored_clip(
        beat_timings=beat_timings,
        title_amharic=title_amharic,
        voice_wav_path=voice_wav,
        bgm_wav_path=bgm_wav,
        out_mp4=out_mp4,
        accent_rgba=accent_rgba,
        max_duration=test_seconds,
    )

    if test_seconds is None:
        save_history(history, tag or script.get("topic_id", "reel"))

    print(f"Rendered anchored reel: {out_mp4}")
    print(f"Saved beat manifest: {manifest_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate anchored Amharic Reel for የሕይወት መስመር")
    parser.add_argument("--test-seconds", type=float, default=None, help="Render a short preview clip (e.g. 15)")
    parser.add_argument("--tts-fallback", action="store_true", help="Use edge-tts if no recorded voiceover is found")
    parser.add_argument("--out", type=str, default="yehiwot_mesmer_reel.mp4", help="Output MP4 filename")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(
        run_pipeline(
            test_seconds=args.test_seconds,
            use_tts_fallback=args.tts_fallback,
            out_name=args.out,
        )
    )