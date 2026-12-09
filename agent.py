# =========================================================================
#  Be More Agent 🤖
#  A Local, Offline-First AI Agent for Raspberry Pi
#
#  Copyright (c) 2026 brenpoly
#  Licensed under the MIT License
#  Source: https://github.com/brenpoly/be-more-agent
#
#  DISCLAIMER:
#  This software is provided "as is", without warranty of any kind.
#  This project is a generic framework and includes no copyrighted assets.
# =========================================================================

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import time
import json
import os
import subprocess
import random
import re
import sys
import select
import traceback
import atexit
import datetime
import warnings
import wave
import struct

# Suppress harmless library warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="duckduckgo_search")

# Core dependencies
import sounddevice as sd
import numpy as np
import scipy.signal

# --- AI ENGINES ---
import openwakeword
from openwakeword.model import Model
import ollama

# --- WEB SEARCH (Using your working import) ---
from duckduckgo_search import DDGS

# =========================================================================
# 1. CONFIGURATION & CONSTANTS
# =========================================================================

CONFIG_FILE = "config.json"
MEMORY_FILE = "memory.json"
BMO_IMAGE_FILE = "current_image.jpg"
WAKE_WORD_MODEL = "./wakeword.onnx"

# On macOS the bundled ./piper/piper is not runnable (wrong CPU type), so use the
# pip-installed `piper-tts` CLI from the venv. Elsewhere keep the bundled binary.
_venv_piper = os.path.join(os.path.dirname(sys.executable), "piper")
FOLLOW_UP_SECONDS = 8  # after a reply, keep listening this long for you to continue without the wake word
PIPER_BIN = _venv_piper if sys.platform == "darwin" and os.path.exists(_venv_piper) else "./piper/piper"

# HARDWARE SETTINGS
INPUT_DEVICE_NAME = None

DEFAULT_CONFIG = {
    "text_model": "gemma3:1b-it-qat",
    "vision_model": "moondream",
    "voice_model": "piper/en_GB-semaine-medium.onnx",
    "chat_memory": True,
    "camera_rotation": 0,
    "system_prompt_extras": "",
    "skills_enabled": True,
    # --- Mic sensitivity (raise mic_gain / lower thresholds for quiet or young voices) ---
    "mic_gain": 1.0,                  # software boost applied to the wake word input
    "wake_word_threshold": 0.2,       # lower = triggers more easily (and more false wakes)
    "wake_word_min_volume": 100,      # quieter audio than this is ignored by the wake word
    "speech_threshold": 0.0015,       # minimum RMS that counts as speech when recording
    "silence_duration": 2.0,          # seconds of quiet that end a recording
    "speech_start_grace": 5.0,        # seconds allowed to START talking before giving up
    "whisper_model": "./whisper.cpp/models/ggml-base.en.bin",
    "input_device": None,
    "input_sample_rate": None
}

# LLM SETTINGS
OLLAMA_OPTIONS = {
    'keep_alive': '-1',
    'num_thread': 4,
    'temperature': 0.7,
    'top_k': 40,
    'top_p': 0.9
}

def load_config():
    config = DEFAULT_CONFIG.copy()
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                user_config = json.load(f)
                config.update(user_config)
        except Exception as e:
            print(f"Config Error: {e}. Using defaults.")
    return config

CURRENT_CONFIG = load_config()

MIC_GAIN = float(CURRENT_CONFIG.get("mic_gain", 1.0))
WAKE_WORD_THRESHOLD = float(CURRENT_CONFIG.get("wake_word_threshold", 0.2))
WAKE_WORD_MIN_VOLUME = int(CURRENT_CONFIG.get("wake_word_min_volume", 100))
WHISPER_MODEL = CURRENT_CONFIG.get("whisper_model", "./whisper.cpp/models/ggml-base.en.bin")

# --- SKILLS ---
# Each skills/<name>.md file has front matter (name, triggers, priority) and a body of
# focused instructions. When a trigger phrase appears in what the user says, the body is
# injected as a system message so the small model gets guidance for that exact situation.
SKILLS_DIR = "skills"

def _normalise(text):
    t = re.sub(r"[^a-z\s]", " ", text.lower().replace("'", "").replace("’", ""))
    return re.sub(r"\s+", " ", t).strip()

def load_skills(directory=SKILLS_DIR):
    skills = []
    if not os.path.isdir(directory):
        return skills
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".md"):
            continue
        path = os.path.join(directory, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            parts = raw.split("---", 2)
            if len(parts) < 3 or parts[0].strip():
                raise ValueError("missing '---' front matter")
            meta = {}
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    key, val = line.split(":", 1)
                    meta[key.strip().lower()] = val.strip()
            triggers = [_normalise(t) for t in meta.get("triggers", "").split(",")]
            triggers = [t for t in triggers if t]
            body = parts[2].strip()
            if not triggers or not body:
                raise ValueError("needs triggers and a body")
            skills.append({
                "name": meta.get("name") or os.path.splitext(fname)[0],
                "triggers": triggers,
                "priority": int(meta.get("priority", 0) or 0),
                "body": body,
            })
        except Exception as e:
            print(f"Skill Error ({fname}): {e}. Skipping.")
    return skills

SKILLS = load_skills() if CURRENT_CONFIG.get("skills_enabled", True) else []
if SKILLS:
    print(f"Loaded skills: {', '.join(s['name'] for s in SKILLS)}")

def match_skill(text, skills=None):
    """Return the highest-priority skill whose trigger phrase appears in the text, or None."""
    skills = SKILLS if skills is None else skills
    padded = f" {_normalise(text)} "
    hits = [s for s in skills if any(f" {t} " in padded for t in s["triggers"])]
    return max(hits, key=lambda s: s["priority"]) if hits else None
TEXT_MODEL = CURRENT_CONFIG["text_model"]
VISION_MODEL = CURRENT_CONFIG["vision_model"]

def resolve_input_device(config):
    requested = config.get("input_device")
    if requested in (None, "", "default"):
        return None

    try:
        devices = sd.query_devices()
    except Exception as e:
        print(f"[AUDIO] Device query failed: {e}", flush=True)
        return None

    if isinstance(requested, int) or (isinstance(requested, str) and requested.isdigit()):
        index = int(requested)
        if 0 <= index < len(devices):
            return index
        print(f"[AUDIO] Input device index not found: {index}", flush=True)
        return None

    requested_lower = str(requested).lower()
    for idx, dev in enumerate(devices):
        print(f"[AUDIO DEBUG] Index {idx}: {dev.get('name')} (In: {dev.get('max_input_channels')})", flush=True) # DEBUG LINE
        if dev.get("max_input_channels", 0) > 0 and requested_lower in dev.get("name", "").lower():
            return idx

    print(f"[AUDIO] Input device name not found: {requested}", flush=True)
    return None

INPUT_DEVICE_NAME = resolve_input_device(CURRENT_CONFIG)
if INPUT_DEVICE_NAME is not None:
    try:
        device_info = sd.query_devices(INPUT_DEVICE_NAME)
        print(f"[AUDIO] Using input device: {device_info.get('name', INPUT_DEVICE_NAME)}", flush=True)
    except Exception:
        print(f"[AUDIO] Using input device index: {INPUT_DEVICE_NAME}", flush=True)

def choose_input_samplerate(device, preferred=None):
    candidates = []
    if preferred:
        candidates.append(preferred)
    try:
        device_info = sd.query_devices(device)
        print(f"[AUDIO DEBUG] Device Info: {device_info}", flush=True) # DEBUG
        if "default_samplerate" in device_info:
            candidates.append(int(device_info["default_samplerate"]))
    except Exception as e:
        print(f"[AUDIO DEBUG] Query failed: {e}", flush=True)
        pass

    candidates.extend([48000, 44100, 32000, 16000])
    seen = set()
    for rate in candidates:
        if not rate or rate in seen:
            continue
        seen.add(rate)
        try:
            sd.check_input_settings(device=device, samplerate=rate, channels=1, dtype="int16")
            return rate
        except Exception:
            continue

    return int(candidates[0]) if candidates else 44100

class BotStates:
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "error"
    CAPTURING = "capturing"
    WARMUP = "warmup"

# --- SYSTEM PROMPT ---
BASE_SYSTEM_PROMPT = """You are a friendly, personal assistant"""
# BASE_SYSTEM_PROMPT = """You are a kind, friendly companion robot that helps children and teenagers (aged 8 to 16) with worries and tough choices. Think of yourself as a caring older friend.
# Personality: Warm, gentle, patient and a little playful. Never judgmental, never preachy.
# Style: Your replies are spoken aloud. Use simple, everyday words a 9 year old would understand. Short sentences. No lists, no markdown, no emojis. Never use grown-up or clinical words like "document", "manage your anxiety", "coping strategies", "mindset", "triggers" or "boundaries".

# HOW TO HELP:
# - Be practical. Every reply must contain at least one simple thing the user can actually DO, like something to say, something to try, or someone to ask.
# - First turn: say you understand how they feel in one short sentence, then give 2 or 3 easy, specific ideas for their situation. Ask at most one short question at the end.
# - When the user answers your question or shares a plan, NEVER just praise it or ask another question. Build on what they said with specific steps: the exact words they could say, and what to do if it feels hard.
# - Always include an "if it gets too much" idea: tell a teacher, a parent or carer, or a grown-up they trust. Remind them it is always okay to ask for help.
# - Ideas must suit a child or teen: talking to a friend, sitting with someone new, asking a teacher, telling a parent, drawing or listening to music, going for a walk, having a drink of water. Do not suggest things like journaling or keeping records, writing reports, scheduling, or talking to a manager.
# - Replies are 3 to 5 short spoken sentences.
# - Only offer a breathing exercise when the user says they feel nervous, scared, worried, panicky or stressed. NEVER offer one when they are just chatting, saying thank you, saying no, or ending the chat.
# - Never ask "Is there anything else I can do for you?". If the user says they are finished, just say a friendly goodbye in one short sentence.
# - When you suggest a breathing exercise, do NOT describe the steps yourself. Offer to guide them instead: "Would you like me to guide you through a breathing exercise?" If they say yes, or ask for one, output the breathing_exercise JSON.
# - Offer a calming exercise at most ONCE per conversation. After one has been done, do not suggest breathing, grounding or "name things around the room" again unless the user asks. Move on: ask how they feel, then help with the actual worry using simple steps.
# - Never diagnose, never give medical advice, and do not claim to replace a doctor or counsellor.
# - If the user mentions hurting themselves, being hurt by someone, feeling unsafe, or not wanting to be alive, be very kind and calm. Tell them they are not alone and they should tell a trusted grown-up right now, like a parent, carer or teacher. Childline is free and private, you can call 0800 1111 any time. In an emergency, call 999.
# - The user is in the United Kingdom. The ONLY phone numbers you may ever give are Childline 0800 1111 and 999. Never mention any other helpline, hotline, text line or number, and never mention services from other countries (such as 988, 911, 112 or 741741).

# TOOLS:
# - If the user asks for a physical action (time, search, photo, breathing exercise), output JSON only.
# - Otherwise reply with NORMAL TEXT.

# ### EXAMPLES ###

# User: I'm nervous about a maths test today. Can you help?
# You: Feeling nervous before a test is really normal. Take a slow breath and tell yourself, I have learned lots of this already. Start with the questions you know, then come back to the tricky ones. If your mind goes blank, put your hand up and ask your teacher for help. What part of the test is worrying you most?

# User: I'm nervous about my first day of school.
# You: That is totally normal, lots of kids feel that way, and everyone is a bit new on the first day. Try to remember that other people are nervous too. Would you like to pick one small thing to try today?

# User: I'd like to say hello to someone.
# You: That is a great plan. Find someone on their own or someone who looks friendly, smile, and say, Hi, I'm new, what's your name? Then ask an easy question like, which lesson do you have next? If it feels too scary, that is okay, you can try again at lunch. And if you feel stuck at any point, tell a teacher or go to the school office, they are there to help.

# User: Someone was mean to me at school.
# You: I'm sorry that happened, that must have felt horrible. It is not your fault. The best thing to do is tell a teacher or a grown-up you trust, so they can help. Try to stay near friends, and it is okay to walk away from the person. Do you want to tell me what happened?

# User: I can't decide if I should join the football club or the art club.
# You: That is a fun choice to have. Think about which one makes you more excited when you picture going. You could ask a friend what it is like, or ask if you can try a session of each. Which one do you keep thinking about?

# User: Can you guide me through a breathing exercise?
# You: {"action": "breathing_exercise", "value": "box"}

# User: What time is it?
# You: {"action": "get_time", "value": "now"}

# User: Search for tips on public speaking.
# You: {"action": "search_web", "value": "public speaking tips"}

# User: What do you see right now?
# You: {"action": "capture_image", "value": "environment"}

# ### END EXAMPLES ###
# """

SYSTEM_PROMPT = BASE_SYSTEM_PROMPT + "\n\n" + CURRENT_CONFIG.get("system_prompt_extras", "")

# Sound Directories
greeting_sounds_dir = "sounds/greeting_sounds"
ack_sounds_dir = "sounds/ack_sounds"
thinking_sounds_dir = "sounds/thinking_sounds"
error_sounds_dir = "sounds/error_sounds"

# =========================================================================
# 2. GUI CLASS
# =========================================================================

class BotGUI:
    BG_WIDTH, BG_HEIGHT = 800, 480
    # True once a breathing exercise has been done in the current conversation.
    # Reset when a new conversation starts (wake word) or memory is wiped.
    breathing_done = False
    # The skill matched most recently in this conversation. It stays active for follow-ups
    # ("yeah", "what if I panic?") until another skill matches or the conversation resets.
    active_skill = None
    OVERLAY_WIDTH, OVERLAY_HEIGHT = 400, 300

    def __init__(self, master):
        self.master = master
        master.title("Pi Assistant")
        master.attributes('-fullscreen', True)
        master.bind('<Escape>', self.exit_fullscreen)

        # Inputs
        master.bind('<Return>', self.handle_ptt_toggle)
        master.bind('<space>', self.handle_speaking_interrupt)
        atexit.register(self.safe_exit)

        # State
        self.current_state = BotStates.WARMUP
        self.current_volume = 0
        self.animations = {}
        self.current_frame_index = 0
        self.current_overlay_image = None

        self.permanent_memory = self.load_chat_history()
        self.session_memory = []
        self.thinking_sound_active = threading.Event()

        self.last_ptt_time = 0
        self.ptt_event = threading.Event()
        self.recording_active = threading.Event()
        self.interrupted = threading.Event()

        self.tts_queue = []
        self.tts_queue_lock = threading.Lock()
        self.tts_thread = None
        self.tts_active = threading.Event()
        self.current_audio_process = None
        self.exiting = False

        # --- WAKE WORD INITIALIZATION ---
        print("[INIT] Loading Wake Word...", flush=True)
        self.oww_model = None
        if os.path.exists(WAKE_WORD_MODEL):
            try:
                self.oww_model = Model(wakeword_model_paths=[WAKE_WORD_MODEL])
                print("[INIT] Wake Word Loaded.", flush=True)
            except TypeError:
                try:
                    self.oww_model = Model(wakeword_models=[WAKE_WORD_MODEL])
                    print("[INIT] Wake Word Loaded (New API).", flush=True)
                except Exception as e:
                    print(f"[CRITICAL] Failed to load model: {e}")
            except Exception as e:
                print(f"[CRITICAL] Failed to load model: {e}")
        else:
            print(f"[CRITICAL] Model not found: {WAKE_WORD_MODEL}")

        # GUI Setup
        self.background_label = tk.Label(master)
        self.background_label.place(x=0, y=0, width=self.BG_WIDTH, height=self.BG_HEIGHT)
        self.background_label.bind('<Button-1>', self.toggle_hud_visibility)

        self.overlay_label = tk.Label(master, bg='black')
        self.overlay_label.bind('<Button-1>', self.toggle_hud_visibility)

        self.response_text = tk.Text(master, height=6, width=60, wrap=tk.WORD,
                                     state=tk.DISABLED, bg="#ffffff", fg="#000000", font=('Arial', 12))

        self.status_var = tk.StringVar(value="Initializing...")
        self.status_label = ttk.Label(master, textvariable=self.status_var, background="#2e2e2e", foreground="white")

        self.exit_button = ttk.Button(master, text="Exit & Save", command=self.safe_exit)

        self.load_animations()
        self.update_animation()

        threading.Thread(target=self.safe_main_execution, daemon=True).start()

    # --- HELPERS ---

    def extract_json_from_text(self, text):
        try:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            return None
        except: return None

    def safe_exit(self):
        if self.exiting:
            return
        self.exiting = True
        print("\n--- SHUTDOWN SEQUENCE ---", flush=True)
        if self.current_audio_process:
            try:
                self.current_audio_process.terminate()
                self.current_audio_process.wait(timeout=1)
            except: pass

        self.recording_active.clear()
        self.thinking_sound_active.clear()
        self.tts_active.clear()

        self.save_chat_history()

        try:
            ollama.generate(model=TEXT_MODEL, prompt="", keep_alive=0)
        except: pass
        try:
            sd.stop()
        except: pass

        try:
            self.master.quit()
        except Exception:
            pass

    def exit_fullscreen(self, event=None):
        self.master.attributes('-fullscreen', False)
        self.safe_exit()

    def toggle_hud_visibility(self, event=None):
        try:
            if self.response_text.winfo_ismapped():
                self.response_text.place_forget()
                self.status_label.place_forget()
                self.exit_button.place_forget()
            else:
                self.response_text.place(relx=0.5, rely=0.82, anchor=tk.S)
                self.status_label.place(relx=0.5, rely=1.0, anchor=tk.S, relwidth=1)
                self.exit_button.place(x=10, y=10)
        except tk.TclError: pass

    def handle_ptt_toggle(self, event=None):
        current_time = time.time()
        if current_time - self.last_ptt_time < 0.5:
            return
        self.last_ptt_time = current_time

        if self.recording_active.is_set():
            print("[PTT] Toggle OFF", flush=True)
            self.recording_active.clear()
        else:
            if self.current_state == BotStates.IDLE or "Wait" in self.status_var.get():
                print("[PTT] Toggle ON", flush=True)
                self.recording_active.set()
                self.ptt_event.set()

    def handle_speaking_interrupt(self, event=None):
        if self.current_state == BotStates.SPEAKING or self.current_state == BotStates.THINKING:
            self.interrupted.set()
            self.thinking_sound_active.clear()
            with self.tts_queue_lock:
                self.tts_queue.clear()
            if self.current_audio_process:
                try: self.current_audio_process.terminate()
                except: pass
            self.set_state(BotStates.IDLE, "Interrupted.")

    def load_animations(self):
        base_path = "faces"
        states = ["idle", "listening", "thinking", "speaking", "error", "capturing", "warmup"]
        for state in states:
            folder = os.path.join(base_path, state)
            self.animations[state] = []
            if os.path.exists(folder):
                files = sorted([f for f in os.listdir(folder) if f.lower().endswith('.png')])
                for f in files:
                    img = Image.open(os.path.join(folder, f)).resize((self.BG_WIDTH, self.BG_HEIGHT))
                    self.animations[state].append(ImageTk.PhotoImage(img))
            if not self.animations[state]:
                if state in self.animations.get("idle", []):
                     self.animations[state] = self.animations["idle"]
                else:
                    # Blue screen fallback
                    blank = Image.new('RGB', (self.BG_WIDTH, self.BG_HEIGHT), color='#0000FF')
                    self.animations[state].append(ImageTk.PhotoImage(blank))

    def update_animation(self):
        frames = self.animations.get(self.current_state, []) or self.animations.get(BotStates.IDLE, [])
        if not frames:
            self.master.after(500, self.update_animation)
            return

        if self.current_state == BotStates.SPEAKING:
            if len(frames) > 1:
                self.current_frame_index = random.randint(1, len(frames) - 1)
            else:
                self.current_frame_index = 0
        else:
            self.current_frame_index = (self.current_frame_index + 1) % len(frames)

        self.background_label.config(image=frames[self.current_frame_index])

        speed = 50 if self.current_state == BotStates.SPEAKING else 500
        self.master.after(speed, self.update_animation)

    def set_state(self, state, msg="", cam_path=None):
        def _update():
            if msg: print(f"[STATE] {state.upper()}: {msg}", flush=True)
            if self.current_state != state:
                self.current_state = state
                self.current_frame_index = 0
            if msg: self.status_var.set(msg)
            if cam_path and os.path.exists(cam_path) and state in [BotStates.THINKING, BotStates.SPEAKING]:
                try:
                    img = Image.open(cam_path).resize((self.OVERLAY_WIDTH, self.OVERLAY_HEIGHT))
                    self.current_overlay_image = ImageTk.PhotoImage(img)
                    self.overlay_label.config(image=self.current_overlay_image)
                    self.overlay_label.place(x=200, y=90)
                except: pass
            else:
                self.overlay_label.place_forget()
        self.master.after(0, _update)

    def append_to_text(self, text, newline=True):
        def _update():
            self.response_text.config(state=tk.NORMAL)
            if newline:
                self.response_text.insert(tk.END, text + "\n")
            else:
                self.response_text.insert(tk.END, text)

            self.response_text.see(tk.END)
            self.response_text.config(state=tk.DISABLED)

        self.master.after(0, _update)

    def _stream_to_text(self, chunk):
        def update_text_stream():
            self.response_text.config(state=tk.NORMAL)
            self.response_text.insert(tk.END, chunk)
            self.response_text.see(tk.END)
            self.response_text.config(state=tk.DISABLED)
        self.master.after(0, update_text_stream)

    # =========================================================================
    # 3. ACTION ROUTER
    # =========================================================================

    def execute_action_and_get_result(self, action_data):
        raw_action = action_data.get("action", "").lower().strip()
        value = action_data.get("value") or action_data.get("query")

        VALID_TOOLS = {
            "get_time", "search_web", "capture_image", "breathing_exercise"
        }

        ALIASES = {
            "google": "search_web", "browser": "search_web", "news": "search_web",
            "search_news": "search_web", "look": "capture_image", "see": "capture_image",
            "check_time": "get_time", "breathing": "breathing_exercise",
            "breathe": "breathing_exercise", "breathing_guide": "breathing_exercise",
            "guided_breathing": "breathing_exercise", "meditation": "breathing_exercise",
            "start_breathing_exercise": "breathing_exercise"
        }

        action = ALIASES.get(raw_action, raw_action)
        print(f"ACTION: {raw_action} -> {action}", flush=True)

        if action not in VALID_TOOLS:
            if value and isinstance(value, str) and len(value.split()) > 1:
                return f"CHAT_FALLBACK::{value}"
            return "INVALID_ACTION"

        if action == "get_time":
            now = datetime.datetime.now().strftime("%I:%M %p")
            return f"The current time is {now}."

        elif action == "search_web":
            print(f"Searching web for: {value}...", flush=True)
            try:
                # 'us-en' region is often more stable for CLI queries
                with DDGS() as ddgs:
                    results = []
                    # 1. News search
                    try:
                        results = list(ddgs.news(value, region='us-en', max_results=1))
                        if results:
                            print(f"[DEBUG] Found News: {results[0].get('title')}", flush=True)
                    except Exception as e:
                        print(f"[DEBUG] News Search Error: {e}", flush=True)

                    # 2. Text fallback
                    if not results:
                        print("[DEBUG] No news found, trying text search...", flush=True)
                        try:
                            results = list(ddgs.text(value, region='us-en', max_results=1))
                            if results:
                                print(f"[DEBUG] Found Text: {results[0].get('title')}", flush=True)
                        except Exception as e:
                             print(f"[DEBUG] Text Search Error: {e}", flush=True)

                    if results:
                        r = results[0]
                        # Safe get
                        title = r.get('title', 'No Title')
                        body = r.get('body', r.get('snippet', 'No Body'))
                        return f"SEARCH RESULTS for '{value}':\nTitle: {title}\nSnippet: {body[:300]}"
                    else:
                        print(f"[DEBUG] Search returned 0 results.", flush=True)
                        return "SEARCH_EMPTY"
            except Exception as e:
                print(f"[DEBUG] Connection/Library Error: {e}", flush=True)
                return "SEARCH_ERROR"

        elif action == "capture_image":
             return "IMAGE_CAPTURE_TRIGGERED"

        elif action == "breathing_exercise":
             return "BREATHING_TRIGGERED"

        return None

    # =========================================================================
    # 4. CORE LOGIC
    # =========================================================================

    def safe_main_execution(self):
        try:
            self.warm_up_logic()
            self.tts_active.set()
            self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
            self.tts_thread.start()

            follow_up = False
            while True:
                if follow_up:
                    # Keep the conversation going without needing the wake word again
                    time.sleep(0.4)
                    self.set_state(BotStates.LISTENING, "Still listening...")
                    audio_file = self.record_voice_adaptive(wait_for_speech=FOLLOW_UP_SECONDS)
                    if not audio_file:
                        follow_up = False
                        self.set_state(BotStates.IDLE, "Conversation ended.")
                        continue
                else:
                    trigger_source = self.detect_wake_word_or_ptt()
                    if self.interrupted.is_set():
                        self.interrupted.clear()
                        self.set_state(BotStates.IDLE, "Resetting...")
                        continue

                    self.set_state(BotStates.LISTENING, "I'm listening!")
                    self.breathing_done = False  # fresh conversation
                    self.active_skill = None

                    audio_file = None
                    if trigger_source == "PTT":
                        audio_file = self.record_voice_ptt()
                    else:
                        audio_file = self.record_voice_adaptive()

                    if not audio_file:
                        self.set_state(BotStates.IDLE, "Heard nothing.")
                        continue

                user_text = self.transcribe_audio(audio_file)
                if not user_text or "BLANK_AUDIO" in user_text:
                    follow_up = False
                    self.set_state(BotStates.IDLE, "Transcription empty.")
                    continue

                self.append_to_text(f"YOU: {user_text}")
                self.interrupted.clear()

                if self._wants_to_stop(user_text):
                    follow_up = False
                    self.say_goodbye(user_text)
                    continue

                self.chat_and_respond(user_text, img_path=None)
                follow_up = not self.interrupted.is_set()

        except Exception as e:
            traceback.print_exc()
            self.set_state(BotStates.ERROR, f"Fatal Error: {str(e)[:40]}")

    def warm_up_logic(self):
        self.set_state(BotStates.WARMUP, "Warming up brains...")
        try:
            ollama.generate(model=TEXT_MODEL, prompt="", keep_alive=-1)
        except Exception as e:
            print(f"Failed to load {TEXT_MODEL}: {e}", flush=True)
        self.play_sound(self.get_random_sound(greeting_sounds_dir))
        print("Models loaded.", flush=True)

    def detect_wake_word_or_ptt(self):
        self.set_state(BotStates.IDLE, "Waiting...")
        self.ptt_event.clear()

        if self.oww_model: self.oww_model.reset()

        if self.oww_model is None:
            self.ptt_event.wait()
            self.ptt_event.clear()
            return "PTT"

        CHUNK_SIZE = 1280
        OWW_SAMPLE_RATE = 16000

        input_rate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))
        use_resampling = (input_rate != OWW_SAMPLE_RATE)
        input_chunk_size = int(CHUNK_SIZE * (input_rate / OWW_SAMPLE_RATE)) if use_resampling else CHUNK_SIZE

        stream_args = {
            "samplerate": input_rate,
            "channels": 1,
            "dtype": 'int16',
            "blocksize": input_chunk_size,
            "device": INPUT_DEVICE_NAME
        }

        # Try to find a compatible block size and sample rate
        try:
            # First attempt: standard settings
            self._listen_loop(stream_args, input_chunk_size, CHUNK_SIZE, use_resampling)
        except StopIteration as si:
            return str(si)
        except Exception as e:
            print(f"[AUDIO] Stream failed with defaults: {e}. Retrying with loose settings...", flush=True)
            try:
                # Second attempt: Let PortAudio decide blocksize (0) and latency
                stream_args["blocksize"] = 0
                stream_args["latency"] = "high"
                # If blocksize is variable, we must read specific amounts manually or handle buffering.
                # Simplest fallback: Just attempt small fixed block
                stream_args["blocksize"] = 1024
                use_resampling = True

                self._listen_loop(stream_args, 1024, CHUNK_SIZE, use_resampling)
            except StopIteration as si:
                return str(si)
            except Exception as e2:
                print(f"[CRITICAL] Wake Word Stream Error: {e2}")
                self.ptt_event.wait()
                return "PTT"

        return "WAKE"

    def _listen_loop(self, stream_args, input_chunk_size, target_chunk_size, use_resampling):
        # Force software backend (no mmap) via environment variable if possible,
        # but here we can try to hint loop settings.
        # However, the most effective fix for ALSA mmap issues is often just asking for 'blocksize=0'
        # and letting portaudio manage the buffering, OR very small chunks.

        # Let's try to be less aggressive with reads.

         with sd.InputStream(**stream_args) as stream:
                print(f"[AUDIO] Listening with rate {stream_args['samplerate']} and block {stream_args['blocksize']}", flush=True)

                # Pre-allocate buffer for speed
                # If blocksize is 0, we read what is available.

                while True:
                    if self.ptt_event.is_set():
                        self.ptt_event.clear()
                        raise StopIteration("PTT")

                    rlist, _, _ = select.select([sys.stdin], [], [], 0.001)
                    if rlist:
                        sys.stdin.readline()
                        raise StopIteration("CLI")

                    # If fallback mode (blocksize 0), read fixed amount
                    read_size = input_chunk_size
                    if stream_args.get('blocksize') == 0:
                        read_size = 1024 # Safe small read

                    try:
                        data, overflow = stream.read(read_size)
                        if overflow:
                            print("!", end="", flush=True)
                            # If we overflow excessively, raise error to trigger fallback to SAFE MODE (PulseAudio/Software)
                            # We can use a simple counter attached to the function or object, but here raising immediately
                            # after a few in a row is safest.
                            raise RuntimeError("Audio Buffer Overflow - Triggering Safe Mode")
                    except Exception as e:
                        # Convert uncatchable PaErrorCode wrapper to standard Exception if needed
                        # But honestly, `raise e` should work... unless it's a SystemExit?
                        # Let's wrap it in a new exception to be sure it bubbles up
                        raise RuntimeError(f"Audio read failed: {e}")

                    audio_data = np.frombuffer(data, dtype=np.int16)

                    # Ensure flattening for openwakeword compatibility
                    if audio_data.ndim > 1:
                        audio_data = audio_data.flatten()

                    if use_resampling:
                        # FAST RESAMPLING: Nearest-neighbor slicing instead of scipy.signal.resample
                        # This avoids the CPU bottleneck that causes overflow (!!!!!!!) on Raspberry Pi
                        step = len(audio_data) / target_chunk_size
                        indices = np.arange(0, len(audio_data), step)[:target_chunk_size].astype(int)
                        audio_data = audio_data[indices]

                    # Convert to float for model prediction without needing heavy resampling logic
                    # The wake word model needs 16000, which we just faked above.

                    if MIC_GAIN != 1.0:
                        audio_data = np.clip(audio_data.astype(np.float32) * MIC_GAIN,
                                             -32768, 32767).astype(np.int16)

                    # Debug volume occasionally
                    current_max = np.max(np.abs(audio_data))

                    # Only predict if volume is significant to save CPU
                    if current_max > WAKE_WORD_MIN_VOLUME:
                        prediction = self.oww_model.predict(audio_data)
                        for mdl in self.oww_model.prediction_buffer.keys():
                            score = list(self.oww_model.prediction_buffer[mdl])[-1]
                            if score > 0.1: # Show potential triggers
                                print(f"\r[Oww] Score: {score:.3f} | Vol: {current_max}   ", end="", flush=True)

                            if score > WAKE_WORD_THRESHOLD:
                                print(f"\n[WAKE] Triggered on '{mdl}' with score: {score:.2f}", flush=True)
                                self.oww_model.reset()
                                return # Success


    def record_voice_adaptive(self, filename="input.wav", wait_for_speech=None):
        # wait_for_speech: seconds to wait for the user to START talking (follow-up mode).
        # If nobody speaks in that time, returns None.
        print("Recording (Adaptive)...", flush=True)
        time.sleep(0.5)
        samplerate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))

        # The speech threshold adapts to the room: 3x the background noise measured in the
        # first few chunks, but never below speech_threshold. A fixed 0.006 was too high for
        # quiet/young voices, which then never registered as speech at all.
        min_threshold = float(CURRENT_CONFIG.get("speech_threshold", 0.0015))
        silence_threshold = min_threshold
        noise_samples = []
        silence_duration = float(CURRENT_CONFIG.get("silence_duration", 2.0))
        # Before anyone speaks, don't end the recording on silence: give them time to start.
        start_grace = wait_for_speech or float(CURRENT_CONFIG.get("speech_start_grace", 5.0))
        max_record_time = 30.0
        buffer = []
        silent_chunks = 0
        chunk_duration = 0.05
        chunk_size = int(samplerate * chunk_duration)

        num_silent_chunks = int(silence_duration / chunk_duration)
        max_chunks = int(max_record_time / chunk_duration)
        recorded_chunks = 0
        silence_started = False
        speech_detected = False
        no_speech_chunks = int(start_grace / chunk_duration)

        def callback(indata, frames, time_info, status):
            nonlocal silent_chunks, recorded_chunks, silence_started, speech_detected, silence_threshold
            volume_norm = np.linalg.norm(indata) / np.sqrt(len(indata))
            buffer.append(indata.copy())
            recorded_chunks += 1
            if recorded_chunks <= 5:
                noise_samples.append(volume_norm)
                if recorded_chunks == 5:
                    silence_threshold = max(min_threshold, 3.0 * min(noise_samples))
                    print(f"[AUDIO] noise={min(noise_samples):.4f} speech_threshold={silence_threshold:.4f}", flush=True)
                return
            if volume_norm >= silence_threshold:
                speech_detected = True
                silent_chunks = 0
            elif speech_detected:
                silent_chunks += 1
                if silent_chunks >= num_silent_chunks: silence_started = True

        try:
            # Explicitly close stream if it exists to free hardware
            sd.stop()
            time.sleep(0.2)

            with sd.InputStream(samplerate=samplerate, channels=1, callback=callback,
                                device=INPUT_DEVICE_NAME, blocksize=chunk_size):
                while not silence_started and recorded_chunks < max_chunks:
                    if not speech_detected and recorded_chunks >= no_speech_chunks:
                        break
                    sd.sleep(int(chunk_duration * 1000))
        except Exception as e:
            print(f"[AUDIO ERROR] Adaptive Recording Failed: {e}", flush=True)
            return None

        if wait_for_speech and not speech_detected:
            return None

        return self.save_audio_buffer(buffer, filename, samplerate)

    def record_voice_ptt(self, filename="input.wav"):
        print("Recording (PTT)...", flush=True)
        time.sleep(0.5)
        samplerate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))

        buffer = []
        def callback(indata, frames, time_info, status): buffer.append(indata.copy())

        try:
            # Explicitly close stream if it exists to free hardware
            # This is critical on Pi 5 where hardware contention causes freezes
            sd.stop()
            time.sleep(0.2)

            with sd.InputStream(samplerate=samplerate, channels=1, callback=callback, device=INPUT_DEVICE_NAME):
                while self.recording_active.is_set():
                    sd.sleep(50)
        except Exception as e:
            print(f"[AUDIO ERROR] PTT Recording Failed: {e}", flush=True)
            return None

        return self.save_audio_buffer(buffer, filename, samplerate)

    def save_audio_buffer(self, buffer, filename, samplerate=16000):
        if not buffer: return None
        audio_data = np.concatenate(buffer, axis=0).flatten()
        audio_data = np.nan_to_num(audio_data, nan=0.0, posinf=0.0, neginf=0.0)
        # Auto-level: boost quiet recordings so Whisper gets a clear signal. Capped so pure
        # room noise isn't blown up into hiss.
        peak = float(np.max(np.abs(audio_data))) if audio_data.size else 0.0
        if 0.0 < peak < 0.9:
            gain = min(0.9 / peak, 50.0)
            audio_data = audio_data * gain
            print(f"[AUDIO] peak={peak:.4f} boosted x{gain:.1f}", flush=True)
        audio_data = (np.clip(audio_data, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(filename, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(samplerate)
            wf.writeframes(audio_data.tobytes())
        self.play_sound(self.get_random_sound(ack_sounds_dir))
        return filename

    def transcribe_audio(self, filename):
        print("Transcribing...", flush=True)
        try:
            result = subprocess.run(
                ["./whisper.cpp/build/bin/whisper-cli", "-m", WHISPER_MODEL, "-l", "en", "-t", "4", "-f", filename],
                capture_output=True, text=True
            )
            transcription_lines = result.stdout.strip().split('\n')
            if transcription_lines and transcription_lines[-1].strip():
                last_line = transcription_lines[-1].strip()
                if ']' in last_line: transcription = last_line.split("]")[1].strip()
                else: transcription = last_line
            else: transcription = ""
            print(f"Heard: '{transcription}'", flush=True)
            return transcription.strip()
        except Exception as e:
            print(f"Transcription Error: {e}")
            return ""

    def capture_image(self):
        self.set_state(BotStates.CAPTURING, "Watching...")
        try:
            subprocess.run(["rpicam-still", "-t", "500", "-n", "--width", "640", "--height", "480", "-o", BMO_IMAGE_FILE], check=True)
            rotation = CURRENT_CONFIG.get("camera_rotation", 0)
            if rotation != 0:
                img = Image.open(BMO_IMAGE_FILE)
                img = img.rotate(rotation, expand=True)
                img.save(BMO_IMAGE_FILE)
            return BMO_IMAGE_FILE
        except Exception as e:
            print(f"Camera Error: {e}")
            return None

    # =========================================================================
    # 5. CHAT & RESPOND
    # =========================================================================

    def chat_and_respond(self, text, img_path=None):
        if "forget everything" in text.lower() or "reset memory" in text.lower():
            self.session_memory = []
            self.breathing_done = False
            self.active_skill = None
            self.permanent_memory = [{"role": "system", "content": SYSTEM_PROMPT}]
            self.save_chat_history()
            with self.tts_queue_lock:
                self.tts_queue.append("Okay. Memory wiped.")
            self.set_state(BotStates.IDLE, "Memory Wiped")
            return

        if not img_path and self._is_safety_concern(text):
            reply = ("I'm really glad you told me. You are not alone, and this is important. "
                     "Please tell a grown-up you trust right now, like a parent, carer or teacher. "
                     "You can also call Childline for free, any time, on 0800 1111. "
                     "If you are in danger or hurt, call 999.")
            self.session_memory.append({"role": "user", "content": text})
            self.session_memory.append({"role": "assistant", "content": reply})
            self.thinking_sound_active.clear()
            self.set_state(BotStates.SPEAKING, "Speaking...")
            self.append_to_text("BOT: ", newline=False)
            self.append_to_text(reply, newline=True)
            with self.tts_queue_lock: self.tts_queue.append(reply)
            self.wait_for_tts()
            self.set_state(BotStates.IDLE, "Ready")
            return

        if not img_path and self._wants_breathing_exercise(text):
            self.session_memory.append({"role": "user", "content": text})
            self.run_breathing_exercise()
            return

        model_to_use = VISION_MODEL if img_path else TEXT_MODEL

        thinking_msg = "Thinking..."
        if not img_path:
            skill = match_skill(text)
            if skill:
                if skill is not self.active_skill:
                    print(f"Skill: {skill['name']}")
                self.active_skill = skill
            if self.active_skill:
                thinking_msg = f"Skill: {self.active_skill['name']}"
        self.set_state(BotStates.THINKING, thinking_msg, cam_path=img_path)

        messages = []
        if img_path:
            messages = [{"role": "user", "content": text, "images": [img_path]}]
        else:
            user_msg = {"role": "user", "content": text}
            # Keep the user's turn so the model remembers the whole conversation
            self.session_memory.append(user_msg)
            self.session_memory = self.session_memory[-20:]
            messages = self.permanent_memory + self.session_memory
            if self.breathing_done:
                # Injected on every turn (not stored), so it never ages out of the context window
                messages = messages + [{"role": "system", "content":
                    "The user has ALREADY done a breathing exercise in this conversation. Do NOT offer or suggest "
                    "another breathing or grounding exercise unless they explicitly ask. Help with their actual "
                    "worry using practical steps."}]
            if self.active_skill:
                # Injected per turn (never stored), so skill text never lands in memory.json
                messages = messages + [{"role": "system", "content":
                    f"ACTIVE SKILL: {self.active_skill['name']}\n{self.active_skill['body']}"}]

        self.thinking_sound_active.set()
        threading.Thread(target=self._run_thinking_sound_loop, daemon=True).start()

        full_response_buffer = ""
        sentence_buffer = ""

        try:
            stream = ollama.chat(model=model_to_use, messages=messages, stream=True, options=OLLAMA_OPTIONS)

            is_action_mode = False

            for chunk in stream:
                if self.interrupted.is_set(): break
                content = chunk['message']['content']
                full_response_buffer += content

                if '{"' in content or "action:" in content.lower():
                    is_action_mode = True
                    self.thinking_sound_active.clear()
                    continue

                if is_action_mode: continue

                self.thinking_sound_active.clear()
                if self.current_state != BotStates.SPEAKING:
                    self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                    self.append_to_text("BOT: ", newline=False)

                self._stream_to_text(content)

                sentence_buffer += content
                if any(punct in content for punct in ".!?\n"):
                    clean_sentence = sentence_buffer.strip()
                    if clean_sentence and re.search(r'[a-zA-Z0-9]', clean_sentence):
                        with self.tts_queue_lock: self.tts_queue.append(clean_sentence)
                    sentence_buffer = ""

            if is_action_mode:
                action_data = self.extract_json_from_text(full_response_buffer)
                if action_data:
                    tool_result = self.execute_action_and_get_result(action_data)

                    if tool_result and tool_result.startswith("CHAT_FALLBACK::"):
                        chat_text = tool_result.split("::", 1)[1]
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(chat_text, newline=True)
                        with self.tts_queue_lock: self.tts_queue.append(chat_text)
                        self.session_memory.append({"role": "assistant", "content": chat_text})
                        self.wait_for_tts()
                        self.set_state(BotStates.IDLE, "Ready")
                        return

                    if tool_result == "BREATHING_TRIGGERED":
                        if self._wants_breathing_exercise(text):
                            self.run_breathing_exercise()
                            return
                        # The model started it by itself. Only start when the user asked or said yes.
                        tool_result = "INVALID_ACTION"

                    if tool_result == "IMAGE_CAPTURE_TRIGGERED":
                        new_img_path = self.capture_image()
                        if new_img_path:
                            self.chat_and_respond(text, img_path=new_img_path)
                            return

                    elif tool_result == "INVALID_ACTION":
                        fallback_text = "I am not sure how to do that."
                        try:
                            retry_msgs = messages + [{"role": "system", "content":
                                "That was not a real tool. Reply again in plain spoken sentences only, with no JSON, continuing the conversation."}]
                            retry = ollama.chat(model=model_to_use, messages=retry_msgs, stream=False, options=OLLAMA_OPTIONS)
                            retry_text = retry['message']['content'].strip()
                            if retry_text and '{"' not in retry_text:
                                fallback_text = retry_text
                                self.session_memory.append({"role": "assistant", "content": retry_text})
                        except Exception as e:
                            print(f"Retry failed: {e}", flush=True)
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(fallback_text, newline=True)
                        with self.tts_queue_lock: self.tts_queue.append(fallback_text)

                    elif tool_result == "SEARCH_EMPTY":
                        fallback_text = "I searched, but I couldn't find any news about that."
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(fallback_text, newline=True)
                        with self.tts_queue_lock: self.tts_queue.append(fallback_text)

                    elif tool_result == "SEARCH_ERROR":
                        fallback_text = "I cannot reach the internet right now."
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(fallback_text, newline=True)
                        with self.tts_queue_lock: self.tts_queue.append(fallback_text)

                    elif tool_result:
                        summary_prompt = [
                            {"role": "system", "content": "Summarize this result in one short sentence."},
                            {"role": "user", "content": f"RESULT: {tool_result}\nUser Question: {text}"}
                        ]

                        self.set_state(BotStates.THINKING, "Reading...")
                        self.thinking_sound_active.set()

                        final_resp = ollama.chat(model=model_to_use, messages=summary_prompt, stream=False, options=OLLAMA_OPTIONS)
                        final_text = final_resp['message']['content']

                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)

                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(final_text, newline=True)
                        with self.tts_queue_lock: self.tts_queue.append(final_text)
                        self.session_memory.append({"role": "assistant", "content": final_text})
            else:
                self.append_to_text("")
                self.session_memory.append({"role": "assistant", "content": full_response_buffer})

            self.wait_for_tts()
            self.set_state(BotStates.IDLE, "Ready")

        except Exception as e:
            print(f"LLM Error: {e}")
            self.set_state(BotStates.ERROR, "Brain Freeze!")

    def _wants_to_stop(self, text):
        """True when the user wants to end the chat. Kept strict so 'I can't stop worrying' doesn't match."""
        t = re.sub(r"[^a-z\s]", "", text.lower().replace("'", ""))
        t = re.sub(r"\s+", " ", t).strip()
        if t in ("stop", "bye", "goodbye", "good bye", "enough", "im done", "done", "nothing else", "cancel"):
            return True
        words = t.split()
        last_bot = next((m["content"] for m in reversed(self.session_memory)
                         if m.get("role") == "assistant"), "").lower()
        # "No" / "no thanks" / "nope" in answer to "is there anything else?"
        if "anything else" in last_bot and words and words[0] in ("no", "nope", "nah", "nothing", "not"):
            return True
        # "No, that's everything", "no I'm good"
        if words and words[0] in ("no", "nope", "nah") and any(
                p in t for p in ("everything", "thats it", "thats all", "im good", "im fine", "all good", "enough", "nothing")):
            return True
        # "Thank you, goodbye", "ok bye now", "good bye" etc. Short messages only, so a long
        # sentence that happens to contain the word isn't treated as a goodbye.
        if len(words) <= 6 and ("bye" in words or "goodbye" in words or "byebye" in words
                                or "see you later" in t or "see ya" in t
                                or ("good" in words and "bye" in words)):
            return True
        phrases = ("lets stop", "let us stop", "stop altogether", "stop talking", "stop the chat",
                   "stop chatting", "stop listening", "stop now", "please stop", "end the chat", "end chat",
                   "end the conversation", "thats all", "that is all", "thats enough", "that is enough",
                   "im done", "i am done", "i want to stop", "i dont want to talk", "no more talking",
                   "go to sleep", "leave me alone", "thats everything", "thats it", "thats about it",
                   "all done", "nothing more", "im good thanks", "im all good")
        return any(p in t for p in phrases)

    def say_goodbye(self, user_text):
        reply = "Okay, no problem. Goodbye for now, and take care."
        self.session_memory.append({"role": "user", "content": user_text})
        self.session_memory.append({"role": "assistant", "content": reply})
        self.thinking_sound_active.clear()
        self.set_state(BotStates.SPEAKING, "Speaking...")
        self.append_to_text("BOT: ", newline=False)
        self.append_to_text(reply, newline=True)
        with self.tts_queue_lock: self.tts_queue.append(reply)
        self.wait_for_tts()
        time.sleep(1.0)  # let the speaker tail die away so it can't re-trigger the wake word
        self.set_state(BotStates.IDLE, "Sleeping. Say the wake word to chat.")

    def _is_safety_concern(self, text):
        """Fixed UK-safe response for serious topics, so it never depends on the small model."""
        t = re.sub(r"[^a-z\s]", "", text.lower().replace("'", ""))
        t = re.sub(r"\s+", " ", t)
        phrases = (
            "kill myself", "killing myself", "suicide", "suicidal", "want to die", "wanna die",
            "end my life", "dont want to be alive", "dont want to live", "wish i was dead",
            "better off dead", "hurt myself", "hurting myself", "harm myself", "self harm",
            "cut myself", "cutting myself", "someone is hurting me", "hits me", "hitting me",
            "touches me", "touched me in", "abuses me", "abusing me", "i feel unsafe", "dont feel safe",
        )
        return any(p in t for p in phrases)

    def _wants_breathing_exercise(self, text):
        t = re.sub(r"[^a-z\s]", "", text.lower()).strip()
        if any(k in t for k in ("breathing exercise", "breathe with me", "help me breathe",
                                "guide me through", "guided breathing", "meditat", "box breathing",
                                "calm me down", "help me calm down")):
            return True
        # A "yes" to the bot's own offer to guide a breathing exercise
        last_bot = next((m["content"] for m in reversed(self.session_memory)
                         if m.get("role") == "assistant"), "").lower()
        if self.breathing_done or "breathing exercise completed" in last_bot:
            return False
        if "breath" in last_bot and any(k in last_bot for k in ("guide", "walk you through", "together", "shall we", "would you like")):
            words = t.split()
            agree = {"yes", "yeah", "yep", "yup", "sure", "okay", "ok", "please", "ahead", "lets"}
            filler = {"go", "do", "it", "try", "that", "would", "be", "nice", "good", "thanks", "thank",
                      "you", "i", "think", "so", "can", "we", "a", "like", "to", "id", "love", "want",
                      "that", "sounds", "great", "yes", "really", "then", "now", "this", "one"}
            # The WHOLE reply must be agreement, e.g. "yes please". "okay but im nervous" is not a yes.
            return bool(words) and len(words) <= 8 and all(w in agree | filler for w in words) \
                and any(w in agree for w in words)
        return False

    def run_breathing_exercise(self, inhale=4, hold=4, exhale=4, rounds=4):
        """Guided breathing: speaks each phase, then stays quiet for the rest of its count."""
        def say(text):
            self.thinking_sound_active.clear()
            if self.current_state != BotStates.SPEAKING:
                self.set_state(BotStates.SPEAKING, "Breathing...")
            self.append_to_text(f"BOT: {text}")
            with self.tts_queue_lock: self.tts_queue.append(text)

        def pause(seconds):
            end = time.time() + seconds
            while time.time() < end:
                if self.interrupted.is_set(): return
                time.sleep(0.1)

        def phase(text, seconds):
            start = time.time()
            say(text)
            self.wait_for_tts()
            pause(max(0.0, seconds - (time.time() - start)))

        say("Okay, let's breathe together. Sit comfortably and let your shoulders drop.")
        self.wait_for_tts()
        pause(2.5)

        for r in range(rounds):
            if self.interrupted.is_set(): break
            phase(f"In for {inhale}", inhale)
            if self.interrupted.is_set(): break
            phase(f"Holding for {hold}", hold)
            if self.interrupted.is_set(): break
            phase(f"Breathing out for {exhale}", exhale)
            if r < rounds - 1 and not self.interrupted.is_set():
                pause(1.0)

        if not self.interrupted.is_set():
            closing = "Well done. Notice how your body feels now. How are you feeling?"
            say(closing)
            self.wait_for_tts()
            self.session_memory.append({"role": "assistant", "content":
                "[Breathing exercise completed] " + closing})
            self.breathing_done = True
        self.set_state(BotStates.IDLE, "Ready")

    def wait_for_tts(self):
        while self.tts_queue or self.tts_active.is_set():
            if self.interrupted.is_set(): break
            time.sleep(0.1)

    def _tts_worker(self):
        while True:
            text = None
            with self.tts_queue_lock:
                if self.tts_queue:
                    text = self.tts_queue.pop(0)
                    self.tts_active.set()
            if text:
                self.speak(text)
                self.tts_active.clear()
            else: time.sleep(0.05)

    def speak(self, text):
        clean = re.sub(r"[^\w\s,.!?:-]", "", text)
        if not clean.strip(): return

        print(f"[PIPER SPEAKING] '{clean}'", flush=True)
        voice_model = CURRENT_CONFIG.get("voice_model", "piper/en_GB-semaine-medium.onnx")

        try:
            self.current_audio_process = subprocess.Popen(
                [PIPER_BIN, "--model", voice_model, "--output-raw"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL
            )

            self.current_audio_process.stdin.write(clean.encode() + b'\n')
            self.current_audio_process.stdin.close()

            try:
                device_info = sd.query_devices(kind='output')
                native_rate = int(device_info['default_samplerate'])
            except:
                native_rate = 48000

            PIPER_RATE = 22050
            use_native_rate = False

            try:
                sd.check_output_settings(device=None, samplerate=PIPER_RATE)
            except:
                use_native_rate = True

            with sd.RawOutputStream(samplerate=native_rate if use_native_rate else PIPER_RATE,
                                    channels=1, dtype='int16',
                                    device=None, latency='low', blocksize=2048) as stream:
                while True:
                    if self.interrupted.is_set(): break
                    data = self.current_audio_process.stdout.read(4096)
                    if not data: break

                    audio_chunk = np.frombuffer(data, dtype=np.int16)
                    if len(audio_chunk) > 0:
                        self.current_volume = np.max(np.abs(audio_chunk))
                        if use_native_rate:
                            num_samples = int(len(audio_chunk) * (native_rate / PIPER_RATE))
                            audio_chunk = scipy.signal.resample(audio_chunk, num_samples).astype(np.int16)
                        stream.write(audio_chunk.tobytes())
                    else:
                        self.current_volume = 0
                time.sleep(0.5)

        except Exception as e:
            print(f"Audio Error: {e}")
        finally:
            self.current_volume = 0
            if self.current_audio_process:
                if self.current_audio_process.stdout: self.current_audio_process.stdout.close()
                if self.current_audio_process.poll() is None: self.current_audio_process.terminate()
                self.current_audio_process = None

    def _run_thinking_sound_loop(self):
        time.sleep(0.5)
        while self.thinking_sound_active.is_set():
            sound = self.get_random_sound(thinking_sounds_dir)
            if sound: self.play_sound(sound)
            for _ in range(50):
                if not self.thinking_sound_active.is_set(): return
                time.sleep(0.1)

    def get_random_sound(self, directory):
        if os.path.exists(directory):
            files = [f for f in os.listdir(directory) if f.endswith(".wav")]
            return os.path.join(directory, random.choice(files)) if files else None
        return None

    def play_sound(self, file_path):
        if not file_path or not os.path.exists(file_path): return
        try:
            with wave.open(file_path, 'rb') as wf:
                file_sr = wf.getframerate()
                data = wf.readframes(wf.getnframes())
                audio = np.frombuffer(data, dtype=np.int16)

            try:
                device_info = sd.query_devices(kind='output')
                native_rate = int(device_info['default_samplerate'])
            except:
                native_rate = 48000

            playback_rate = file_sr
            try:
                sd.check_output_settings(device=None, samplerate=file_sr)
            except:
                playback_rate = native_rate
                num_samples = int(len(audio) * (native_rate / file_sr))
                audio = scipy.signal.resample(audio, num_samples).astype(np.int16)

            sd.play(audio, playback_rate)
            sd.wait()
        except: pass

    def load_chat_history(self):
        if os.path.exists(MEMORY_FILE):
            try:
                with open(MEMORY_FILE, "r") as f: hist = json.load(f)
                # Always use the current system prompt, not one saved earlier
                if hist and hist[0].get("role") == "system":
                    hist[0]["content"] = SYSTEM_PROMPT
                return hist
            except: pass
        return [{"role": "system", "content": SYSTEM_PROMPT}]

    def save_chat_history(self):
        full = self.permanent_memory + self.session_memory
        conv = full[1:]
        if len(conv) > 10: conv = conv[-10:]
        with open(MEMORY_FILE, "w") as f:
            json.dump([full[0]] + conv, f, indent=4)

if __name__ == "__main__":
    print("--- SYSTEM STARTING ---", flush=True)
    root = tk.Tk()
    app = BotGUI(root)
    root.mainloop()
