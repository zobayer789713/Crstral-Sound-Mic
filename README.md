# Crystal Clear Voice

A real-time, **100% offline** broadcast voice processing desktop app for Windows 10/11, engineered specifically for external microphones (USB condenser/dynamic mics, XLR mics via audio interfaces, and quality headset mics).

Zero cloud APIs, zero internet calls at runtime, zero telemetry, and zero subscriptions.

---

## Architecture & DSP Chain

Audio is captured via `sounddevice` (Windows WASAPI Shared or Exclusive mode), resampled automatically if needed (44.1 / 48 / 96 kHz → **48 kHz** internal processing), passed through lock-free SPSC ring buffers to a dedicated DSP worker thread, and output to **VB-Audio Virtual Cable (`CABLE Input`)**.

### Exact 9-Stage Processing Order
Each stage can be toggled and tuned independently:
1. **Input Gain / Trim** (`-24` to `+24 dB`) with real-time **CLIP** LED indicator.
2. **High-Pass Filter** (`~80 Hz` 4th-order Butterworth) — removes sub-bass rumble, AC hum, desk bumps, stand vibration, and plosive thumps.
3. **AI Noise Suppression** — swappable offline engine:
   - **DeepFilterNet** (preferred, full-band 48 kHz neural denoising)
   - **RNNoise** (lightweight fallback)
   - **Built-in Spectral Wiener Suppressor** (zero-dependency fallback)
   - Includes **Strength (0–100%)**, **Echo / Room Reverb Reduction (Dereverb)**, and **Keyboard & Mouse Click Suppression**.
4. **Gentle Noise Gate / Downward Expander** — adjustable Threshold, Attack, Release, and Max Attenuation with a 60 ms speech hold so room noise disappears between sentences without chopping off word endings.
5. **Split-Band De-Esser** — dynamically tames harsh `"s"` and `"sh"` sibilance around `5–8 kHz` while leaving vocal warmth intact.
6. **Parametric EQ** — 4-band studio voice shaping:
   - Low Warmth shelf (`~130 Hz`)
   - Mud Cut (`-2` to `-4 dB` at `200–300 Hz`)
   - Presence Boost (`+2` to `+3 dB` at `3–5 kHz`)
   - Air High Shelf (`+1.5 dB` above `10 kHz`)
   - Built-in Presets: **Natural**, **Warm Podcast**, **Bright Clear**, **Deep Radio Voice**, **Budget Mic Fix** + custom JSON presets.
7. **Soft-Knee Vocal Compressor** (`~3:1` ratio, auto make-up gain) — smooths quiet whispers and energetic peaks.
8. **Brickwall Peak Limiter** (`-1.0 dBFS`) — prevents clipping and distortion even on sudden laughter or shouting.
9. **Auto-Gain Control (AGC)** — ITU-R BS.1770 K-weighted speech-gated loudness normalizer targeting **`-18 LUFS`** short-term.

---

## Step-by-Step Setup (Windows 10/11)

### 1. Install Python 3.10+ (64-bit)
Download Python 3.10, 3.11, or 3.12 (64-bit) from python.org and check **"Add Python to PATH"**.

### 2. Install VB-Audio Virtual Cable (Required for Virtual Mic Output)
1. Download **VB-CABLE Virtual Audio Device** (free) from `https://vb-audio.com/Cable/`.
2. Extract the downloaded `.zip` file.
3. Right-click `VBCABLE_Setup_x64.exe` → **Run as administrator** → **Install Driver**.
4. Reboot Windows if requested.
5. **Important Windows Tip**: After installing VB-Cable, open *Windows Sound Settings* and make sure your default Playback device stays your **Headphones/Speakers** (not `CABLE Input`) and your default Microphone stays your **External Mic** or **`CABLE Output`** depending on your preference.

### 3. Install Python Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install CPU-only PyTorch first (keeps install compact and fast)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
pip install -r requirements.txt
```

> **Offline Weight Caching (One-Time Setup Before Going Offline):**
> Run the app once while connected (or copy cached weights into `./models/DeepFilterNet3`) so DeepFilterNet caches its local weights in `%LOCALAPPDATA%\DeepFilterNet`. After that, `HF_HUB_OFFLINE=1` is enforced automatically and zero internet access is ever needed.

---

## Using the Virtual Mic in Apps
1. Launch **Crystal Clear Voice** and verify:
   - **Input Microphone**: Your external USB / XLR / Headset mic.
   - **Virtual Mic Output**: `CABLE Input (VB-Audio Virtual Cable)`.
   - **VOICE FX**: `ON`.
2. In **Zoom / Google Meet / Discord / OBS / Microsoft Teams / WhatsApp / Facebook Messenger**:
   - Set **Microphone** to **`CABLE Output (VB-Audio Virtual Cable)`**.
   - **Disable** the app's built-in noise suppression / auto-gain (e.g., turn off Discord *Krisp* & *Automatic Gain Control*, turn off Zoom *Suppress Background Noise* or set to *Low*) so your voice is not double-processed.

---

## Recommended Microphone Placement & Gain Tips
- **Distance**: Keep your mouth **10–18 cm (4–7 inches / roughly a fist's width)** from the mic capsule.
- **Angle (Off-Axis)**: Angle the mic ~30–45° to the side of your mouth rather than dead-center to prevent `"p"` and `"b"` air blasts (plosives) from hitting the diaphragm directly.
- **Hardware Gain**: Set your USB mic / audio interface physical gain knob so normal speech peaks around **`-15` to `-10 dBFS`** on the Input Meter (well below the red `CLIP` LED).
- **Sidetone Monitoring**: Only enable **"Monitor My Voice"** when wearing **closed-back headphones** — using speakers with sidetone on will cause echo and acoustic howling.
- **Calibration**: Click **"Mic Calibration Wizard"** in the app whenever you change rooms or mic distance.

---

## Running, Testing & Packaging Commands

### Run GUI
```powershell
python main.py
```

### Run Headless CLI Mode
```powershell
python main.py --list-devices
python main.py --cli --preset "Warm Podcast"
```

### Record 10 Seconds & Export `before.wav` / `after.wav`
```powershell
python -m tests.test_chain --preset "Warm Podcast"
```
*(Or test offline without hardware using `--synthetic`: `python -m tests.test_chain --synthetic`)*

### Package as Single Windows `.exe` (PyInstaller)
```powershell
pyinstaller --clean CrystalClearVoice.spec
```
The standalone executable will be generated at `dist\CrystalClearVoice.exe`.

---

## Troubleshooting
- **VB-Cable not showing in dropdown**: Verify `VBCABLE_Setup_x64.exe` was run as Administrator, then reboot Windows and click **Refresh**.
- **Crackling / Buffer Underruns (XRuns > 0)**: Uncheck *WASAPI Exclusive*, close heavy background downloads, or ensure Windows Power Plan is set to *Balanced / High Performance*.
- **DeepFilterNet failed to load**: Verify `torch`, `torchaudio`, and `deepfilternet` are installed in the active `.venv`, or switch Stage 3 Engine to **RNNoise** or **Built-in Spectral Suppressor**.
- **Echo when calling someone**: Ensure **Monitor My Voice (Sidetone)** is OFF if you are using speakers, and disable echo cancellation conflicts in the calling app.
