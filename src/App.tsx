import React, { useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Download,
  Headphones,
  Layers,
  Mic,
  ShieldCheck,
  Sliders,
  Terminal,
  Volume2,
} from 'lucide-react';

interface CommandBlockProps {
  title: string;
  command: string;
}

function CommandBlock({ title, command }: CommandBlockProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(command);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-[#12161D] p-4">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
          {title}
        </span>
        <button
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-cyan-500/60 hover:text-cyan-300"
        >
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="overflow-x-auto font-mono text-xs leading-relaxed text-slate-200">
        <code>{command}</code>
      </pre>
    </div>
  );
}

const DSP_STAGES = [
  { step: '1', name: 'Input Gain / Trim', detail: '-24 to +24 dB with latched hardware clip LED' },
  { step: '2', name: 'High-Pass Filter', detail: '4th-order Butterworth (~80 Hz) removes rumble & plosives' },
  { step: '3', name: 'AI Noise Suppression', detail: 'DeepFilterNet (preferred) / RNNoise / Spectral + Dereverb & Click Suppression' },
  { step: '4', name: 'Gentle Noise Gate', detail: 'Soft downward expander with 60 ms hold to protect word endings' },
  { step: '5', name: 'Split-Band De-Esser', detail: 'Dynamic 5–8 kHz sibilance control preserving vocal body' },
  { step: '6', name: 'Parametric EQ', detail: 'Mud cut (250 Hz), presence boost (3.8 kHz), air shelf (>10 kHz) + 5 presets' },
  { step: '7', name: 'Vocal Compressor', detail: '3:1 soft-knee compression with auto make-up gain' },
  { step: '8', name: 'Brickwall Limiter', detail: '-1.0 dBFS ceiling prevents digital clipping' },
  { step: '9', name: 'Auto-Gain (AGC)', detail: 'Speech-gated BS.1770 K-weighted normalization to -18 LUFS' },
];

export default function App() {
  return (
    <div className="min-h-screen bg-[#0F1218] text-slate-100 antialiased">
      <div className="mx-auto max-w-5xl px-6 py-10">
        {/* Header */}
        <header className="mb-8 rounded-2xl border border-slate-800 bg-[#171C24] p-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="mb-2 inline-flex items-center gap-2 rounded-lg border border-cyan-500/30 bg-cyan-950/40 px-3 py-1 text-xs font-semibold text-cyan-300">
                <ShieldCheck className="h-3.5 w-3.5" />
                Windows 10/11 Offline Desktop App (Python + PySide6 + WASAPI)
              </div>
              <h1 className="text-2xl font-bold tracking-tight text-white">
                Crystal Clear Voice
              </h1>
              <p className="mt-1.5 max-w-2xl text-sm text-slate-400">
                This project is a native Windows desktop application built with Python, PySide6,
                sounddevice (WASAPI), and DeepFilterNet/RNNoise. Because Windows desktop audio
                drivers (WASAPI &amp; VB-Cable) cannot run inside a browser preview, use this page
                as your quick build &amp; setup dashboard after downloading the project files.
              </p>
            </div>
            <div className="flex flex-col gap-2 text-xs text-slate-300">
              <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#12161D] px-3 py-2">
                <Cpu className="h-4 w-4 text-cyan-400" />
                <span>48 kHz Internal • 10 ms Frames</span>
              </div>
              <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#12161D] px-3 py-2">
                <Mic className="h-4 w-4 text-emerald-400" />
                <span>100% Offline • Zero Telemetry</span>
              </div>
            </div>
          </div>
        </header>

        {/* Build .exe Guide */}
        <section className="mb-8 rounded-2xl border border-slate-800 bg-[#171C24] p-6">
          <div className="mb-4 flex items-center gap-2.5">
            <Terminal className="h-5 w-5 text-cyan-400" />
            <h2 className="text-lg font-semibold text-white">
              How to Build <code className="text-cyan-300">CrystalClearVoice.exe</code> on Windows
            </h2>
          </div>

          <div className="grid gap-4">
            <CommandBlock
              title="Step 1 — Install Python 3.11 (64-bit) & Create Virtual Environment"
              command={`python -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npython -m pip install --upgrade pip`}
            />
            <CommandBlock
              title="Step 2 — Install CPU PyTorch + Offline App Dependencies"
              command={`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu\npip install -r requirements.txt`}
            />
            <CommandBlock
              title="Step 3 — (Optional) Cache DeepFilterNet Weights for 100% Offline .exe"
              command={`python -c "from df.enhance import init_df; init_df()"`}
            />
            <CommandBlock
              title="Step 4 — Build Single-File Windows .exe with PyInstaller"
              command={`pyinstaller --clean CrystalClearVoice.spec`}
            />
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-3 rounded-xl border border-emerald-500/30 bg-emerald-950/20 px-4 py-3 text-sm text-emerald-200">
            <Download className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>
              Output executable will be created at{' '}
              <code className="rounded bg-black/30 px-1.5 py-0.5 font-mono text-emerald-300">
                dist\CrystalClearVoice.exe
              </code>{' '}
              — runs on any Windows 10/11 PC without Python installed.
            </span>
          </div>
        </section>

        {/* Two-column: DSP Chain & VB-Cable Setup */}
        <div className="grid gap-6 md:grid-cols-2">
          <section className="rounded-2xl border border-slate-800 bg-[#171C24] p-6">
            <div className="mb-4 flex items-center gap-2">
              <Layers className="h-5 w-5 text-cyan-400" />
              <h2 className="text-lg font-semibold text-white">9-Stage DSP Processing Chain</h2>
            </div>
            <div className="space-y-2.5">
              {DSP_STAGES.map((stage) => (
                <div
                  key={stage.step}
                  className="flex items-start gap-3 rounded-xl border border-slate-800/80 bg-[#12161D] p-3"
                >
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-cyan-500/15 font-mono text-xs font-bold text-cyan-300">
                    {stage.step}
                  </span>
                  <div>
                    <div className="text-sm font-semibold text-slate-100">{stage.name}</div>
                    <div className="text-xs text-slate-400">{stage.detail}</div>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="flex flex-col gap-6">
            <div className="rounded-2xl border border-slate-800 bg-[#171C24] p-6">
              <div className="mb-3 flex items-center gap-2">
                <Volume2 className="h-5 w-5 text-amber-400" />
                <h2 className="text-lg font-semibold text-white">VB-Audio Virtual Cable Setup</h2>
              </div>
              <ol className="list-inside list-decimal space-y-2 text-sm text-slate-300">
                <li>Download VB-CABLE Driver Pack from <code className="text-cyan-300">vb-audio.com/Cable/</code>.</li>
                <li>Extract ZIP, right-click <code className="text-slate-200">VBCABLE_Setup_x64.exe</code> &rarr; Run as Administrator.</li>
                <li>Install Driver and reboot Windows.</li>
                <li>In Crystal Clear Voice, set Output to <code className="text-cyan-300">CABLE Input</code>.</li>
                <li>In Zoom / Meet / Discord / OBS / Teams, select <code className="text-emerald-300">CABLE Output</code> as your Microphone.</li>
              </ol>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#171C24] p-6">
              <div className="mb-3 flex items-center gap-2">
                <Sliders className="h-5 w-5 text-cyan-400" />
                <h2 className="text-lg font-semibold text-white">Quick Test &amp; CLI Commands</h2>
              </div>
              <div className="space-y-3">
                <CommandBlock
                  title="Run App Directly from Python"
                  command="python main.py"
                />
                <CommandBlock
                  title="10-Second Mic Test (before.wav / after.wav)"
                  command={`python -m tests.test_chain --preset "Warm Podcast"`}
                />
              </div>
              <div className="mt-4 flex items-center gap-2 text-xs text-slate-400">
                <Headphones className="h-4 w-4 text-slate-400" />
                <span>Use closed-back headphones whenever Sidetone monitoring is enabled.</span>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
