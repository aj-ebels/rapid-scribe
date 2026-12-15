# Packaging

This document explains how to build **Rapid Scribe** into a distributable executable — a Windows installer or a Linux bundle — so others can install and run it without Python. Windows first; see **[Packaging for Linux](#packaging-for-linux)** at the end.

# Packaging for Windows

## What you get

- **Output:** A folder `dist/Rapid Scribe/` containing:
  - `Rapid Scribe.exe` — double-click to run
  - Python runtime and dependencies (no Python install needed on the user’s PC)
  - `themes/`, `icon.ico`, and default `prompts.json`
- **User data:** On first run, the app creates `%APPDATA%\Meetings\` for settings, prompts, and API key. The exe can live in Program Files; settings remain writable.

## Prerequisites

1. **Windows 10/11** (same OS you’re building on is recommended).
2. **Python 3.10 or 3.11** (64-bit). Create and use a venv:

   ```powershell
   cd c:\Users\aebels\Documents\apps\Meetings
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install app and build dependencies:**

   ```powershell
   pip install -r requirements.txt -r requirements-build.txt
   ```

4. **Optional but recommended:** Install the default transcription model once so the build environment matches:

   ```powershell
   python main.py
   ```

   Then in the app: open the **Models** tab, ensure the default model is selected, click **Download & install**. Close the app.

5. **Required for transcription in the built app:** The spec bundles the `onnx_asr` package’s `preprocessors` folder (e.g. `nemo128.onnx` under `preprocessors/data` on onnx-asr 0.12) and the dist-info for `onnx-asr`, `onnxruntime`, `huggingface_hub`, and the other names in `app/bundle_metadata.py`. onnx-asr 0.11+ calls `importlib.metadata.version("onnx-asr")` on import; without the dist-info, Start reports `No package metadata was found for onnx-asr`. Ensure `onnx_asr` is installed in the venv when you run `pyinstaller` (it is included via `requirements.txt`).

## Build steps

1. **From the project root (where `meetings.spec` is):**

   ```powershell
   pyinstaller meetings.spec
   ```

2. **Output location:**  
   `dist\Rapid Scribe\`  
   - Run `dist\Rapid Scribe\Rapid Scribe.exe` to test.

3. **Share with others:**  
   - **Option A — Installer (recommended):** Build the installer (see [Installer (Inno Setup)](#installer-inno-setup) below), then share the generated setup exe. Users run it to install like any Windows app; they can uninstall via **Settings → Apps → Installed apps**.
   - **Option B — Zip:** Zip the entire `dist\Rapid Scribe` folder and send it. Users unzip to a folder (e.g. `C:\Program Files\Rapid Scribe` or their preferred location) and run `Rapid Scribe.exe`. No Python or pip needed.

## Installer (Inno Setup)

The project includes an **Inno Setup** script so you can build a normal Windows installer. Users get a single setup exe, Start Menu and Desktop shortcuts, and the app appears in **Settings → Apps** so they can uninstall it like any other program. User data in `%APPDATA%\Meetings\` is not removed on uninstall.

1. **Build the app first** (see [Build steps](#build-steps) above):
   ```powershell
   pyinstaller meetings.spec
   ```

2. **Install [Inno Setup](https://jrsoftware.org/isinfo.php)** (free) if you don't have it.

3. **Build the installer:**
   - Open `installer.iss` in Inno Setup and click **Build → Compile**, or
   - From the project root: `"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer.iss`
   The setup exe is created in `installer_output\` as `Rapid Scribe v<version>-Setup.exe` (`OutputBaseFilename` in `installer.iss`).

4. **Share** the setup exe. Users double-click to install, then run the app from the Start Menu or Desktop. To uninstall: **Settings → Apps → Installed apps** → **Rapid Scribe** → **Uninstall**.

### GitHub Actions

`.github/workflows/windows-installer.yml` builds the same installer on `windows-latest`: Python 3.11, `requirements.txt` + `requirements-build.txt`, `pyinstaller meetings.spec`, then Inno Setup (`choco install innosetup`, `ISCC installer.iss`).

It runs when:

- someone uses **Actions → Windows installer → Run workflow** and enters the version (no leading `v`; it must match `app/__init__.py` and `installer.iss`), or
- a `v*` tag is pushed. The job continues only when the tag is `v<major>.<minor>` or `v<major>.<minor>.<patch>` and that version matches `app/__init__.py` and `installer.iss`.

The job renames the setup exe to `Rapid.Scribe.v<version>-Setup.exe` (dots, same pattern as the published v3.19 asset), uploads it as a workflow artifact, and attaches it to a **draft** GitHub Release for that tag. The workflow refuses to modify a release that is already published. Publishing stays manual.

The build fails if the `onnx_asr` `preprocessors` folder (for example `nemo128.onnx`) is not present in the PyInstaller output. PyInstaller's `warn-*.txt` is uploaded with the run so missing modules can be checked.

`workflow_dispatch` is available from the GitHub UI only after this workflow file is on the default branch. A tag push runs the workflow from the tagged commit even before that.

## In-app update check

The app can prompt users when a newer version is available (Settings tab → **Check for updates**, and once automatically shortly after startup). To enable it, configure a source.

### Public GitHub repo (simplest)

If your repo is **public**, the app can read the latest release with no password:

1. Publish releases (tag e.g. `v3.0`) and attach the setup exe as an asset.
2. In `app/update_check.py`, set **GITHUB_REPO** to your repo:
   ```python
   GITHUB_REPO = "your-username/rapid-scribe"   # use your actual GitHub username and repo name
   ```
   Or set the environment variable **UPDATE_CHECK_GITHUB_REPO** to `your-username/rapid-scribe` when building or running the app (so you don’t edit code).

No token or password is needed for a public repo.

### Private GitHub repo

GitHub’s API does **not** allow unauthenticated access to private repos. You should **not** put a Personal Access Token in the app (it would be shipped to every user and would grant access to your repo). Use one of these instead:

- **Make the repo public** and use the steps above (no token).
- **Use a public version URL:** Host a small JSON file that is publicly readable (e.g. a [public GitHub Gist](https://gist.github.com)) with:
  ```json
  {"version": "3.1", "url": "https://github.com/your-username/rapid-scribe/releases/latest"}
  ```
  Set **UPDATE_CHECK_JSON_URL** (env var or in `app/update_check.py`) to that URL (for a Gist use the raw URL, e.g. `https://gist.githubusercontent.com/.../raw/.../version.json`). When you publish a new release, update the Gist’s `version` (and optionally `url`). When users click “Download”, they’re taken to the release page; for a private repo they must be logged in to GitHub with access to see and download the asset.

If no source is configured, the **Check for updates** button still runs but reports that no update source is configured.

## Diagnosing "no audio transcribed" in the built app

When the built exe runs but nothing gets transcribed, the app writes a **diagnostic log** so you can see where the pipeline stops (no console window = failures are otherwise silent).

1. **Run the built app**, choose your audio mode, click **Start**, speak or play audio for 10–20 seconds, then **Stop**.
2. **Open the log file:**  
   `%APPDATA%\Meetings\diagnostic.log`  
   (e.g. `C:\Users\<You>\AppData\Roaming\Meetings\diagnostic.log`)
3. **Read the last run.** You’ll see lines like:
   - `--- start version=... os=...` — which app build and Windows version wrote the log.
   - `start_recording mode=...` — confirms which mode and devices were used.
   - `meeting_started` or `meeting_start_failed` — in Meeting mode, whether the mixer started.
   - `chunk_flushed` (Meeting mode) / `chunk_queued` (other modes) — audio chunks are being captured. In Meeting mode, `mic_rms` and `loop_rms` show the mic and the call audio separately.
   - `transcription_model_loaded` or `transcription_model_load_failed` — model loaded or failed (e.g. not downloaded).
   - `transcription_ok` / `transcription_empty` / `transcription_skipped_no_speech` / `transcription_skipped_silence` / `transcription_recognize_failed` — what happened to each chunk. `speech_sec` is how much speech the voice detector found in it; a chunk with less than 0.3 s is skipped, and one that is digital silence (a muted or dead device) is skipped without looking. `backlog` is how many chunks are waiting; a growing number means transcription is falling behind.
   - `capture_stats` (once a minute) — mic and call-audio levels in dBFS, `mic_gain_db` (how much the leveler is boosting the mic; near +30 means a very quiet mic), `loop_fill_pct` (share of call audio the loopback did not deliver), seconds of silence per side, read errors and reopens.
   - `capture_read_error`, `capture_reopened`, `capture_reopen_failed` — a device failed and capture reopened. `capture_reopened` names the old and new devices when they differ.
   - `device_watch_started`, `default_device_changed`, `home_device_lost` / `home_device_back` — Windows moved its default speaker or mic, or the device the recording started on dropped out and came back.
   - `home_device_changed` — the default moved while the home device was still connected, so the new default became home. `home_kept_after_dropout` — the default moved right after a capture error, so it is treated as a dropout and home is kept.
   - `device_route_missed` / `device_route_gave_up` — capture could not open the device the watcher wanted (PortAudio does not list it yet), so it used the default. It retries every 10 s and gives up after 3 tries until the watcher reports something new.
   - `capture_notice` — the recording banner was shown (device changed, or no call audio for a minute).
   - `capture_summary` — written at Stop: duration, reopens, device switches, seconds of silence per side.

**Typical causes when nothing is transcribed:**

- **No `chunk_flushed` / `chunk_queued`** → Capture is failing (device or permissions). Meeting mode writes every chunk; the other modes drop only digital silence. Check for `capture_error` or `meeting_start_failed`.
- **`transcription_model_load_failed`** → Model not installed. Have the user open the **Models** tab and click **Download & install**.
- **`transcription_chunk_missing`** → WAV path not valid for the worker (e.g. temp dir difference). Check `chunk_write_failed` in the log.
- **`transcription_recognize_failed`** → ONNX/model error; the log will show the exception.
- **Long runs of `transcription_skipped_no_speech` or `transcription_skipped_silence` after a `capture_reopened` with `device_changed=True`** → capture moved to another device (for example a laptop's built-in speakers) while the call kept playing elsewhere. Look for `home_device_back` and a later `capture_reopened reason='device_route'`.
- **`chunk_dropped_queue_full`** → transcription could not keep up and audio was dropped.

You can also run with a console to see tracebacks: in `meetings.spec` set `console=True`, rebuild, and run the exe from a terminal.

---

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| **“Module not found” when running the exe** | Add the missing module to `hiddenimports` in `meetings.spec`, then rebuild. |
| **Theme or icon missing** | Confirm `themes/` and `icon.ico` are next to `meetings.spec` and that the spec’s `datas` includes them (they are in the default spec). |
| **Transcription model not found** | Models are stored in the user’s Hugging Face cache (e.g. `%USERPROFILE%\.cache\huggingface\hub`). Users must open the **Models** tab and click **Download & install** once. |
| **Antivirus blocks the exe** | PyInstaller executables are sometimes flagged. You can: (1) Sign the exe (code signing cert), or (2) Distribute via an installer and/or zip and ask users to add an exclusion. |
| **“This program does not support the version of Windows…”** when running the installer | Inno Setup shows this generic message for **unsupported CPU architecture**, not just old Windows. **Snapdragon / ARM Copilot+ PCs** hit this with older installers (`ArchitecturesAllowed=x64`). Rebuild with the current `installer.iss`, which detects ARM and shows an explicit message. Rapid Scribe requires **Intel or AMD x64** — ARM is not supported (native deps like ONNX Runtime and WASAPI audio do not run reliably under emulation). Other causes: **32-bit Windows**, or **compatibility mode** on the setup exe (Properties → Compatibility → uncheck). |
| **Large folder size** | Expected (Python + numpy/scipy/ONNX). To shrink: exclude unneeded packages in the spec `excludes`, or use UPX (set `upx=True` in the spec if you have UPX installed). |

## Single-file build (optional)

The default spec builds a **directory** (`dist/Rapid Scribe/`) so that `icon.ico` and `prompts.json` sit next to the exe (as your code expects).  
If you want a **single .exe** instead:

- In `meetings.spec`, replace the `EXE` + `COLLECT` block with a single `EXE(..., onefile=True)` and include all binaries/datas in that `EXE`. Then theme and data paths will use the extracted `_MEIPASS` path (already handled in the GUI). You would still ship `prompts.json` and `icon.ico` next to the exe for first-run defaults, or copy them from the bundle at runtime.

Keeping the **directory** build is usually simpler and avoids long startup (no unpack step).

# Packaging for Linux

The same PyInstaller spec builds on Linux; the output name is `dist/rapid-scribe/`.

## Prerequisites (Ubuntu)

```bash
sudo apt-get install libportaudio2 python3-tk
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-build.txt
```

Build on the **oldest Ubuntu LTS you want to support** — PyInstaller output links against the build machine's glibc and does not run on older ones.

## Build

```bash
./scripts/build_linux.sh
# equivalent to: pyinstaller meetings.spec --noconfirm
```

Output: `dist/rapid-scribe/` — a self-contained folder. Run `./dist/rapid-scribe/rapid-scribe`.

Users running the bundle need `libportaudio2` (bundled by PyInstaller in most cases, but installing it is the safe default) and a PulseAudio or PipeWire session for system-audio capture.

## Desktop integration

```bash
sudo cp -r dist/rapid-scribe /opt/rapid-scribe
sudo cp packaging/linux/rapid-scribe.desktop /usr/share/applications/
sudo cp assets/icons/app.png /usr/share/icons/hicolor/256x256/apps/rapid-scribe.png
```

(For per-user install, use `~/.local/share/applications/` and `~/.local/share/icons/…` instead, and adjust `Exec=` in the `.desktop` file to the folder you copied the build into.)

## System-audio capture on Linux

Meeting and Loopback modes read the **monitor source** of the output device — what the speakers are playing. Two backends, chosen automatically:

1. **PortAudio** — used when the PortAudio build includes the PulseAudio host API, so monitor sources appear as regular input devices ("Monitor of …").
2. **Sound-server fallback (`parec`)** — most distro PortAudio builds are ALSA-only and never list monitor sources. The app then enumerates monitors with `pactl` and captures via a `parec` subprocess. Works with both PulseAudio and PipeWire (through `pipewire-pulse`). Requires `pulseaudio-utils` (preinstalled on desktop Ubuntu).

If the app reports no monitor source:

- `pactl list short sources` — confirm a `….monitor` source exists.
- `which pactl parec` — if missing: `sudo apt-get install pulseaudio-utils`.
- Headless/exotic setups: make sure `pipewire-pulse` (or `pulseaudio`) is running for the session.

## Distribution formats

The `dist/rapid-scribe/` folder can be shipped as-is (tar.gz), or wrapped as:

- **AppImage** — single-file, distro-agnostic; point `appimagetool` at an AppDir containing the build, the `.desktop` file, and the icon.
- **.deb** — wrap the `/opt/rapid-scribe` + `.desktop` + icon layout above with `dpkg-deb`, listing `libportaudio2` and `python3-tk` as dependencies (Tk is bundled by PyInstaller, so the latter is optional).
