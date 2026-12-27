# ClipTranslator

App for detecting and translating languages in video and audio clips. It transcribes the speech, translates it and exports ready-to-use subtitles (`.srt`).

## Features

- Automatic language detection.
- Accurate transcription with word-level timing (Whisper).
- Voice isolation to remove music and background noise.
- Context-aware translation with a local model (Ollama) or an API (Anthropic, OpenAI-compatible).
- Readable subtitles: line length, reading speed and timing are adjusted automatically.
- Translates the written Gartic Phone prompts on screen, replacing them in the video like Google Lens.
- Runs on NVIDIA GPUs or CPU only.

## Requirements

- Windows 10 or 11 (64-bit) and an internet connection during setup.
- NVIDIA GPU recommended (driver 527.41 or newer). Works on CPU, but slower.
- [Ollama](https://ollama.com/download) for local translation, or an API key. The Settings window offers to install Ollama.

The installer adds everything else, including Python, the Microsoft Visual C++ runtime (only if missing) and the GPU libraries. Because it is not digitally signed, Windows may show a SmartScreen warning: click **More info** and then **Run anyway**.

## Installation

1. Download `ClipTranslator-Setup.exe` from the [latest release](https://github.com/SebastianCotrina16/ClipTranslator/releases/latest).
2. Run it. It needs no administrator rights and downloads the components that fit your computer (this can take several minutes).
3. When the app opens, the **Settings** window checks your hardware, recommends the best models and downloads them.

Open the app from the Start menu or the desktop shortcut. To change models or the translation engine later, click **Settings**. Uninstall it from Windows Settings like any other app.

### From the source code

Clone the repository and double-click `ClipTranslator.bat`. It installs everything and creates a desktop shortcut.

## Usage

1. Drop videos or a whole folder into the **Clips** list, or use **Add files** / **Add folder**.
2. Choose the source language (or leave it on automatic detection) and the target language.
3. Optionally add some context about the clip to improve the translation. In **Names**, list the players' names separated by commas so they are always spelled right (Gevo is always included).
   To get only the text in the language of the clip, turn on **Only transcribe, don't translate**. It is much faster and does not need Ollama. You can type your own translation next to each line, or translate a single line with **Translate line**.
4. Click **Generate subtitles** for the selected clip, or **Process all** to subtitle and export every clip in the list.
5. Review the result: click a line to jump to that moment in the player. Double-click any text or time to edit it, move lines **Earlier** or **Later**, and undo with **Ctrl+Z**. When two models heard a part differently, click **Versions** to compare them and pick the one that makes sense. Edits are saved automatically.
6. Click **Export subtitles** to save the translated `.srt` next to the video, ready to import into CapCut, Premiere or DaVinci Resolve as its own subtitle layer. Or click **Export video** to get a copy of the video where you choose:
   - **Add the subtitles to the video**: burns them into the picture, with your choice of text color, a semi-transparent background box, size and position, and a live preview.
   - **Remove the background music**: keeps only the voices. Songs with singing may stay, and game sounds are removed too.
   - **Translate the prompts on screen**: finds the written Gartic Phone prompts in the album and shows them in the target language right inside the video, like Google Lens, even while the streamer scrolls. Choose **Same text size, wider box** to keep the game's text size, or **Fit in the box, smaller text** to keep the boxes as they are. Player names, chat and drawings are left alone, and a prompt hidden behind the webcam stays as it is.
   - **Level the volume**: evens out voices that are too quiet or too loud and tames the peaks. Choose how loud the video should be (−14 LUFS is what YouTube, TikTok and Instagram use) and how much to soften screams, then click **Listen** to hear the loudest 10 seconds of your clip with those settings, or **Original** to compare.

   Hover or click any **?** to see what an option does. Your choices are remembered.

   Turn off the subtitles and keep music removal on to get a music-free video for your editor, then add the `.srt` on top.

If something goes wrong or is very slow, click **Report a problem**: it saves a `.zip` on your Desktop with your computer details, settings, step timings and errors (never your videos, audio or API keys) that you can send to the developer.

When a new version is available, click **Update now**: the app downloads it, checks that it is genuine, installs it and reopens with your clips. Wait until it finishes working before updating; your subtitle edits are always saved.

### Command line (optional)

```bash
uv run python -m app.presentation.cli video.mp4 --to en
```

Useful options:

| Option | Description |
|---|---|
| `--to en` | Target language |
| `--language pt` | Source language (skips detection) |
| `--transcribe-only` | Write what is said, without translating it |
| `-c "..."` | Context about the clip to improve the translation |
| `--vtt` | Also export `.vtt` |
| `--burn` | Create a video with burned-in subtitles |

Run `--help` to see every option.

## Output

Next to the video:

- `video.<target>.srt`: translated subtitles (**Export subtitles**). With **Only transcribe**, it is `video.<source>.srt` unless you add a translation.
- `video.subtitled.mp4`, `video.no-music.mp4` or `video.subtitled.no-music.mp4` (**Export video**).

The command line also writes `video.<source>.srt` (original), `video.bilingual.srt` (both languages) and `video.transcript.txt` (easy-to-read transcript).

## Support

If ClipTranslator saves you time, you can support its development:

<a href="https://buymeacoffee.com/sebastiancotrina16"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" height="42"></a>

## License

ClipTranslator is released under the [MIT License](LICENSE). It uses third-party models and libraries under their own licenses, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
