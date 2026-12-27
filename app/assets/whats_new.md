## 1.9.1

- **The faster reviewing and translating now works on every PC.** If you downloaded the qwen3.5 model a while ago, the app was still using it the slow way. The first time you generate subtitles, the app prepares the model (usually under a minute, nothing to download). It needs about 6 GB of free disk space.

## 1.9.0

- **Only transcribe, don't translate:** a new option under **To**. The app writes what is said in the language of the clip and skips the AI review and the translation, so it finishes much sooner. It does not need Ollama.
- You can type your own translation next to each line, or select a line and click **Translate line** to translate just that one. If you leave the translation empty, the original text is exported.
- Changed your mind? Turn the option off and generate again: the transcription is reused.

## 1.8.2

- Fixed: if the translation model was still loaded from before, the app could use too much of your GPU memory. The limit now always applies.

## 1.8.1

- **Update Ollama from the app:** if your Ollama is too old for the new translation speed, a message appears at the top. Click **Update Ollama** and the app does the rest. Your models are kept.

## 1.8.0

- **Much faster reviewing and translating** on GPUs with little memory, with the same model. It also leaves more GPU memory free for your games, OBS and browser.
- **Faster video export with translated prompts,** and the colors of the video no longer change.
- Translations no longer mix letters from another alphabet, and translating the same clip twice gives the same result.
- **Retranslate** now gives you a different version of the line.

## 1.7.3

- **Japanese prompts:** "Translate the prompts on screen" now works on Japanese Gartic Phone albums. Nothing extra to download.

## 1.7.2

- **No more "stuck" progress bar:** while reviewing and translating, the bar now moves line by line and shows how much of the step is done and about how long is left. Long clips take a while on smaller GPUs, but now you can see it working.
- **Cancel works right away** during reviewing and translating, instead of waiting for the whole step to finish.

## 1.7.1

- **Ollama closes with the app:** if ClipTranslator opened Ollama, it closes it again when you close ClipTranslator. If you opened Ollama yourself, it is left alone.

## 1.7.0

- **Ollama starts by itself:** if Ollama is closed, ClipTranslator opens it in the background when it needs to translate. No window, nothing to do.
- **Smart App Control:** the app now opens through the standard Python launcher, so Windows Smart App Control should no longer block it.
- If the translation model stops working during **Process all**, the batch stops with one clear message instead of failing every clip. What was already transcribed is kept.

## 1.6.0

- **Export all videos:** after Process all, click **Export all videos** to create the videos of every processed clip at once, with the same style.
- **Remembered fixes:** when you fix a word or a short phrase in a subtitle (like a misheard name), ClipTranslator remembers it and fixes it the same way in your next clips. See or remove them in **Remembered fixes**, under Names.
- **Done notifications:** when a clip, a batch or a video finishes while you are in another window, you hear a sound and get a Windows notification.
- **What's new:** this window. Open it again any time from the bottom-right corner.

## 1.5.5

- Clips that mix English with a lot of Hindi are detected on their own and translated straight to English.
- Lines that may be misheard are marked with "may be misheard: check it" so you know which ones to look at.

## 1.5.4

- Hindi clips are written straight in English by the speech model, which understands Hindi mixed with English much better.
- GevoArt is always spelled right.

## 1.5.3

- The installed version is shown in the bottom-right corner and in the window title.

## 1.5.2

- **Process all** transcribes every clip first and then translates them all, so each model loads only once and the batch finishes sooner.

## 1.5.1

- Translated prompts appear with the same fade-in as Gartic Phone, so the original text never flashes.

## 1.5.0

- **Translate the prompts on screen:** when exporting a video, the Gartic Phone album prompts can be translated on the video, with a wider box or a fit-in-box style.
