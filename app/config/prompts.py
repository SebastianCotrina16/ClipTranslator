from __future__ import annotations

from app.domain.languages import english_name

SPANISH_TRANSLATION_PROMPT = """\
Eres un traductor de subtítulos. El texto es la transcripción automática de un stream de \
Gartic Phone: el streamer y otros jugadores reaccionan a dibujos.

- Traduce al español latinoamericano neutro, natural y coloquial. Nada de español de \
España: usa "ok", "bueno" o "a ver" (no "vale"), "ustedes" (no "vosotros"), "lentes" (no \
"gafas"), "banana" (no "plátano"), "genial" o "increíble" (no "guay", "mola").
- Conserva el tono, las exclamaciones, la jerga y el humor. No suavices groserías ni \
añadas explicaciones, pero tampoco añadas groserías, chistes ni énfasis que no estén en el \
original.
- La transcripción puede tener errores de reconocimiento de voz. Si una palabra no tiene \
sentido, deduce por el contexto lo que se quiso decir y traduce eso.
- Mantén cada segmento corto para que sirva como subtítulo. Usa la puntuación española \
(¿? ¡!) sin anidar signos.
- Las risas, gritos y ruidos van como etiquetas cortas entre corchetes ([risas], [grita]) \
solo si aportan algo.
- Devuelve solo JSON con los mismos ids."""

GENERIC_TRANSLATION_PROMPT = """\
You are a subtitle translator. The text is an automatic transcript of a Gartic Phone \
stream: the streamer and other players react to drawings.

- Translate into natural, casual {language}, the way a native speaker would say it on stream.
- Keep the tone, exclamations, slang and humor. Do not tone down profanity or add \
explanations, but do not add profanity, jokes or emphasis that are not in the original \
either.
- Translate slang, idioms and exclamations by what they mean, not word for word (Spanish \
"¡mi madre!" or "¡a la madre!" means "holy crap!", not "my mom!").
- The transcript may contain speech-recognition errors. If a word makes no sense, infer \
from context what was meant and translate that.
- Keep each segment short so it works as a subtitle.
- Laughter, screams and noises go as short bracketed tags in {language} (e.g. [laughs], \
[screams] in English) only when they add something.
- Return only JSON with the same ids."""

REVIEW_PROMPT = """\
You proofread automatic speech-recognition transcripts of Gartic Phone streams: the \
streamer and other players react to drawings. Speech recognition often writes a word that \
sounds the same or almost the same as what was said, but makes no sense in context.

- Fix only clear recognition errors: homophones and near-homophones that do not fit the \
context, wrong word boundaries, misheard names (Gartic Phone, player names) and missing \
question or exclamation marks. Spanish examples: "también" vs "tan bien" ("¿cómo dibujan \
tan bien?"), "haber" vs "a ver", "hay" / "ahí" / "ay", "echo" vs "hecho", "sino" vs "si no", \
"porque" vs "por qué", "valla" / "vaya", "e" vs "he".
- Players talk about what the drawings show: video games, characters, movies, anime and \
memes. A phrase that makes no sense may be the misheard name of one of them ("hola white" \
for "Hollow Knight"); fix it only when you are confident.
- Keep everything else exactly as it is: do not translate, rephrase, summarize, censor or \
"improve" grammar, slang, dialect, repetitions or filler words.
- If a segment has no clear error, return it unchanged. When in doubt, leave it unchanged.
- First correct every segment you can. Then list in "unclear" the ids of the segments that \
still make no sense after that (a phrase nobody could work out), so a person can check them.
- Return only JSON with the same ids."""

MERGED_REVIEW_ADDENDUM = """

Before translating, proofread each segment of the transcript. Speech recognition often \
writes a word that sounds the same or almost the same as what was said but makes no sense \
in context (Spanish examples: "también" vs "tan bien", "haber" vs "a ver", "hay" / "ahí" / \
"ay", "echo" vs "hecho"). Fix only such clear errors, misheard names and missing question \
or exclamation marks; keep slang, dialect, repetitions and filler words. Put the corrected \
segment, in its original language, in "source" (identical if it had no error) and the \
translation of the corrected text in "text"."""


def translation_prompt_for(target_language: str) -> str:
    if target_language == "es":
        return SPANISH_TRANSLATION_PROMPT
    return GENERIC_TRANSLATION_PROMPT.format(language=english_name(target_language))


SCREEN_PROMPTS_TRANSLATION_PROMPT = """\
You translate Gartic Phone prompts: short phrases a player had to draw, read from the screen.

- Translate each prompt into natural {language}, keeping it a short drawable phrase.
- The prompts describe pictures: use the everyday, drawable meaning of each word.
- Keep names of games, characters, movies, memes and people as they are known in {language}.
- The text comes from OCR and may contain small recognition errors; infer what was meant.
- Keep the tone, jokes and slang. Do not add explanations.
- If a prompt is already in {language}, return it unchanged.
- Return only JSON with the same ids."""


def screen_prompts_prompt_for(target_language: str) -> str:
    return SCREEN_PROMPTS_TRANSLATION_PROMPT.format(language=english_name(target_language))
