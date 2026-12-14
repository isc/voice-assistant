---
paths:
  - "voice_server.py"
  - "llm.py"
  - "sites.py"
  - "language.py"
  - "vad.py"
---

# A request, from the wake word to the follow-up

## Pipeline flow (voice)

1. ESP detects wake word → sends audio stream
2. Silero VAD detects end of speech (31 frames / ~1s silence); a burst under 4 frames is no speech (AD-092). Parakeet transcribes it then: a request that stops mid-sentence (« il s'agit de », « à la… ») is listened to on until ~3 s of silence (AD-116). After a wake word, 8 s it found silent but quieter than any request (the satellite's microphone stuck low) are heard again amplified: speech there is a request, and the satellite restarts once idle, once an hour at most (AD-113)
3. STT: Parakeet transcribes audio to French text; speech after a wake word it writes as nothing gets « Je n'ai pas compris, tu peux répéter ? » and a follow-up, without the LLM (AD-094)
4. LLM: sends a static system prompt (instructions, family, entity list) + tool definitions + conversation history + a short context message (date/time, timers, music, a ring at the building door) + the transcript
5. If tool_calls → execute each, loop back to LLM with results + tools (up to 3 rounds) until text response
6. Final LLM round formulates natural spoken response from tool results
   - Steps 4-6 past 5 s: « Un petit instant. » meanwhile, by the satellite's media player, which keeps the run open, or the app's `wait` message (AD-079)
7. TTS: Phonon makes FLAC (ffmpeg) on the CPU, which the satellite plays while it is made (`/tts/stream/`, heard ~0.3 s after the text, AD-104), via announcement API with `start_conversation=True`
8. ESP automatically starts listening for follow-up (no wake word needed)
9. If no speech within 5s, or a follow-up in another language than the conversation's (AD-093) → conversation ends. If `end_conversation` tool was called → no follow-up.

## Files

- `voice_server.py`: Main orchestrator: ESP connection, VAD, pipeline, signal handling, function execution
- `llm.py`: LLM integration: chat completion (a budget hit is a loop past the answer, AD-080, but several calls cut get twice the room, AD-126), tool definitions
- `vad.py`: End of speech by Silero VAD, for the satellite's recordings and the phone's; a burst under 4 frames is no speech (AD-092); after a wake word, speech too quiet for it, heard amplified (AD-113); a request that stops mid-sentence, listened to on (AD-116)
- `language.py`: A transcript's language when fastText's `lid.176` (in `lid/`, CC-BY-SA, `lid/NOTICE.md`) is sure of it: a follow-up in another than its conversation's, and not French, is no request (AD-093, AD-119)
- `recordings.py`: Each voice request kept as WAV + JSON (transcript, reply, tool calls, timings) for 90 days, root-only; a satellite's, its wake word's channel beside it (`….ch1.wav`, AD-113)

## Design

- **Households** (`sites.py`, AD-128): a household owns its sites and all that is not a site's: web key, `config.local.json`, accounts (Spotify, Immich, calendar), exchanges, pushes, timers' file, recordings. `SITES` is the first's, its files beside the code; `HOUSEHOLDS` adds others, theirs in `households/<name>/`. Read these from the server (`server.calendar_client`…): they are the active site's household's, None for what it has not. A request reaches `server.sites`; `server.every_site`, every household's, is only for what the server does for each, in `_each_site()`. A new file, account or cache belongs to `Household` or `Site`, never to the server or a module. `_at` raises on another household's site, and a call naming a home its household has not gets « cette maison est inconnue ici » (`_home_out_of_reach`).
- **Sites** (`sites.py`): one server for several homes, each with its satellite, Home Assistant, TTS URL, conversation, timers and last speaker. The ESP handlers are bound to their site, and a voice request activates it; the other state (`ha_client`, `conversation`…) is read from the active site. Each has its own voice state (`Site.voice`): two satellites may be heard at once (AD-128). Text requests take an optional `"site"`; without one, a request through Funnel from a home's internet address (`PUBLIC_HOST`) serves that home. `lock`, `unlock`, `arm_alarm`, `disarm_alarm`, `set_heating`, `vacuum`, `open_building_door`, `get_state` and `get_sensor` may name another home of the household (`home`, or its name in the entity, room or query): the call runs serving that home (`_at`), the request's own restored after (AD-068, AD-071, AD-083, AD-111).
- **Multi-round tool loop**: LLM can return tool_calls across multiple rounds (max 3). After executing tools, results are sent back with tools still available so the LLM can make additional calls; a call already run in an earlier round of the turn reuses its result, but a `cancel_timer`, which cancels another timer each time (AD-126), and a round whose only call is `end_conversation` gets no second round. A reply that claims an action with no call behind it is challenged once (AD-078), and so is one that promises to act or to try again after a call that failed, the turn ending with it; a promise that comes back is left out of the reply (AD-133). A `turn_on` or `turn_off` on one device HA says is already so is sent, its result « … était déjà éteint selon Home Assistant » (AD-102). Tool calls and follow-up flags of a request live in a per-request object (`_Request`, ContextVar), so concurrent requests stay apart.
- **Conversation history**: per site and per device (the satellite, each browser of the web app by its id, AD-061), last 5 exchanges with their tool calls and results (capped), expires after 10 min inactivity (`CONVERSATION_TIMEOUT`). The tests keep a conversation of their own (`Site.tests`) and never read, extend or end the live one; `/api/reset-conversation` clears only theirs (AD-047): dry runs, and the requests sent from this machine itself (loopback, not through Funnel: a development session's `curl localhost:8888/api/send`), which act for real (AD-100). Their log lines start with `[dry run]` or `[test]`, the exchange log says `test` (« Essai » in the app), and the nightly review leaves them out (AD-085, AD-100), as it does the lines of another household, `[household <name>]` (AD-128).
- **What changes is read again** (AD-132): once the history holds a state, a measure or the weather (`_READINGS`), the context message says to read it again when asked again: the model otherwise repeats the first answer. Not in the system prompt, where the same sentence sent « ouvre à la personne qui sonne » to the other home.
- **Static system prompt**: date/time, timers, music and a ring at the building door (AD-111) go in a context message just before the request, not in the system prompt, so that Ollama reuses its prompt cache (a new minute re-read ~3.6K tokens, ~1.9 s). The server pins the model with a native `keep_alive: -1` at each request. A wake word, or the phone's microphone, has the model read the request's system prompt and history while the request is spoken (`warm_llm`), loading it first if it had been unloaded: a first request then waited 7 to 15 s for the LLM (AD-073). No job unloads it since charras's second card (2026-10-25): ddmr's OCR, which did, runs on the bottom card. A restart of charras (the nightly updates') or of Ollama empties it: every minute, between requests, the server asks Ollama whether it still has the model, and loads it again with its prompt read (`_keep_llm_resident`, AD-101).
- **Continuous conversation**: after TTS playback, ESP starts listening for follow-up without wake word. 500ms audio skip avoids TTS echo. `end_conversation` tool lets the LLM end cleanly on "merci", "bonne nuit", etc. A follow-up that fastText (`language.py`) is sure is in another language than the conversation's (French, unless its wake-word request was surely another) is the room talking: no LLM, the conversation ends quietly, logged « [Autre langue] » (AD-093); the app's too. A follow-up in French is always a request (AD-119).
- **Ducking**: from wake word to transcription, the HA speakers playing at the site are turned down to a fifth of their volume (the Voice PE ducks only its own speaker), and back up once the request is heard; the media tools wait for it, so that « monte le son » starts from their real volume (AD-049).
