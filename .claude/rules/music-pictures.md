---
paths:
  - "spotify.py"
  - "images.py"
  - "photos.py"
---

# Music, pictures and photos

## Files

- `spotify.py`: Spotify: go-librespot API, Web API search, and the MP3 stream of go-librespot's PCM FIFO served at `/spotify/stream.mp3`
- `images.py`: Pictures for the web app or a screen: Wikipedia article's lead image, else an Openverse photo; the phone or the screen loads the URL itself
- `photos.py`: The family's photos from Immich (AD-112): found by what they show (smart search), who (named faces), where (Immich's own place names, OpenStreetMap translating) and when (a period as said, read here); served to a screen under `/tts/photos/` by a token for an hour, and the slideshow that shows them there

## Design

- **The first household's accounts** (AD-128): Spotify and Immich are `None` for any other, whose model is offered neither music nor photos; `/spotify/` answers 404 with its key. Pictures go to its own screens.
- **Spotify as a radio station**: go-librespot (separate service) plays into a FIFO; `spotify.py` reads it 10 s ahead of the speakers, pads gaps with silence, encodes MP3 and serves `/spotify/stream.mp3` next to `/tts/`. Speakers (ESP or HA) play that URL, and one that joins gets the 10 s at once: sent at real-time pace, a Google Home stalled 20 s at every start. New music, next, previous and resume go to go-librespot first; the stream drops what it read of the old music, waits at the new one's start for its speaker, which is loaded again; pause pauses the speaker too. go-librespot's events mark where each track starts on the stream, so the track told (model, app, screen) and what next, previous and resume act on are the track heard, not go-librespot's, 10 s ahead (AD-091). One stream, so one speaker at a time. Search results are ranked again on the request's words, number and key (« do mineur » = « C minor »; « numéro 2 » the piece's own number, not « Book 2 »), from up to three searches (as said, as the catalog writes it, composer first), among equals a track the account liked (AD-088), then one by the artist the most results credit, not an upload by « Johann Debussy » (AD-089), and a track named among the liked ones (« celui de Glenn Gould dans mes titres likés ») starts their collection, liked results first (AD-090), and a screen gets the title, artist and cover of what was asked, not updated at each track (AD-057). A track asked over, go-librespot goes on to ones it chooses; meanwhile the context message names the track asked, so that « remets le prélude » finds it again once its turn has left the history (AD-087).
- **The family's photos** (AD-112): `show_photos` searches Immich (charras, :2283) with a read-only key: `query` by its smart search (SigLIP2, French understood), `people` by the names of its faces, `place` by the city, region or country Immich names (« Bretagne » is Brittany, OpenStreetMap's names telling; a resort, the cities within its bounds), `when` as said (« l'été dernier », « Noël 2024 »), read by `photos.period`: gemma put « l'été dernier » a year too early whatever its description said. 20 photos at most, in the order taken. Asked from the app, they show in its conversation (`photos` on the call, `/api/photos/<id>`), the result saying the screen shows them only when named, and the prompt listing the screen apart from the speakers (« écran: Google Home »): « affiche-les sur le Google Home » then casts those same photos (AD-114); from the satellite, or naming the screen, a slideshow on the home's Nest Hub, one every 8 s, its date and place as the Cast title, then the screen let go, or left to whatever HA says plays there since. The screen fetches each by `/tts/photos/<token>.jpg`, which the Paris relay forwards, a token lasting an hour. `slideshow` moves it on, back, pauses or stops it, which the context message offers while it runs; anything else played on the screen ends it.
