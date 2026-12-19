# Changelog

## Unreleased

New PRs add their user-facing change here, under New, Changed or Fixed.

New:
- `clipwright` with no arguments in a terminal (or `clipwright menu`) opens a menu: make clips, watch a folder, the review page, the MCP setup and the help, with every flag as a setting, the command line shown before it runs, and the last settings remembered. Arrow keys or numbers, and Ctrl+C backs out without a traceback (#270, #222)
- `--explain` writes `<video>_explain.html` next to the clips: loudness, motion, speech and scene cuts on one timeline with the picked clips shaded (#139, #140). Each lane shows its min and max, and the z-score lanes a line at 0 (#214). Re-timing a clip redraws it (#202, #203). Stretches where no clip starts because nothing happens are hatched in the score lane with the reason, instead of just leaving a gap (#207). The last start times, where no clip of `--min` seconds (with `--jumpcut`, of `--min` seconds of sound) fits before the end, are a lighter band of their own with that reason (#266)
- `--explain` from the review page ("Explain the picks", and a "why these clips" link on the run) and the MCP `make_clips` tool, whose result has the report's path (#212, #213, #215)
- The MCP `make_clips` and `rerender_clip` tools describe each argument and the values it takes, built from the same lists the CLI uses (#200)
- `--keywords`: windows where the given words are said score higher, in the CLI, `serve` and the MCP server (#119, #120), with a keywords box on the review page (#189). A keyword ending in `*` matches as a prefix (#190)
- Motion scoring: windows where a lot moves on screen score higher (#138), and scene cuts are scored against the video's own cut rate (#136)
- Analysis cache: loudness, scene cuts, motion and whisper transcripts are reused on the next run of the same video. `--no-cache` skips it (#116, #117, #118)
- A progress bar with a time estimate in the terminal (#130), with progress during scene detection, the audio decode, each clip's encode and the loudness passes (#125, #128, #159, #192), and the follow and speaker analysis (#196)
- Review page: ask for titles and hashtags when starting a run (#109), write or rewrite one clip's title (#111), change a clip's layout (#169, #170), open a clip's post text from its files row (#181), and Back/Forward between jobs (#172)
- A release workflow that publishes to PyPI with trusted publishing (#157)

Changed:
- `clipwright serve` and `clipwright watch` build their options with `build_serve_parser()` and `build_watch_parser()`, so the coming terminal menu (#222) can read every flag from the parsers. Groundwork in `clipwright.menu`: each flag as a setting with its label, group, choices and default, and back to the shortest argv (#269)
- When the best clip sits in the middle of a short video and blocks the room for `-n` clips, the picker now finds the most clips that fit instead of stopping short (a 39s narrated video with `-n 2 --min 15 --max 25` gives 2 clips, not 1). Runs where the best-first pick already makes `-n` are unchanged (#209)
- On long videos the `--explain` lanes show a band between each bin's lowest and highest value under the line, so a pause or a still moment shorter than a bin (7.2s on a 3 hour video) shows, and each lane's printed minimum is the real one. `_explain.json` is version 2 with the bin minimums, and version 1 files still load (#218)
- `--jumpcut` finds pauses over steady background noise (#146), and picks clips by their length after the pauses are cut, from pauses found once for the whole video during analysis (#223, #224). A clip that still comes out under `--min` is lengthened afterwards (#147)
- `--layout follow` reframes on the source's scene cuts instead of panning across them (#149, #150), and `--layout speaker` cuts with the source's camera cuts (#151)
- Covers are rendered from the source with the clip's layout, so they don't carry the burned-in caption (#105, #106, #107), and `--hook` draws the title on the cover too (#173)
- Re-rendering a clip burns its current title in as the hook (#183)
- Long videos are transcribed a window at a time, cut at quiet points (#178, #182), and the audio is decoded as a stream instead of held whole in memory (#158)
- Windows where nothing moves or sounds are left out, and a run says when fewer than `-n` clips are worth keeping instead of padding with a frozen screen (#204, #205)
- A video whose audio track is pure silence (Roblox recordings, muted OBS tracks) skips the loudness passes, about 1.3s a clip, on runs and re-renders (#195). Re-renders of runs from before that go by the analysis cache, which knows the track is silent (#247)
- Scene cuts and motion come from one decode (#137), and a follow or speaker clip's scene cuts are moved onto their real frames in one ffmpeg run instead of one per cut (#216)
- A run renders to temp names, so a stopped run keeps the previous clips (#162)
- A link only waits for another download into the same folder when it's the same video, so `serve` and the MCP server download different videos at the same time (#225)
- Scoring candidate windows is about 5x faster (3.3s to 0.65s on a 3 hour signal) with the same picks: the 95th percentile and the means skip numpy's generic setup (#208)
- The whisper model load and its first download are logged (#127), without huggingface_hub's symlink and token notices (#201)

Fixed:
- A caption word that whisper timed inside the pause before it showed up during the pause. Every word after a pause now starts where its sound does, including one whisper put almost all inside the pause (#258)
- A wrong `--language` or `--model` was only reported once whisper loaded, after the audio decode and the scene scan, and in a folder run once per video. The CLI now checks both against faster-whisper's own lists before opening any video and exits 2, without importing faster-whisper for it. `--language EN` is taken as `en` instead of failing (#256)
- `--encoder` took any value and quietly rendered anything but `h264_nvenc` with libx264, so a typo like `--encoder nvenc` meant a CPU render with no word. It now only takes `auto`, `h264_nvenc` and `libx264`. A forced `h264_nvenc` is test-encoded before the analysis, like `auto` does, and a machine where it can't run (no NVIDIA GPU, a driver too old) stops at once with ffmpeg's reason instead of failing at the first clip (#257)
- When moving a follow or speaker clip's scene cuts onto their real frames failed, the reframes stayed up to 0.1s off the cuts with nothing said. The run log now says how many cuts it couldn't place (#219)
- Speech clips came out around -15 LUFS instead of -14: the gain corrections crept up on the limiter and ran out of passes. They now step along the measured slope and land within 0.5 dB in four passes on the TTS test clips (#198)
- Clips were picked from the end of the audio track when it runs on past the last frame (#193)
- A failed single-video run printed a Python traceback instead of an error line (#194)
- `--hook --no-captions` made clips with no hook and said nothing: the hook's title comes from the transcript. It now prints a warning before the run starts (#261)
- Ctrl+C during a run printed a KeyboardInterrupt traceback. It now prints `stopped` and exits 130, and in folder mode stops the whole batch (#197). A stopped folder run with `--json` still prints its summary of what finished, with `"stopped"` set to the video it stopped at, or null when it stopped between videos (#249)
- A cancelled MCP call ran to the end and held up the next one (#161)
- A cancelled MCP call still sent the `--pick` request, and the review page and progress bar sat on a finished transcribe stage while it ran; it's now its own `pick` stage (#227)
- Two processes (`serve` and the MCP server) could download into the same file, or edit the same run folder, at once (#163, #171)
- Starting a run deleted the temp files of a re-render still writing them in the same folder, losing that clip; the run now waits for the re-render to finish first (#226)
- `serve` could hang a thread on a client that never finished its request, and errors sent before reading the body broke the connection on Windows (#110, #179)
- A client sending its request line and headers a byte at a time could still hold a `serve` thread forever; they now get 10s in all, like the body (#187)
- Writing a title on the review page blocked Keep/Drop and re-renders of the other clips while the AI answered (#180)
- Review page cards were always 9:16, whatever the run's frame (#104)
- The review page offered the speaker layout on installs without OpenCV, and only said so after the click. It's now greyed out in the form and on the cards, with the install line as its tooltip (#234, #176)
- Two renders into one folder of clips from a video with spaces or brackets in its name shared one temp subtitle file, so one could burn in the other's captions; and that temp file was left behind when the loudness pass or the follow/speaker analysis failed (#232)
- Transcripts cached by an older clipwright stayed in `<video>.clipwright.json` for good after a change to how words are timed, about 300 kB per hour of talking. Saving a transcript now drops them (#259)

## 0.3.0

New:
- `--aspect 9:16|1:1|4:5|16:9`, and `--platform youtube`, `x` and `linkedin` presets with their own default frame (#98)
- `--pick claude|ollama|openai`: an AI rates the transcripts of the best candidate moments and the final pick blends its rating with the signal score (#99)
- `openai` backend for `--pick` and `--copy`: LM Studio by default, or any OpenAI-compatible API via `CLIPWRIGHT_OPENAI_URL` (#99)
- `--caption-style bold|clean|boxed|pop|minimal` (#100)
- `--hook`: a title at the top for the first 3 seconds, from the AI title or the clip's first sentence (#100)
- Give a folder instead of a file to clip every video in it (#101)
- `--copy` also saves `<name>_clipNN.txt` with the post text, ready to paste (#101)
- `--json` for scripts and agents (#101)
- Dockerfile, an agent skill in `skills/clipwright`, and a Windows CI job

Changed:
- `--copy-model` no longer defaults to `llama3.2` for every backend; Ollama still falls back to it

## 0.2.0

- Renamed from auto-shorts to clipwright (the `autoshorts` command still works)
- Speaker layout, folder watcher, MCP server with progress, link downloads, `.srt` and cover per clip, `--copy`, `--jumpcut`, `--platform`, the review page with trim, keep/drop and per-clip layout

## 0.1.0

- First version: signal-based clip picking, blur/crop/follow/fit layouts, word-by-word captions, loudness normalisation
