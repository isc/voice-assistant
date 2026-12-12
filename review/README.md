# Nightly review

Every night at 3:30 (Paris), Claude Code reads the previous day's interactions, fixes the bugs it is
sure of, and puts the rest as proposals in Ivan's list « À traiter » (home-infra `charras/SETUP.md`
§36), each with a link that opens a Claude Code Desktop session on it (AD-074, AD-124). Then the
model-backed tests run, and a turn that regressed goes in the list too (AD-085). An email only when
the night itself went wrong.

| File | Role |
|---|---|
| `nightly.py` | The run: collect, transcribe again, review, push and deploy, the model's tests, the list, an email if it went wrong |
| `collect.py` | As root: the day's exchanges and recordings merged, the journal, the WAVs |
| `prompt.md` | What Claude is asked: what to look for, what it may fix, how to answer |
| `settings.json` | Claude's permissions: file tools, git without push, the unit tests |
| `voice-assistant-review.{service,timer}` | systemd user units, run as `ivan` |

## What it does

1. `collect.py` (`sudo`, from `/opt/voice-assistant`: never the clone Claude edits) writes into
   `~/.local/state/voice-assistant-review/<day>/` the day's requests (`exchanges.json`'s entries
   merged with `recordings/<day>/*.json`), the journal without the HTTP and streaming noise nor the dry
   runs (the server starts their lines with `[dry run]`: the tests', a development session's), and the WAVs.
   The first household's only: another's lines start with `[household <name>]`, and are dropped, its folder not read,
   unless its `households/<name>/config.local.json` says `"nightly_review": true` (AD-128).
2. Whisper large-v3 (`~/.local/bin/transcrire`) transcribes
   each WAV again, beside Parakeet's transcript; the WAVs are then deleted.
3. Claude (Opus, `claude -p --restricted`, `dontAsk`) works in a clone of `main`
   (`~/.local/share/voice-assistant-review/repo`, reset each night): one commit per obvious fix, with
   its test, three at most; never locks or the building door, access control, secrets, recordings,
   dependencies, firmware, or the assistant's behaviour where it can be discussed. Its answer: a summary, its fixes, its proposals,
   and the open proposals of earlier nights it finds settled since (`resolved`).
4. The script checks the commits: only `*.py`, `*.md` and `static/` outside `review/`, rebased on
   `main`, unit tests passing. Then pushes to `main` and deploys (`git pull` in `/opt`, restart), unless
   go-librespot plays or a timer rings within 10 minutes (the others are saved, AD-127). The server not healthy within 5 minutes: `/opt` goes back to the
   commit it ran, restarted, and the email says so with ⚠️.
5. Before the list, once Claude is done and the deploy over, so that they have the GPU to themselves:
   `test_hard_cases.py` (dry runs on the live server) and `test_scenarios.py` (fake homes, the live
   model), 3 runs each, from `/opt` with its venv: what runs, a fix of the night included. Skipped, and
   said so, unless `/health` says `ok`. Each turn's passes out of 3 go into `<day>/tests.json`, its runs
   into `test_*.jsonl` (the scripts' `-o`), compared with the last nights' (AD-085): a turn
   is flagged when it loses 2 passes, or its last one; one of `UNSTABLE` (`nightly.py`), which moves
   from run to run, only when its fall holds two nights; a turn new tonight is listed as new.
   Also on a night with no request, which gets no review.
6. Ivan's list « À traiter » (`a-traiter`, AD-124), under `voice-assistant/`, the job named
   « Assistant vocal », expected every 28 hours (past that, the list says the job is quiet):
   - `proposition/<id>`: each proposal, its cause, facts and leads, and « Relancer dans Claude Code »,
     ouvrir-claude (home-infra `charras/SETUP.md` §27) on its brief, `<day>/proposals/<n>-<slug>.md`.
     The id is its title's slug, or the one Claude takes up again: `previous.md` lists the proposals
     still open, by id, and Claude gives one back with new facts, or in `resolved` once settled, or
     says nothing and it stays. One `a-traiter ouvrir` per proposal of the night, one `fermer` with
     Claude's reason per one settled, never a `synchro`: a proposal stays until Ivan answers it or a
     review finds it settled, whatever the nights without a review.
   - `regression/<test>/<turn>`: a turn flagged as above, which stays while it is still down against
     the passes it fell from (`regressed` in `tests.json`, carried from night to night), with a brief
     for a session to look into it. `synchro` for each test that ran to its end.
   - `nuit/…`: what went wrong in the run itself: the review failed (`revue`), fixes not pushed
     (`corrections`), the live server behind `main` (`deploiement`: not deployed, rolled back, or
     anyone's commit left undeployed), the tests not run or not to their end (`tests`). `synchro`
     every night: each closes the next night that doesn't see it.
   What was sent is kept in `<day>/a-traiter.json`. The fixes pushed and deployed wait for nothing
   from Ivan: not in the list.
7. One email from `assistant-vocal@arabesque.app` (Resend key `voice-assistant-review`, send only,
   `~/.config/voice-assistant-review/resend-api-key`), **only when the night went wrong** (⚠️: the
   review failed, fixes not pushed or the deploy rolled back, a test that did not run to its end), or
   with `FORCE_SEND=1`: the summary, the fixes, the proposals' titles pointing to the list, the
   tests. Everything else reaches Ivan through the list, which `rapport-github`'s morning email sums
   up.

Each day's folder keeps `interactions.json`, `journal.log`, `claude.json` (Claude's full answer),
`review.json`, `proposals/`, `tests.json` (each turn's passes, the commit, the model),
`test_hard_cases.jsonl`, `test_scenarios.jsonl` (each run of each turn), `a-traiter.json` (what the
list was given) and, on a night that sent one, `email.html`. The next nights read `review.json` of the
last 30 to not propose the same thing again, and `regressed` of the last `tests.json`.

## Install

```bash
ln -sf /opt/voice-assistant/review/voice-assistant-review.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now voice-assistant-review.timer
```

Whisper runs on the GPU only when the unit names a card in `CUDA_VISIBLE_DEVICES`, else on the CPU:
left to itself, CUDA would take the first card, Ollama's and the voice server's. On charras, a
drop-in gives it the bottom card (home-infra `charras/SETUP.md` §23).

`ivan` needs `sudo` without a password (collect, deploy), `gh` logged in (push), and `claude-auto`
(home-infra `charras/claude-auto`): Claude Code on the one-year token of charras's unattended jobs,
since Ivan's own login ends about four weeks after each `/login`.

## Run by hand

```bash
/opt/voice-assistant/review/nightly.py 2026-10-20               # that day, pushes and deploys
NO_DEPLOY=1 FORCE_SEND=1 /opt/voice-assistant/review/nightly.py # yesterday, nothing pushed, always an email
/opt/voice-assistant/review/nightly.py --tests                  # the model's tests alone, into yesterday's folder
journalctl --user -u voice-assistant-review                    # last runs
```
