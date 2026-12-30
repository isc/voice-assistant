#!/usr/bin/env python3
"""The nightly review: Claude reads yesterday's interactions, fixes obvious bugs, puts the rest in Ivan's list.

What it does, step by step: review/README.md (AD-074, AD-124).

  review/nightly.py [YYYY-MM-DD]     review that day (default: yesterday, Paris time), then the model's tests
  review/nightly.py --tests [day]    the model's tests alone, kept in that day's folder
  FORCE_SEND=1 NO_DEPLOY=1 ...       email even when there's nothing; push and deploy nothing
"""
import datetime
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
LIVE = Path("/opt/voice-assistant")
# charras's one-year token for unattended jobs, not Ivan's login, which ends about four weeks after each
# /login (home-infra charras/claude-auto)
CLAUDE = Path.home() / ".local/bin/claude-auto"
TRANSCRIBE = Path.home() / ".local/bin/transcrire"
MODEL = "opus"  # Claude Code's alias, the current Opus: a full ID stays behind at each release
TIMEOUT = 40 * 60
CONFIG = Path.home() / ".config/voice-assistant-review"
CLONE = Path.home() / ".local/share/voice-assistant-review/repo"
STATE = Path.home() / ".local/state/voice-assistant-review"
REPO_URL = "https://github.com/isc/voice-assistant"
FROM = "Assistant vocal <assistant-vocal@arabesque.app>"
TO = "ivan.schneider@hey.com"
PARIS = ZoneInfo("Europe/Paris")
# Ivan's list « À traiter » (home-infra charras/SETUP.md §36), where what the night wants from him goes (AD-124):
# its keys under PREFIX, the job's name on its page, and how long a silence it takes before it says the job is
# quiet (a night's run ends between 3:35 and 5:00)
A_TRAITER = "/usr/local/bin/a-traiter"
PREFIX = "voice-assistant"
PROPOSALS = f"{PREFIX}/proposition"
JOB = {"nom": "Assistant vocal", "attendu_h": 28}
LIST_PAGE = "https://charras-server.tailcef78d.ts.net/a-traiter/"
# A subject's brief opens a Desktop session in ~/Code/<this folder>, through the list's « Relancer dans Claude
# Code » (ouvrir-claude, home-infra charras/SETUP.md §27): the one way, HEY not following a claude:// link
FOLDER = "voice-assistant"
# What a nightly fix may touch: the server's top-level code and docs, its web app; never this loop, the
# dependencies, the scripts or the firmware. The topics it must leave alone (locks, access control…) live
# in files it may touch: those limits are the prompt's alone.
ALLOWED = re.compile(r"[\w-]+\.(py|md)|static/[\w./-]+")
SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "fixes": {"type": "array", "items": {"type": "string"}},
        # The facts and the leads as lists, which the list shows as bullets: a paragraph is unreadable on a phone.
        # id: an open proposal's, taken up again (previous.md)
        "proposals": {"type": "array", "items": {
            "type": "object",
            "properties": {
                **{k: {"type": "string"} for k in ("id", "title", "cause", "brief")},
                **{k: {"type": "array", "items": {"type": "string"}} for k in ("facts", "leads")},
            },
            "required": ["title", "facts", "cause", "leads", "brief"],
        }},
        # The open proposals settled since they were made: they leave Ivan's list
        "resolved": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "why": {"type": "string"}},
            "required": ["id", "why"],
        }},
    },
    "required": ["summary", "fixes", "proposals", "resolved"],
})
# The model-backed tests, once the review is done (AD-085): each turn's passes out of TEST_RUNS, kept in
# <day>/tests.json and compared with the nights before
TESTS = {"test_hard_cases.py": "cas difficiles", "test_scenarios.py": "scénarios"}
TEST_RUNS = 3
TEST_TIMEOUT = 30 * 60
# Turns that move from one pass to the next with nothing changed: flagged only once their fall has held two
# nights. A case's name stands for all its turns, « case · request » for one
UNSTABLE = {
    "AD-062 Femme les volets",  # closed them in the evening, opened them in the morning (AD-082)
    "AD-080 Bonne nuit",  # end_conversation 1/3, 3/3, 0/3 (AD-083, AD-084)
    "AD-080 Merci, bonne journée",  # 1/3 on 2026-10-31, 2/3 on 11-03, 3/3 the other nights, the same code (AD-080)
    "AD-077 games room shutter",  # 0/3, then 3/3 (AD-083)
    "AD-075 the setpoint, three turns · Ben normalement il est déjà allumé hein",  # 3 of 5 (AD-082)
    # 6 of 10, 9 and 10 since HA names the screen so; the two turns after it fall with it (AD-084 to AD-086)
    "AD-084 the Sonos back online · Bah mets alors sur le Nest Hub Max.",
    "AD-084 the Sonos back online · Tu peux basculer le son sur la sonos, normalement elle est connectée maintenant.",
    "AD-084 the Sonos back online · Oui, vas-y.",
}


def run(*cmd, cwd=None, check=True, timeout=600, input=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=check, timeout=timeout, input=input)


def git(*args, check=True):
    return run("git", "-C", str(CLONE), *args, check=check)


def commits_since(ref):
    return git("log", "--reverse", "--format=%H %s", f"{ref}..HEAD").stdout.splitlines()


def collect(day, out):
    """The day's data into out; returns the interactions, each with Whisper's transcript of its audio."""
    run("sudo", "-n", "/usr/bin/python3", str(HERE / "collect.py"), day, str(out), os.environ["USER"])
    interactions = json.loads((out / "interactions.json").read_text())
    wavs = sorted((out / "audio").glob("*.wav"))
    if wavs:
        # On the GPU only when the unit names a card (charras: the bottom one, home-infra charras/SETUP.md
        # §23); left to itself, CUDA takes the first, Ollama's and the voice server's (AD-053)
        cpu = [] if os.environ.get("CUDA_VISIBLE_DEVICES") else ["--cpu"]
        try:
            done = run(str(TRANSCRIBE), *cpu, *map(str, wavs), timeout=1800)
        except (subprocess.SubprocessError, OSError) as ex:  # reviewed without it, the voices deleted all the same
            print(f"Whisper : {ex} {getattr(ex, 'stderr', None) or ''}", file=sys.stderr)
            shutil.rmtree(out / "audio")
            return interactions
        print(done.stderr.strip(), file=sys.stderr)  # the device it ran on, and how long
        lines = done.stdout.splitlines()
        # One line per file, in order, each after a « == file » line when there are several
        texts = lines if len(wavs) == 1 else lines[1::2]
        heard = {f"{day}/{wav.name}": text.strip() for wav, text in zip(wavs, texts)}
        for entry in interactions:
            if entry.get("audio") in heard:
                entry["whisper"] = heard[entry["audio"]]
        (out / "interactions.json").write_text(json.dumps(interactions, ensure_ascii=False, indent=1))
    shutil.rmtree(out / "audio")
    return interactions


def previous(day, still_open):
    """What earlier reviews fixed or proposed, the last 30 days, for Claude not to say it again; then the proposals
    still open in Ivan's list, by id, for it to take one up again or say it is settled."""
    lines = []
    for past in sorted(STATE.glob("20*-*-*"))[-30:]:
        try:
            answer = json.loads((past / "review.json").read_text())
        except (OSError, ValueError):
            continue
        if past.name == day:
            continue
        lines += [f"- {past.name}, corrigé : {fix}" for fix in answer.get("fixes", [])]
        lines += [f"- {past.name}, proposé : {p['title']}" for p in answer.get("proposals", [])]
    lines = (lines or ["(aucune revue précédente)"]) + ["", "## Propositions encore ouvertes dans la liste d'Ivan", ""]
    if still_open is None:
        lines.append("(la liste n'a pas pu être lue)")
    elif not still_open:
        lines.append("(aucune)")
    for key, subject in (still_open or {}).items():
        fiche = (subject.get("claude") or {}).get("fiche", "aucune")
        lines.append(f"- `{key}`, depuis le {subject['ouvert_le'][:10]} : {subject['titre']} (fiche : {fiche})")
    return "\n".join(lines)


# ------------------------------------------------------------------------- Ivan's list « À traiter » (AD-124)


def a_traiter(*args, data=None):
    """a-traiter's output, or None when it failed: the night goes on, and says so in its journal."""
    try:
        done = run(A_TRAITER, *args, check=False, timeout=60,
                   input=None if data is None else json.dumps(data, ensure_ascii=False))
    except (OSError, subprocess.TimeoutExpired) as ex:
        print(f"a-traiter {args[0]} : {ex}", file=sys.stderr)
        return None
    if done.returncode:
        print(f"a-traiter {args[0]} : {done.stderr.strip()}", file=sys.stderr)
        return None
    return done.stdout


def listed():
    """The proposals the list still has, closed ones left out, by id; None when it can't be read. Hidden ones
    (« plus tard », « ignorer ») are in: they still wait for Ivan."""
    try:
        subjects = json.loads(a_traiter("liste", "--json", "--tout"))["sujets"]
    except (TypeError, ValueError, KeyError):
        return None
    return {key.removeprefix(PROPOSALS + "/"): s for key, s in subjects.items()
            if key.startswith(PROPOSALS + "/") and s.get("etat") not in ("fait", "regle")}


def key_of(text):
    """A list key's segment for text: readable, and unique however much the slug cuts."""
    return f"{slug(text, 50)}-{hashlib.sha1(text.encode()).hexdigest()[:6]}".lstrip("-")


def bullets(lines):
    return "\n".join(f"- {line}" for line in lines)


def sync_proposals(review):
    """Tonight's proposals opened or updated one by one, the ones Claude found settled closed with its reason: what
    the list was told. Not a synchro, which would close every earlier one not proposed again tonight; they stay
    until Ivan answers them or a review finds them settled."""
    opened = []
    for p in review["proposals"]:
        detail = f"{p['cause']}\n{bullets(p['facts'])}\n\nPistes :\n{bullets(p['leads'])}"  # the cause shows, the rest folds
        a_traiter("ouvrir", f"{PROPOSALS}/{p['id']}", "--titre", p["title"], "--detail", detail,
                  "--claude", FOLDER, p["fiche"])
        opened.append({"cle": p["id"], "titre": p["title"], "detail": detail, "fiche": p["fiche"]})
    for settled in review["resolved"]:
        a_traiter("fermer", f"{PROPOSALS}/{settled['id']}", "--pourquoi", f"la revue de nuit : {settled['why']}")
    return {"ouverts": opened, "fermes": review["resolved"]}


def synchro(prefix, subjects):
    """Everything the night sees under prefix: the list closes what is not in it. What it was told."""
    data = {**JOB, "sujets": subjects}
    a_traiter("synchro", prefix, data=data)
    return data


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def reset_clone():
    if not (CLONE / ".git").exists():
        CLONE.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--quiet", REPO_URL, str(CLONE))
    git("fetch", "--quiet", "origin")
    git("checkout", "--quiet", "--force", "-B", "main", "origin/main")
    git("clean", "-ffdxq")
    return git("rev-parse", "HEAD").stdout.strip()


def claude(day, out):
    """Claude's review: its answer (structured_output) and session id, or an error string."""
    prompt = (HERE / "prompt.md").read_text().format(day=day, data=out)
    cmd = [str(CLAUDE), "-p", "--model", MODEL, "--restricted", "--tools", "Bash,Read,Grep,Glob,Edit,Write",
           "--settings", str(HERE / "settings.json"), "--permission-mode", "dontAsk", "--strict-mcp-config",
           "--add-dir", str(out), "--output-format", "json", "--json-schema", SCHEMA,
           "--append-system-prompt", "You run unattended from a timer: nobody can approve a refused command, "
           "so don't retry it, find another way. One plain command per Bash call, run in the working "
           "directory, without cd, git -C, shell variables, pipes or redirections."]
    env = {**os.environ, "ENABLE_CLAUDEAI_MCP_SERVERS": "false"}
    env.pop("CLAUDECODE", None)
    try:
        result = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=CLONE, env=env,
                                timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"Claude n'a pas fini en {TIMEOUT // 60} min."
    (out / "claude.json").write_text(result.stdout)
    try:
        answer = json.loads(result.stdout)
    except ValueError:
        answer = {}
    review = answer.get("structured_output")
    if result.returncode or answer.get("is_error") or not review:
        return None, (answer.get("result") or result.stderr or result.stdout).strip()[-1500:]
    review["session_id"] = answer.get("session_id")
    review["cost"] = answer.get("total_cost_usd")
    for denial in answer.get("permission_denials") or []:
        print(f"refusé : {denial.get('tool_input', {}).get('command') or denial}", file=sys.stderr)
    return review, None


def get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as answer:
            return json.load(answer)
    except (OSError, ValueError):
        return None


def health():
    return get_json("http://localhost:8888/health")


def busy():
    """Why the server can't restart now, or None: a restart cuts the Spotify stream it serves (radios
    play from their own servers), and a timer ringing meanwhile; the others are saved, armed again at start
    (AD-127)."""
    music = get_json("http://127.0.0.1:3678/status") or {}
    if music and not music.get("stopped") and not music.get("paused"):
        return "de la musique passe"
    state = health()
    if state is None:
        return "le serveur ne répond pas"
    # A server from before AD-127 says no next_timer, and loses every timer at a restart
    if state.get("timers") and (state.get("next_timer") or 0) < 600:
        return "un minuteur sonne dans moins de 10 minutes"


@dataclass
class Shipped:
    commits: list = field(default_factory=list)
    pushed: bool = False
    warning: bool = False
    notes: list = field(default_factory=list)


def ship(base):
    """Check, push and deploy Claude's commits."""
    commits = commits_since(base)
    if not commits:
        return Shipped()
    outside = [f for f in git("diff", "--name-only", base, "HEAD").stdout.splitlines() if not ALLOWED.fullmatch(f)]
    if outside:
        return Shipped(commits, warning=True, notes=[
            f"⚠️ Pas poussé : ces commits touchent {', '.join(outside)}, hors de ce qu'une nuit peut changer."])
    # What Claude left uncommitted, stopped at its time limit: a rebase refuses it, told as a conflict
    git("reset", "--quiet", "--hard")
    # main may have moved during the review
    git("fetch", "--quiet", "origin")
    if git("rebase", "--quiet", "origin/main", check=False).returncode:
        git("rebase", "--abort", check=False)
        return Shipped(commits, warning=True, notes=["⚠️ Pas poussé : conflit avec `main`."])
    commits = commits_since("origin/main")
    tests = run(str(LIVE / "venv/bin/python"), "-m", "unittest", "test_unit", cwd=CLONE, check=False)
    if tests.returncode:
        return Shipped(commits, warning=True, notes=[
            f"⚠️ Pas poussé : les tests échouent.\n\n```\n{tests.stderr[-1500:]}\n```"])
    if os.environ.get("NO_DEPLOY") == "1":
        return Shipped(commits, notes=["Pas poussé (NO_DEPLOY)."])
    git("push", "--quiet", "origin", "HEAD:main")
    shipped = Shipped(commits, pushed=True, notes=["Poussé sur `main`."])
    reason = busy()
    if reason:
        shipped.notes.append(f"Pas déployé : {reason}. À faire : `sudo git -C /opt/voice-assistant pull` "
                             "puis `sudo systemctl restart voice-assistant`.")
        return shipped
    deployed = live_head()
    run("sudo", "-n", "git", "-C", str(LIVE), "pull", "--quiet", "--ff-only")
    if restart():
        shipped.notes.append("Déployé, le serveur a redémarré sans erreur.")
        return shipped
    run("sudo", "-n", "git", "-C", str(LIVE), "reset", "--quiet", "--hard", deployed)
    back = "il tourne à nouveau" if restart() else "il ne répond toujours pas, à voir d'urgence"
    shipped.warning = True
    shipped.notes.append(f"⚠️ Déployé, mais le serveur n'a pas redémarré : /opt revenu à {deployed[:7]}, {back}. "
                         "Les commits restent sur `main` : à annuler ou à corriger.")
    return shipped


def live_head():
    return run("sudo", "-n", "git", "-C", str(LIVE), "rev-parse", "HEAD").stdout.strip()  # root-owned


def restart():
    """Restart the server; whether it is healthy within 5 minutes."""
    run("sudo", "-n", "systemctl", "restart", "voice-assistant")
    return wait_healthy()


def wait_healthy(seconds=300):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        state = health()
        if state and state.get("status") in ("ok", "degraded"):
            return True
        time.sleep(5)
    return False


def test_nights(day):
    """The tests.json of the last nights before day's, oldest first."""
    nights = []
    for past in [past for past in sorted(STATE.glob("20*-*-*")) if past.name < day][-7:]:
        try:
            nights.append(json.loads((past / "tests.json").read_text()))
        except (OSError, ValueError):
            pass
    return nights


def fell(before, now):
    """Two passes lost, or the last one."""
    return before - now >= 2 or now == 0 < before


def compare(earlier, tonight, unstable=UNSTABLE):
    """Tonight's passes per turn against the nights before, oldest first: the turns that regressed, each with its
    passes from the night it is compared with to tonight, and the turns new tonight. A turn is compared with the
    last night that ran it; an unstable one is flagged when it fell that night and is still down tonight, both
    against the night before."""
    regressed, new = {}, {}
    for key, now in tonight.items():
        past = [night[key] for night in earlier if key in night]
        shaky = key in unstable or key.partition(" · ")[0] in unstable
        if not past:
            new[key] = now
        elif not shaky:
            if fell(past[-1], now):
                regressed[key] = [past[-1], now]
        elif len(past) > 1 and fell(past[-2], past[-1]) and fell(past[-2], now):
            regressed[key] = [*past[-2:], now]
    return regressed, new


def scores_of(turns):
    """A test's turns, as its -o option writes them: each turn's passes by « case · request », the model, and each
    failed turn's first failure."""
    scores, failures, model = {}, {}, None
    for turn in turns:
        key = f"{turn.get('case') or turn['scenario']} · {turn['text']}"
        scores[key] = scores.get(key, 0) + turn["pass"]
        model = turn["model"]
        if not turn["pass"]:
            failures.setdefault(key, turn)
    return scores, model, failures


def clip(text, length=150):
    return text if len(text) <= length else text[:length].rsplit(" ", 1)[0] + "…"


def failure(turn):
    """A failed turn, one line each: what was expected, the calls, the reply."""
    if "error" in turn:
        return [f"Erreur : {clip(turn['error'], 300)}"]

    def call(name, args, *_):
        args = ", ".join(f"{k}={v}" for k, v in args.items()) if isinstance(args, dict) else args
        return f"{name}({args})"

    calls = ", ".join(call(*c) for c in turn["calls"]) or "aucun appel"
    return [f"Attendu : {turn['expect']}", f"Obtenu : {calls}", f"Réponse : « {clip(turn['response'])} »"]


def new_turns(new):
    """The turns new tonight, in a line: how many, their decisions, and only those not passed every run."""
    decisions = dict.fromkeys(re.match(r"AD-\d+|[^·]+", key).group().strip() for key in new)
    missed = {key: passes for key, passes in new.items() if passes < TEST_RUNS}
    line = f"**Nouveaux** : {len(new)} tour{'s' * (len(new) > 1)} ({', '.join(decisions)}), "
    if not missed:
        return line + f"{'tous réussis' if len(new) > 1 else 'réussi'} {TEST_RUNS} fois sur {TEST_RUNS}."
    return line + f"{len(new) - len(missed)} réussis {TEST_RUNS} fois sur {TEST_RUNS}, sauf :\n\n" + "\n".join(
        f"- {key} : {passes}/{TEST_RUNS}" for key, passes in missed.items())


@dataclass
class Tested:
    notes: list = field(default_factory=list)
    failed: bool = False
    regressed: dict = field(default_factory=dict)  # tonight's, as compare gives them
    failures: dict = field(default_factory=dict)  # each failed turn's first failure
    night: dict = field(default_factory=dict)  # tests.json
    ran: dict = field(default_factory=dict)  # the scores of each test that ran to its end


def still_down(held, scores, regressed, seen):
    """One test's regressions that Ivan's list keeps (AD-124), by turn: those held from an earlier night whose turn
    is still down against the passes it fell from, then tonight's. Each with those passes and when it was first
    seen; a turn back up, or no longer tested, leaves, and its subject closes."""
    down = {key: r for key, r in held.items() if key in scores and fell(r["before"], scores[key])}
    for key, history in regressed.items():
        if key in scores:
            down.setdefault(key, {"before": history[0], "vu": seen})
    return down


def tests(day, out):
    """The model-backed tests, after the review and its deploy so that the GPU is theirs (AD-085): each turn's
    passes into tests.json, compared with the nights before."""
    state = health()
    status = state.get("status") if state else None
    if status != "ok":
        why = {None: "le serveur ne répond pas", "degraded": "un modèle tourne sur le CPU"}
        return Tested([f"Pas lancés : {why.get(status, f'le serveur dit « {status} »')}."])
    tested, totals = Tested(), []
    night = tested.night = {"commit": live_head(), "runs": TEST_RUNS, "scores": {}}
    for name, label in TESTS.items():
        turns = out / f"{Path(name).stem}.jsonl"
        turns.unlink(missing_ok=True)  # -o appends
        try:
            result = run(str(LIVE / "venv/bin/python"), name, "-n", str(TEST_RUNS), "-o", str(turns),
                         cwd=LIVE, check=False, timeout=TEST_TIMEOUT)
            output = (result.stderr or result.stdout).strip()[-1500:]
            problem = f"a échoué :\n\n```\n{output}\n```" if result.returncode else None
        except subprocess.TimeoutExpired:
            problem = f"n'a pas fini en {TEST_TIMEOUT // 60} min."
        if problem:
            tested.failed = True
            tested.notes.append(f"⚠️ `{name}` {problem}")
            continue
        scores, night["model"], failed = scores_of(map(json.loads, turns.read_text().splitlines()))
        night["scores"].update(scores)
        tested.ran[name] = scores
        tested.failures.update(failed)
        totals.append(f"{label} {sum(scores.values())}/{len(scores) * TEST_RUNS}")
    nights = test_nights(day)
    if night["scores"]:
        tested.notes.append(f"{', '.join(totals).capitalize()}. `{night['model']}`, {TEST_RUNS} passages, "
                            f"commit `{night['commit'][:7]}`.")
        tested.notes += against_earlier(tested, nights)
    # The regressions still down, by test; a test that did not run tonight keeps those it had
    regressed = {name: {} for name in TESTS} | next((n["regressed"] for n in reversed(nights) if "regressed" in n), {})
    seen = now_iso()
    for name, scores in tested.ran.items():
        regressed[name] = still_down(regressed[name], scores, tested.regressed, seen)
    night["regressed"] = regressed
    (out / "tests.json").write_text(json.dumps(night, ensure_ascii=False, indent=1) + "\n")
    return tested


def against_earlier(tested, nights):
    """Tonight's tests against the nights before: the email's notes; tested keeps the regressions."""
    night, failures = tested.night, tested.failures
    earlier = [past for past in nights if past.get("scores")]
    if not earlier:
        return ["Première mesure : rien à comparer."]
    notes = []
    if earlier[-1].get("model") != night["model"]:
        notes.append(f"Le modèle a changé depuis la dernière mesure (`{earlier[-1].get('model')}`).")
    regressed, new = compare([past["scores"] for past in earlier], night["scores"])
    tested.regressed = regressed
    items = []
    for key, history in regressed.items():
        case, _, request = key.partition(" · ")
        lines = [f"- **{case}** : {' → '.join(f'{p}/{TEST_RUNS}' for p in history)}"
                 + (" (instable, deux nuits de suite)" if len(history) > 2 else "")]
        lines += [f"« {request} »"] if request else []
        lines += failure(failures[key]) if key in failures else []
        items.append("\n  ".join(lines))
    notes.append("**Régressions**\n\n" + "\n\n".join(items) if items else "Aucune régression.")
    if new:
        notes.append(new_turns(new))
    return notes


def slug(title, length=40):
    """title in a file name or a list key, cut after a whole word."""
    ascii_title = unicodedata.normalize("NFKD", title.lower()).encode("ascii", "ignore").decode()
    words = re.sub(r"[^a-z0-9]+", "-", ascii_title).strip("-")
    return words if len(words) <= length else words[:length + 1].rsplit("-", 1)[0]


def write_briefs(day, out, proposals, taken):
    """Each proposal's brief into proposals/, for its Desktop session to read, and its id in the list: the open one
    Claude took up again, or its title's slug."""
    if proposals:
        (out / "proposals").mkdir(exist_ok=True)
    ids = set()
    for n, proposal in enumerate(proposals, 1):
        pid = proposal.get("id") if proposal.get("id") in taken else slug(proposal["title"]) or f"{day}-{n}"
        while pid in ids:
            pid += "-2"
        ids.add(pid)
        brief = out / "proposals" / f"{n}-{slug(proposal['title'])}.md"
        brief.write_text(f"# {proposal['title']}\n\n{proposal['brief']}\n\nCommence par en discuter avec Ivan, "
                         "avant de coder.\n")
        proposal.update(id=pid, fiche=str(brief))


def report(day, out, interactions, review, error, shipped, tested):
    """The email's Markdown: now sent only for a night that went wrong (AD-124), the rest being in Ivan's list."""
    parts = []
    if error:
        parts.append(f"⚠️ La revue a échoué :\n\n```\n{error}\n```")
    if review:
        parts.append(review["summary"])
    if shipped.commits:
        fixes = "\n".join(f"- {fix}" for fix in review.get("fixes", []))
        # An unpushed commit's link would be a 404
        links = " · ".join((f"[`{sha[:7]}`]({REPO_URL}/commit/{sha})" if shipped.pushed else f"`{sha[:7]}`")
                           + f" {subject}" for sha, subject in (c.split(" ", 1) for c in shipped.commits))
        parts.append("\n\n".join(filter(None, ["## Corrigé", fixes, f"Commits : {links}", "\n".join(shipped.notes)])))
    if review.get("proposals"):
        parts.append("## Propositions, dans la liste « À traiter »\n\n"
                     + bullets(f"[{p['title']}]({LIST_PAGE})" for p in review["proposals"]))
    if tested.notes:
        parts.append("## Tests du modèle\n\n" + "\n\n".join(tested.notes))
    stats = f"{len(interactions)} requêtes"
    if review.get("cost") is not None:
        stats += f", revue {review['cost']:.2f} $"
    footer = f"voice-assistant-review sur charras, journée du {day} ({stats}) · données : {out} · liste : {LIST_PAGE}"
    if review.get("session_id"):
        footer += f" · reprendre la revue : cd {CLONE} && claude --resume {review['session_id']}"
    footer += " · arrêter : systemctl --user disable --now voice-assistant-review.timer"
    return "\n\n".join(parts), footer


def to_html(markdown):
    # Here, not at the top: test_unit.py imports this file with the server's venv, which may not have it
    from markdown_it import MarkdownIt  # python3-markdown-it

    return MarkdownIt("commonmark", {"breaks": True, "html": False}).render(markdown)


def send(subject, text, body):
    key = (CONFIG / "resend-api-key").read_text().strip()
    request = urllib.request.Request("https://api.resend.com/emails", json.dumps(
        {"from": FROM, "to": [TO], "subject": subject, "text": text, "html": body}).encode(),
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "voice-assistant-review"})
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            return json.load(answer)["id"]
    except urllib.error.HTTPError as ex:
        sys.exit(f"Resend a refusé l'email : {ex.code} {ex.read().decode(errors='replace')}")


def review_day(day, out):
    """Claude's review of the day, its fixes shipped: the review, an error, what was shipped."""
    still_open = listed()
    (out / "previous.md").write_text(previous(day, still_open) + "\n")
    base = reset_clone()
    review, error = claude(day, out)
    if review:
        write_briefs(day, out, review["proposals"], still_open or {})
        review["resolved"] = [r for r in review.get("resolved", []) if r["id"] in (still_open or {})]
        (out / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1))
    return review or {}, error, ship(base)


def late():
    """main's commits the live server doesn't run, newest first; None when that can't be told."""
    if not (CLONE / ".git").exists() or git("fetch", "--quiet", "origin", check=False).returncode:
        return None
    done = git("log", "--format=%h %s", f"{live_head()}..origin/main", check=False)
    return None if done.returncode else done.stdout.splitlines()


def paris_day(when):
    return datetime.datetime.fromisoformat(when).astimezone(PARIS).strftime("%-d/%m")


def regression_subjects(down, scores, tested):
    """One test's regressions still down, as the list shows them, each with a brief for a session to look into."""
    subjects = []
    for key, r in down.items():
        case, _, request = key.partition(" · ")
        what = case + (f" · « {request} »" if request else "")
        now = scores[key]
        lines = [f"{r['before']}/{TEST_RUNS} → {now}/{TEST_RUNS} passages, depuis les tests du {paris_day(r['vu'])}"]
        lines += failure(tested.failures[key]) if key in tested.failures else []
        fiche = (f"# Régression des tests du modèle : {what}\n\nLa revue de nuit de l'assistant vocal "
                 f"(`review/nightly.py`, AD-085) voit ce tour tomber de {r['before']} à {now} passages sur {TEST_RUNS}, "
                 f"avec `{tested.night.get('model')}` et le commit déployé `{tested.night['commit'][:7]}`.\n\n"
                 + bullets(lines[1:]) + f"\n\nChaque nuit : `{STATE}/<jour>/tests.json` ; chaque passage : "
                 "`test_*.jsonl` du même dossier. Cherche pourquoi (un commit depuis la dernière nuit où il passait, le "
                 "modèle, un tour instable pour `UNSTABLE`), et discutes-en avec Ivan avant de changer quoi que ce "
                 "soit.\n")
        subjects.append({"cle": key_of(key), "titre": f"Régression : {what}", "detail": "\n".join(lines),
                         "vu": r["vu"], "claude": {"dossier": FOLDER, "fiche_texte": fiche}})
    return subjects


def night_subjects(day, out, error, shipped, tested, behind):
    """What went wrong in the night's run itself: each a subject that closes the next night that doesn't see it."""
    subjects = []
    if error:
        fiche = (f"# La revue de nuit du {day} a échoué\n\n```\n{error}\n```\n\nSes données : `{out}` (`claude.json`, "
                 "la réponse complète de Claude). Son journal : `journalctl --user -u voice-assistant-review`. Cherche "
                 f"pourquoi, et dis à Ivan comment la relancer (`/opt/voice-assistant/review/nightly.py {day}`).\n")
        subjects.append({"cle": "revue", "titre": f"La revue de nuit du {paris_day(day)} a échoué", "detail": error,
                         "claude": {"dossier": FOLDER, "fiche_texte": fiche}})
    if shipped.warning and not shipped.pushed:
        subjects.append({"cle": "corrections", "titre": "Des corrections de la nuit ne sont pas parties",
                         "detail": "\n".join([*shipped.notes, bullets(f"{c[:7]} {c.split(' ', 1)[1]}" for c in
                                                                     shipped.commits),
                                              f"Elles restent dans {CLONE} jusqu'à la nuit suivante."])})
    if behind:
        notes = shipped.notes if shipped.pushed else []
        subjects.append({"cle": "deploiement", "titre": f"Le serveur ne fait pas tourner {len(behind)} commit"
                         f"{'s' * (len(behind) > 1)} de main", "detail": "\n".join(notes or [
                             "À déployer (`sudo git -C /opt/voice-assistant pull`, puis `sudo systemctl restart "
                             "voice-assistant`), ou à corriger si la nuit n'a pas pu les déployer."])
                         + "\n" + bullets(behind)})
    if tested.failed or not tested.ran:
        subjects.append({"cle": "tests", "titre": "Les tests du modèle n'ont pas tourné jusqu'au bout"
                         if tested.failed else "Les tests du modèle n'ont pas été lancés",
                         "detail": "\n".join(note for note in tested.notes if note.startswith(("⚠️", "Pas lancés")))})
    return subjects


def sync_list(day, out, review, error, shipped, tested, whole_night):
    """Ivan's list « À traiter » (AD-124): tonight's proposals, the model's regressions still down, and what went
    wrong in the run. Each part only from a night that looked at it: a test that did not run leaves its
    regressions as they are. What the list was told is kept in a-traiter.json."""
    told = {}
    if review:
        told[PROPOSALS] = sync_proposals(review)
    for name, scores in tested.ran.items():
        prefix = f"{PREFIX}/regression/{Path(name).stem}"
        told[prefix] = synchro(prefix, regression_subjects(tested.night["regressed"][name], scores, tested))
    if whole_night:
        told[f"{PREFIX}/nuit"] = synchro(f"{PREFIX}/nuit", night_subjects(day, out, error, shipped, tested, late()))
    (out / "a-traiter.json").write_text(json.dumps(told, ensure_ascii=False, indent=1) + "\n")


def main():
    os.umask(0o077)  # the family's words
    tests_only = "--tests" in sys.argv
    args = [arg for arg in sys.argv[1:] if arg != "--tests"]
    yesterday = datetime.datetime.now(PARIS).date() - datetime.timedelta(days=1)
    day = args[0] if args else yesterday.isoformat()
    out = STATE / day
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    interactions, review, error, shipped = [], {}, None, Shipped()
    if not tests_only:
        interactions = collect(day, out)
        if interactions:
            review, error, shipped = review_day(day, out)
        else:
            print(f"Aucune requête le {day} : pas de revue.")
    tested = tests(day, out)
    sync_list(day, out, review, error, shipped, tested, whole_night=not tests_only)
    markdown, footer = report(day, out, interactions, review, error, shipped, tested)
    fixes, proposals, regressions = len(shipped.commits), len(review.get("proposals", [])), len(tested.regressed)
    wrong = error or shipped.warning or tested.failed
    if not wrong and os.environ.get("FORCE_SEND") != "1":
        print(f"Pas d'email le {day} : la liste « À traiter » a le reste.\n{markdown}")
        return
    counts = [f"{n} {word}{'s' * (n > 1)}" for n, word in
              ((fixes, "correction"), (proposals, "proposition"), (regressions, "régression")) if n]
    flag = "⚠️ " if wrong else ""
    subject = f"{flag}Assistant vocal, {day[8:]}/{day[5:7]} : {', '.join(counts) or 'rien à signaler'}"
    body = ('<div style="font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;font-size:15px;'
            'line-height:1.45;color:#222">' + to_html(markdown)
            + f'<p style="margin-top:24px;color:#888;font-size:12px">{html.escape(footer)}</p></div>')
    (out / "email.html").write_text(body)
    text = f"{markdown}\n\n--\n{footer}\n"
    print(f"Email envoyé (Resend {send(subject, text, body)}) : {subject}")
    sys.exit(1 if error or tested.failed else 0)


if __name__ == "__main__":
    main()
