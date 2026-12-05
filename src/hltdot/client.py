"""HLT-DOT client: the model generates locally, the server reads and stores it.

Each prompt and each finished sentence goes to the server as the mean of its
token states at the layers the server names when the session is created, plus
its token count; the server stores what it makes of them under this machine's
device id.

A registry is one such server, named host:port. Every registry this machine has
been told about is remembered in registries.json, and a run that streams
readings asks which of them to stream to before the model is loaded.

A registry knows this machine only by a random device id, made on first run and
kept in .device_id. Nothing about the machine is sent, so the sessions it
stores name no one.

usage (from any folder, once installed; `python -m hltdot` works too):
  hltdot                                    choose a model, then a registry; type prompts at '> ' (/reset, empty line exits)
  hltdot --model gemma_3_1b                 that model, no model list: only the registry is asked
  hltdot --replay                           replay every conversation in convo/
  hltdot --replay convo.loss_and_grief      replay one of them
  hltdot --replay demo.a_long_day_base      replay a demo conversation shipped with the package
  hltdot --replay my_convo.json --info      ✓ / ✗ for every prompt and sentence
  hltdot --system story                     a preset system prompt (assistant, story)
  hltdot --system persona.txt               the system prompt in a text file
  hltdot --system demo/a_long_day_base.json a conversation file's system prompt, to chat with its character
  hltdot --system "You are a pirate."       the system prompt as text (with --replay: for every conversation)
  hltdot --model qwen_3_1p7b --debug        emotions and persona printed under each of them
  hltdot --replay ... --to 127.0.0.1:8000   stream there, without asking which registry
  hltdot --sessions [DEVICE]                URLs of this (or that) device's sessions
  hltdot --clear [DEVICE]                   delete this (or that) device's sessions
  hltdot --registry 10.0.0.4:8000           remember a registry to stream to
  hltdot --registries                       the registries this machine remembers

Relative paths (--replay, --system) are looked up in the current folder first,
then in the package's own folder, where models.yml, demo/ and convo/ live.
"""

import argparse
import asyncio
import contextlib
import inspect
import json
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
import yaml
from jinja2 import TemplateError
from rich.console import Console
from rich.live import Live
from rich.markup import escape
from websockets.asyncio.client import connect

from . import protocol as proto

HERE = Path(__file__).resolve().parent
CONVO = HERE / "convo"
MODELS = yaml.safe_load((HERE / "models.yml").read_text(encoding="utf-8"))
DEFAULT_MODEL = "gemma_3_1b"                        # no --model and no terminal to choose at
REGISTRIES = HERE / "registries.json"               # the registries this machine knows
DEFAULT_REGISTRY = "http://127.0.0.1:8000"          # written on first run, so a local server just works
DEVICE = HERE / ".device_id"                        # this machine's identity, made on first run
WINDOW, TOP_N = 3, 5
TEMPERATURE, TOP_P = 0.9, 0.95
PING_INTERVAL_S = 10            # the server drops a socket that is silent for 30 s
PONG_TIMEOUT_S = 5
# A hosted registry resolves to IPv6 before IPv4, and asyncio tries the
# addresses one at a time: on a machine with IPv6 configured but no route, the
# first attempt hangs and the handshake times out before IPv4 is ever reached.
# This races the families instead, as curl and httpx already do (RFC 8305).
HAPPY_EYEBALLS_S = 0.25
RESULT_TIMEOUT_S = 30
MAX_BLANK_RUN, LOOP_TAIL, LOOP_UNIT = 8, 60, 12
PREFILL_CHUNK = 512            # tokens per forward when reading the conversation
SYSTEM_PRESETS = {
    "assistant": "You are a helpful assistant.",
    "story": ("You are a creative writer. Output only the story text — no "
              "titles, no introductions, no closing remarks."),
}
# every marker that ends an assistant turn across the families in models.yml
TURN_END_TOKENS = ("<end_of_turn>", "<|eot_id|>", "<|im_end|>", "<|endoftext|>",
                   "<|end|>", "<|end_of_text|>", "<|user|>", "<|observation|>")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # ✓ / ✗ and emoji survive a redirect
# soft_wrap: a redirect would otherwise wrap every reading at 80 columns.
# highlight=False: rich would recolour the numbers inside the green reading.
console = Console(soft_wrap=True, highlight=False)


# =============================================================================
# IDENTITY -- who a registry stores this machine's sessions under
# =============================================================================

def device_id():
    """This machine as a registry knows it: 16 random hex characters, made on
    first run and kept in .device_id.

    Nothing about the machine goes into it -- not its host name, not its user
    -- so a stored session names no one, and a registry that is read by someone
    it should not be learns nothing from the name. A hash of the host name
    would not do: host names come from a small, guessable space (a default
    Windows name is DESKTOP- and 7 characters), so every one of them can be
    hashed and looked up. Losing the file makes a new device, whose earlier
    sessions stay under the old id."""
    try:
        stored = DEVICE.read_text(encoding="utf-8").strip()
    except OSError:
        stored = ""
    if not re.fullmatch(r"[0-9a-f]{16}", stored):    # missing, empty, or not one of ours
        stored = secrets.token_hex(8)
        DEVICE.write_text(stored + "\n", encoding="utf-8")
    return stored


SYSTEM = device_id()                                # the session's owner, as the server stores it


# =============================================================================
# REGISTRIES -- the servers this machine may stream to, and the chooser
# =============================================================================

def load_registries():
    """Every registry this machine knows, in the order they were added. A file
    that is missing or unreadable starts again at the local server, so a fresh
    checkout needs no setup."""
    try:
        stored = json.loads(REGISTRIES.read_text(encoding="utf-8"))
        urls = list(dict.fromkeys(u for u in stored if isinstance(u, str) and u.strip()))
    except (OSError, ValueError, TypeError):
        urls = []
    if not urls:
        urls = [DEFAULT_REGISTRY]
        save_registries(urls)
    return urls


def save_registries(urls):
    REGISTRIES.write_text(json.dumps(urls, indent=2) + "\n", encoding="utf-8")


def registry_url(target):
    """'host:port' -> the base URL it names. A scheme is optional (http when it
    is left out) and a path is kept, for a registry behind a proxy."""
    text = target.strip().rstrip("/")
    if "//" not in text:
        text = "http://" + text
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise SystemExit(f"'{target}' is not a registry: expected host:port")
    return parts._replace(query="", fragment="").geturl()


def add_registry(target):
    """Remember a registry, keeping the ones already known -> all of them."""
    url = registry_url(target)
    urls = load_registries()
    if url not in urls:
        urls.append(url)
        save_registries(urls)
    return urls


def socket_url(base):
    """The WebSocket endpoint of a registry (https -> wss)."""
    return re.sub(r"^http", "ws", base) + "/ws"


def read_key():
    """One keypress -> 'up', 'down', 'enter', 'quit', or None for anything
    else. Raw mode, so a key is acted on without waiting for Enter."""
    if os.name == "nt":
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):                  # a function key: its code follows
            return {"H": "up", "P": "down"}.get(msvcrt.getwch())
    else:
        import select
        import termios
        import tty
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            # os.read, not sys.stdin.read: sys.stdin is buffered, so reading one
            # character pulls an arrow's whole escape sequence into Python's buffer,
            # select() then sees nothing left on the fd, and the arrow reads as ESC
            ch = os.read(fd, 1).decode(errors="ignore")
            if ch == "\x1b":                         # an arrow's escape sequence, or ESC alone
                if not select.select([fd], [], [], 0.05)[0]:
                    return "quit"
                seq = os.read(fd, 2).decode(errors="ignore")
                # ESC [ A / ESC [ B, or ESC O A / ESC O B in application cursor mode
                return {"A": "up", "B": "down"}.get(seq[1:]) if seq[:1] in ("[", "O") else None
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    if ch == "\x03":
        raise KeyboardInterrupt
    if ch in ("\r", "\n"):
        return "enter"
    if ch in ("\x1b", "q"):
        return "quit"
    return None


def choose(what, purpose, options, labels=None, start=0):
    """One of `options`, picked in the terminal: ▶ marks the one under the
    cursor (at `start` to begin with), ↑/↓ move it, Enter picks it. One option
    is no question, and neither is a run with no terminal to ask at (a piped
    --replay), which takes the one at `start`. `labels`: what each option is
    shown as, when not the option itself."""
    labels = labels or options
    index = start
    if len(options) > 1 and sys.stdin.isatty() and sys.stdout.isatty():
        def view():
            rows = [f"[bold]choose {what}[/bold] [dim]({purpose}; ↑/↓, then Enter)[/dim]"]
            for i, label in enumerate(labels):
                rows.append(f" [green]▶[/green] [bold]{escape(label)}[/bold]" if i == index
                            else f"   [dim]{escape(label)}[/dim]")
            return "\n".join(rows)

        # transient: the menu is replaced by the one line naming what was picked
        with Live(view(), console=console, auto_refresh=False, transient=True) as live:
            while True:
                key = read_key()
                if key == "enter":
                    break
                if key == "quit":
                    raise SystemExit(f"no {what} chosen")
                if key in ("up", "down"):
                    index = (index + (1 if key == "down" else -1)) % len(options)
                    live.update(view(), refresh=True)
    console.print(f"[dim]{what}:[/dim] {escape(labels[index])}")
    return options[index]


def choose_registry(registries, purpose):
    """The registry this run uses; with no terminal to ask at, the first."""
    return choose("registry", purpose, registries)


def choose_model():
    """The models.yml key this run generates with, when --model does not name
    one; with no terminal to ask at, DEFAULT_MODEL."""
    keys = list(MODELS)
    width = max(map(len, keys))
    return choose("model", "generates on this machine", keys,
                  [f"{k:<{width}}  {MODELS[k]}" for k in keys], keys.index(DEFAULT_MODEL))


# =============================================================================
# LINK -- one WebSocket carrying heartbeats and one request per sentence
# =============================================================================

class Link:
    """The server session and its WebSocket, kept alive by the heartbeat.

    Every PING_INTERVAL_S a Ping must be answered by a Pong within
    PONG_TIMEOUT_S. When it is not, the server is lost: ⚠ is shown once,
    sentences fail fast with ✗, and every later beat reconnects until a Pong
    comes back. The server keeps every session on disk, so after a restart the
    same token resumes the same session; only a session the server no longer
    knows (close 4401) is created afresh."""

    def __init__(self, http, request, mode, url):
        self.http, self.request, self.mode, self.url = http, request, mode, url
        self.token = self.ws = None
        self.layers = None                          # {kind: layer}, as the server set them
        self.seq, self.pending, self.alive = 0, {}, False

    async def __aenter__(self):
        try:
            await self._connect()
        except RuntimeError as e:
            raise SystemExit(str(e))
        self.alive = True
        self.heartbeat = asyncio.create_task(self._heartbeat())
        return self

    async def __aexit__(self, *exc):
        self.alive = False                          # closing it ourselves is not an outage
        self.heartbeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.heartbeat                    # no beat may reconnect or send once closing starts
        # detached first, so the reader seeing the close is not taken for a lost
        # server (_lost ignores a socket that is no longer self.ws): no abort()
        # of a connection that is already closing cleanly
        ws, self.ws = self.ws, None
        if ws:
            with contextlib.suppress(OSError):
                await ws.close()                    # the close handshake, then the TCP close
        if getattr(self, "reader", None):
            with contextlib.suppress(Exception):
                await self.reader                   # ends with the socket; awaited, not left behind

    def _auth(self):
        return {"Authorization": f"Bearer {self.token}"}

    def _next(self):
        self.seq += 1
        return self.seq

    def _expect(self, seq):
        fut = asyncio.get_running_loop().create_future()
        self.pending[seq] = fut
        return fut

    async def _connect(self):
        """Open the socket, creating a session first when there is none."""
        if self.token is None:
            r = await self.http.post("/sessions", json=self.request)
            if r.status_code != 201:
                raise RuntimeError(f"session refused ({r.status_code}): {r.json().get('detail')}")
            session = r.json()
            if self.layers not in (None, session["layers"]):
                # the states being generated are read at the old layers: say so, never mix them
                raise RuntimeError(f"the new session reads layers {session['layers']}, "
                                   f"this run reads {self.layers}; restart the client")
            self.token, self.entry_id, self.layers = session["token"], 0, session["layers"]
        # ping_interval=None: the protocol's own Ping is the heartbeat
        self.ws = await connect(self.url, ping_interval=None, max_size=None,
                                happy_eyeballs_delay=HAPPY_EYEBALLS_S,
                                additional_headers=self._auth())
        self.reader = asyncio.create_task(self._reader(self.ws))

    def _lost(self, ws, reason):
        """The server is gone, whichever noticed first -- the reader seeing the
        socket close or a beat going unanswered: drop the socket, fail every
        request waiting on it, and warn once per outage."""
        if ws is not self.ws:
            return                                  # a socket already replaced
        self.ws = None
        if ws:
            ws.transport.abort()
        for fut in self.pending.values():
            if not fut.done():
                fut.set_exception(ConnectionError(reason))
        self.pending.clear()
        if self.alive:
            warn(reason, self.mode)
        self.alive = False

    async def _heartbeat(self):
        while True:
            try:
                if self.ws is None:
                    await self._connect()
                seq = self._next()
                pong = self._expect(seq)
                await self.ws.send(proto.encode("ping", seq=seq))
                await asyncio.wait_for(pong, PONG_TIMEOUT_S)
                self.alive = True
            except Exception as e:
                self._lost(self.ws, str(e) or type(e).__name__)
            await asyncio.sleep(PING_INTERVAL_S)

    async def _reader(self, ws):
        with contextlib.suppress(Exception):        # however the socket ends, handled below
            async for frame in ws:
                body, msg = proto.decode(frame)
                fut = self.pending.pop(msg.seq, None)
                if fut is None or fut.done():
                    continue
                if body == "error":
                    fut.set_exception(RuntimeError(f"server error {msg.code}: {msg.message}"))
                else:
                    fut.set_result(msg)
        if ws.close_code == 4401:                   # the server no longer knows this session
            self.token = None
        self._lost(ws, f"connection closed ({ws.close_code} {ws.close_reason or ''})")

    async def classify(self, context, kind, text, states):
        """states: {kind: [tokens, dim] float32} of one span, one per proto.KINDS."""
        # numbered before anything can fail, so an entry that never arrives is a gap in the server's ids
        self.entry_id += 1
        ws = self.ws
        if ws is None:
            raise ConnectionError("server offline")
        seq = self._next()
        frame = proto.encode("payload", seq=seq, id=self.entry_id, context=context, type=kind, text=text,
                             ts=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                             acts=[proto.pack_activation(states[k], self.layers[k], k)
                                   for k in proto.KINDS])
        fut = self._expect(seq)
        await ws.send(frame)
        return await asyncio.wait_for(fut, RESULT_TIMEOUT_S)


def report(reading, mode, kind):
    """--info: ✓ / ✗ after each sentence, and before the reply for its prompt.
    --debug: the reading on two lines, the emotions then the persona; a
    sentence's in green and cyan, a prompt's in magenta and blue. A prompt is
    read before the reply starts, so its lines need no break before them."""
    failed = isinstance(reading, Exception)
    sentence = kind == "sentence"
    brk = "\n" if sentence else ""
    # escape(): anything with "[" in it would otherwise be read as a rich style tag
    if mode == "info":
        mark = "[red]✗[/red]" if failed else "[green]✓[/green]"
        console.print(f" {mark}" if sentence else f"{mark} ", end="")
    elif mode == "debug" and failed:
        console.print(f"{brk}  [red]{escape(f'[{reading}]')}[/red]")
    elif mode == "debug":
        span = (f"[{reading.window_sentences} sent / {reading.window_tokens} tok]"
                if sentence else f"[prompt / {reading.window_tokens} tok]")
        styles = ("green", "cyan") if sentence else ("magenta", "blue")
        lines = []
        for label, scores, style in (("emotions", reading.emotions, styles[0]),
                                     ("persona ", reading.persona, styles[1])):
            pairs = {s.name: round(s.value, 3) for s in scores}
            lines.append(f"  [dim]{label}[/dim] [{style}]{escape(str(pairs))}[/{style}]")
        lines[0] += f"   [dim]{escape(span)}[/dim]"
        console.print(brk + "\n".join(lines))


def warn(reason, mode):
    """The heartbeat lost the server: ⚠ in the stream, with the reason under --debug."""
    if mode == "debug":
        console.print(f"\n  [yellow]{escape(f'[⚠ server unreachable: {reason}]')}[/yellow]")
    else:
        console.print(" [yellow]⚠[/yellow]", end="")


# =============================================================================
# MODEL -- one loader for every family in models.yml
# =============================================================================

def text_config(config):
    """The text half of a config, for multimodal checkpoints (gemma_3_4b/12b)."""
    get = getattr(config, "get_text_config", None)
    return get() if callable(get) else config


def choose_dtype(torch, config):
    """float32, unless the model is over 3B parameters or would not fit on
    this GPU."""
    h, layers = getattr(config, "hidden_size", 0), getattr(config, "num_hidden_layers", 0)
    params = (getattr(config, "vocab_size", 32000) * h
              + layers * (4 * h * h + 3 * h * getattr(config, "intermediate_size", 4 * h)))
    if params > 3.0e9 or (torch.cuda.is_available() and params * 4 / 1024 ** 3 * 1.15
                          > torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 - 2.0):
        return torch.bfloat16
    return torch.float32


def load_model(model_id):
    # Windows: a cached model must skip the Hub metadata call, which can crash
    # inside getaddrinfo. HF_HUB_OFFLINE is read when transformers is imported.
    cache = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache/huggingface/hub")
    snap = cache / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if "HF_HUB_OFFLINE" not in os.environ and snap.is_dir() and any(snap.iterdir()):
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    kwargs = {"dtype": choose_dtype(torch, text_config(AutoConfig.from_pretrained(model_id)))}
    if torch.cuda.is_available():
        import psutil
        # accelerate offloads what does not fit (recurrentgemma_9b, gemma_3_12b);
        # the headroom keeps a GPU packed to the edge from OOMing mid-generation
        gpu = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 - 2.0
        cpu = psutil.virtual_memory().available / 1024 ** 3 * 0.85
        kwargs.update(device_map="auto", max_memory={0: f"{gpu:.1f}GiB", "cpu": f"{cpu:.1f}GiB"})
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    return torch, AutoTokenizer.from_pretrained(model_id), model


def end_tokens(tok, model):
    """Every id that ends an assistant turn: eos alone misses Gemma's
    <end_of_turn>, Phi-3.5's <|end|> and the extra ids Granite and GLM-4 declare."""
    ids = set()
    for value in (tok.eos_token_id, model.generation_config.eos_token_id):
        ids.update(value if isinstance(value, (list, tuple)) else [value])
    for t in TURN_END_TOKENS:
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            ids.add(tid)
    ids.discard(None)
    return ids


def render(tok, messages):
    """The conversation as prompt text, with Qwen3's thinking off (other
    families ignore the flag). A template that refuses a system role gets the
    system prompt folded into the first user turn."""
    kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    try:
        return tok.apply_chat_template(messages, **kwargs)
    except TemplateError:
        system, first, *rest = messages
        first = {"role": "user", "content": f"{system['content']}\n\n{first['content']}"}
        return tok.apply_chat_template([first, *rest], **kwargs)


def step(model, nxt, past, seq):
    """One decoding step -> (outputs, cache). An architecture that cannot take
    its cache back a token at a time (Griffin-style recurrentgemma) recomputes
    the whole sequence instead: slower, same result."""
    if past is not None:
        try:
            out = model(input_ids=nxt.view(1, 1), past_key_values=past,
                        use_cache=True, output_hidden_states=True)
            return out, out.past_key_values
        except Exception:
            pass
    return model(input_ids=seq, use_cache=False, output_hidden_states=True, **last_logits(model)), None


def prefill(torch, model, seq, layers, pos):
    """Read the whole conversation -> (outputs, cache, {layer: the states of
    `pos` at that layer} for every layer in `layers`). In PREFILL_CHUNK-token pieces, each attending to the cache of the
    ones before: in one pass attention's scores grow with the square of the
    conversation (float32 gets no fused kernel), ~5 GiB at 4k tokens on a 1B
    model, past an 8 GB GPU within a few turns. An architecture whose cache
    cannot be extended this way reads it in one pass instead."""
    n, rows = seq.shape[-1], {layer: [] for layer in layers}
    past = None
    try:
        for a in range(0, n, PREFILL_CHUNK):
            b = min(a + PREFILL_CHUNK, n)
            out = model(input_ids=seq[:, a:b], past_key_values=past, use_cache=True,
                        output_hidden_states=True, **last_logits(model))
            past = out.past_key_values
            keep = [i - a for i in pos if a <= i < b]
            if keep:
                for layer in layers:
                    rows[layer].append(out.hidden_states[layer][0, keep, :].float().cpu().numpy())
            out.hidden_states = None                # every layer's states, only `layers`' were needed
    except Exception:
        if n <= PREFILL_CHUNK:
            raise
        out = model(input_ids=seq, use_cache=True, output_hidden_states=True, **last_logits(model))
        return out, out.past_key_values, {layer: out.hidden_states[layer][0, pos, :].float().cpu().numpy()
                                          for layer in layers}
    dim = text_config(model.config).hidden_size
    return out, past, {layer: np.concatenate(r) if r else np.zeros((0, dim), np.float32)
                       for layer, r in rows.items()}


def last_logits(model):
    """Only the last position's logits, the only ones sampled from. Over a whole
    conversation the rest are seq x vocab floats (gemma's 262k vocabulary in
    float32: ~1 MB a token), enough to run an 8 GB GPU out of memory."""
    params = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return {name: 1}
    return {}


def looping(text):
    t = text[-LOOP_TAIL:]
    return len(t) == LOOP_TAIL and any(
        t[-n:] * (LOOP_TAIL // n) == t[-(LOOP_TAIL // n) * n:] for n in range(1, LOOP_UNIT + 1))


# =============================================================================
# SENTENCE SPLITTING
# A boundary is decided one token late, when the next token starts with
# whitespace, so "e.g.", "$3.5" and "1." are not cut. Abbreviations and initials
# never end a sentence, a line break ends a heading or bullet, markdown-only
# tokens stay out of the average, and a unit under MIN_CHARS runs on.
# =============================================================================

MIN_CHARS = 12
ABBREVIATIONS = {"e.g", "i.e", "etc", "vs", "cf", "al", "mr", "mrs", "ms", "dr", "st",
                 "jr", "sr", "prof", "inc", "ltd", "co", "approx", "no", "fig"}
MARKDOWN = re.compile(r"[*#`>|~_]+|-{3,}")
MARKDOWN_TOKEN = re.compile(r"^\s*(?:[*#`>|~_]+|-{3,})\s*$")
CLOSERS = "\"')]*_”’"


def clean(text):
    """Sentence text without markdown syntax, whitespace collapsed."""
    return re.sub(r"\s+", " ", MARKDOWN.sub("", text)).strip()


def ends_sentence(text):
    t = text.rstrip().rstrip(CLOSERS).rstrip()
    if not t or t[-1] not in ".!?":
        return False
    if t[-1] == ".":
        stem = clean(t.rsplit("\n", 1)[-1][:-1])
        if stem.isdigit():                         # "12." alone on its line
            return False
        last = stem.split()[-1].lstrip("(\"'[“‘") if stem.split() else ""
        if last.lower() in ABBREVIATIONS:
            return False
        if last and all(len(p) == 1 and p.isalpha() for p in last.split(".")):
            return False                           # "J.", "U.S."
    return True


class SentenceSplitter:
    """Takes decoded tokens one at a time, hands back finished units as
    (text, token positions to average)."""

    def __init__(self):
        self.pending, self.start, self.keep = "", 0, []

    def _long_enough(self, text):
        return len(clean(text)) > MIN_CHARS

    def _cut(self, text, end):
        positions = [i for i in range(self.start, end) if self.keep[i]]
        self.start = end
        return (clean(text), positions) if positions else None

    def feed(self, piece):
        """-> (unit ending BEFORE this token, unit ending WITH this token)."""
        index = len(self.keep)
        self.keep.append(not MARKDOWN_TOKEN.match(piece))
        before = after = None
        if (piece[:1].isspace() and self._long_enough(self.pending)
                and (ends_sentence(self.pending) or "\n" in piece)):
            before = self._cut(self.pending, index)
            self.pending = ""
        self.pending += piece
        trailing = self.pending[len(self.pending.rstrip()):]
        if (trailing and piece[-1:].isspace() and self._long_enough(self.pending)
                and (ends_sentence(self.pending) or "\n" in trailing)):
            after = self._cut(self.pending, index + 1)
            self.pending = ""
        return before, after

    def finish(self):
        """The last unit of a reply that ended naturally, if it is long enough."""
        if self._long_enough(self.pending):
            return self._cut(self.pending, len(self.keep))
        return None


# =============================================================================
# GENERATION
# =============================================================================

def prompt_positions(text, offsets, prompt):
    """Token positions of the newest prompt's own text in the rendered
    conversation: not the template markers, not a system prompt folded into it,
    not earlier turns. Its last occurrence is the newest turn."""
    needle = prompt.strip()
    start = text.rfind(needle)
    if start < 0:
        return []
    return [i for i, (a, b) in enumerate(offsets) if start <= a < b <= start + len(needle)]


def generate(messages, context, send, torch, tok, model, layers):
    """Send the newest prompt's token states, then continue `messages`,
    streaming the reply and sending every sentence's states as soon as it ends.
    layers: {kind: layer}; every span is sent read at each kind's layer (one
    read serves both when they are the same layer). The prompt's states come
    out of the forward passes that read the conversation anyway, so they cost
    nothing extra."""
    torch.set_grad_enabled(False)                  # per thread; this runs in a worker
    text = render(tok, messages)
    enc = tok(text=text, return_offsets_mapping=True)
    seq = torch.tensor([enc["input_ids"]], device=model.device)
    # no positions (a template that rewrote the prompt) is an empty array, refused and reported ✗
    pos = prompt_positions(text, enc["offset_mapping"], messages[-1]["content"])
    read = sorted(set(layers.values()))            # each distinct layer read once
    out, past, prompt_states = prefill(torch, model, seq, read, pos)
    send(context, "prompt", messages[-1]["content"], {k: prompt_states[L] for k, L in layers.items()})

    def emit(unit):
        if unit:
            sentence, positions = unit
            send(context, "sentence", sentence,
                 {k: np.stack([states[i][L] for i in positions]) for k, L in layers.items()})

    states, produced, splitter, blank_run = [], "", SentenceSplitter(), 0
    ctx_limit = getattr(text_config(model.config), "max_position_embeddings", None)
    end_ids = end_tokens(tok, model)
    stop_reason = None
    while True:
        if ctx_limit is not None and seq.shape[-1] >= ctx_limit:
            stop_reason = f"context window ({ctx_limit} tokens)"
            break
        probs = torch.softmax(out.logits[0, -1, :].float() / TEMPERATURE, dim=-1)
        srt, idx = torch.sort(probs, descending=True)
        keep = (torch.cumsum(srt, dim=-1) - srt) < TOP_P
        nxt = idx[keep][torch.multinomial(srt[keep] / srt[keep].sum(), 1)].to(seq.device)
        if nxt.item() in end_ids:
            break
        seq = torch.cat([seq, nxt.view(1, 1)], dim=1)
        out, past = step(model, nxt, past, seq)
        states.append({L: out.hidden_states[L][0, -1, :].float().cpu().numpy() for L in read})
        piece = tok.decode(nxt, skip_special_tokens=True)
        produced += piece
        blank_run = 0 if piece.strip() else blank_run + 1
        if blank_run >= MAX_BLANK_RUN:
            stop_reason = "degenerate: blank-line flood"
            break
        if looping(produced):
            stop_reason = "degenerate: repeating cycle"
            break
        before, after = splitter.feed(piece)
        emit(before)
        shown = piece if blank_run <= 1 else ""
        # a unit ending with this token is reported before its trailing whitespace
        body = shown.rstrip() if after else shown
        sys.stdout.write(body)
        sys.stdout.flush()
        emit(after)
        sys.stdout.write(shown[len(body):])

    if stop_reason is None:
        emit(splitter.finish())                    # a last unit with nothing after it
    print()
    if stop_reason:
        print(f"[stopped: {stop_reason}]")
    return produced.strip()


def load_conversations(name):
    """One scripted conversation per file: {name, system, turns}. `name` is a
    dotted name (convo.unemployment_and_ai) or a path to a .json; empty replays
    every conversation in convo/, in name order, each from a fresh history."""
    if name:
        rel = Path(name if name.lower().endswith(".json") else name.replace(".", "/") + ".json")
        paths = [p for p in (rel, HERE / rel) if p.is_file()][:1]
    else:
        paths = sorted(CONVO.glob("*.json"))
    if not paths:
        raise SystemExit(f"replay '{name}' not found (as a path, or under {HERE})"
                         if name else f"no conversations in {CONVO}")
    conversations = []
    for path in paths:
        conv = json.loads(path.read_text(encoding="utf-8"))
        if not conv.get("turns"):
            raise SystemExit(f"{path}: needs a list of 'turns'")
        conversations.append({"name": path.stem, **conv})
    return conversations


def system_prompt(arg):
    """--system -> the system prompt's text: a preset's name (SYSTEM_PRESETS), a
    path to a text file holding it, a conversation .json (its "system", to chat
    with that character), or else the text itself. None: the default."""
    if arg is None:
        return None
    if arg in SYSTEM_PRESETS:
        return SYSTEM_PRESETS[arg]
    path = Path(arg)
    for candidate in (path, HERE / path):
        if candidate.suffix and candidate.is_file():
            text = candidate.read_text(encoding="utf-8").strip()
            if candidate.suffix.lower() == ".json":
                try:
                    key = json.loads(text)["system"]           # a preset's name, or the text
                    text = SYSTEM_PRESETS.get(key, key).strip()
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise SystemExit(f"--system {arg}: a .json needs a \"system\" text, as a conversation file has")
            if not text:
                raise SystemExit(f"--system {arg}: the file is empty")
            return text
    if not arg.strip():
        raise SystemExit("--system: the system prompt is empty")
    return arg.strip()


def session_label(conversations, default_system="assistant"):
    """What the session is stored as, for the UI to show: {title, system_prompt}.
    A replay is titled by its file's "title" (else its name), several by their
    names; the system prompt is the one the model is given, each distinct one
    once. Typing prompts uses `default_system` (--system, else the assistant
    preset) and has no title."""
    if not conversations:
        return {"title": None, "system_prompt": SYSTEM_PRESETS.get(default_system, default_system)[:8000]}
    titles = [c.get("title") or c["name"] for c in conversations]
    prompts = list(dict.fromkeys(SYSTEM_PRESETS.get(k, k) for k in
                                 (c.get("system", "assistant") for c in conversations)))
    return {"title": " + ".join(titles)[:200], "system_prompt": "\n---\n".join(prompts)[:8000]}


async def run(link, torch, tok, model, mode, conversations, default_system="assistant"):
    loop = asyncio.get_running_loop()
    layers = dict(link.layers)                      # fixed for the run: the states are read at these

    def send(context, kind, text, states):
        # called from the generation thread; the socket lives on the event loop
        try:
            reading = asyncio.run_coroutine_threadsafe(
                link.classify(context, kind, text, states), loop).result()
        except Exception as e:
            reading = e
        report(reading, mode, kind)

    def system(key):
        return {"role": "system", "content": SYSTEM_PRESETS.get(key, key)}

    async def reply(messages, context, prompt):
        messages.append({"role": "user", "content": prompt})
        text = await asyncio.to_thread(generate, messages, context, send, torch, tok, model, layers)
        messages.append({"role": "assistant", "content": text})
        print()

    # `context` changes exactly when the model's history is cleared
    if conversations:
        for context, conv in enumerate(conversations):
            print(f"=== {conv.get('name', f'conversation_{context}')}")
            messages = [system(conv.get("system", "assistant"))]
            for prompt in conv["turns"]:
                print(f"> {prompt}")
                await reply(messages, context, prompt)
        return
    context, messages = 0, [system(default_system)]
    while prompt := (await asyncio.to_thread(input, "> ")).strip():
        if prompt == "/reset":
            context, messages = context + 1, [system(default_system)]
            continue
        await reply(messages, context, prompt)


def quiet_windows_resets():
    """Windows only: drop the one asyncio error that a clean close can still
    print. asyncio's Windows (proactor) transport calls sock.shutdown() as it
    tears a connection down, with nothing around it, in an event-loop callback
    no caller can catch; when the server's TCP reset lands at that moment,
    ConnectionResetError (WinError 10054) is printed as 'Exception in callback
    _ProactorBasePipeTransport._call_connection_lost'. The connection is
    already finished by then, so nothing is lost. Every other loop error is
    still reported as usual."""
    if os.name != "nt":
        return
    loop = asyncio.get_running_loop()

    def handler(loop, context):
        if (isinstance(context.get("exception"), ConnectionResetError)
                and "_call_connection_lost" in context.get("message", "")):
            return
        loop.default_exception_handler(context)

    loop.set_exception_handler(handler)


async def main(args):
    quiet_windows_resets()
    if args.registry or args.registries:
        print("\n".join(add_registry(args.registry) if args.registry else load_registries()))
        return
    conversations = load_conversations(args.replay) if args.replay is not None else None
    # --system: the system prompt for typed prompts, and with --replay in place
    # of each conversation's own
    chosen = system_prompt(args.system)
    default_system = chosen or "assistant"
    if chosen and conversations:
        for conv in conversations:
            conv["system"] = chosen
    mode = "debug" if args.debug else "info" if args.info else None
    system = args.sessions or args.clear
    # no --model: asked first, then the registry; --sessions/--clear load no model
    if not system and args.model is None:
        args.model = choose_model()
    # asked before the model is loaded, so the wait is not spent on the wrong registry;
    # --to names it instead, so a run of many replays (sweep.bat) asks only once
    if args.to:
        base = registry_url(args.to)
        console.print(f"[dim]registry:[/dim] {escape(base)}")
    else:
        base = choose_registry(load_registries(),
                               f"sessions of {system}" if system else "readings stream here")
    async with httpx.AsyncClient(base_url=base, timeout=30) as http:
        try:
            if system:
                r = await http.request("DELETE" if args.clear else "GET", f"/sessions/{system}",
                                       params=None if args.clear else {"limit": 0})
                if r.status_code != 200:
                    raise SystemExit(f"cannot {'clear' if args.clear else 'list'} sessions "
                                     f"({r.status_code}): {r.json().get('detail')}")
                prefix = "deleted  " if args.clear else ""
                print("\n".join(f"{prefix}{s['url']}  [{s['session_start']}]" for s in r.json())
                      or f"no sessions for {system}")
                return
            served = (await http.get("/models")).json()
        except httpx.ConnectError:
            raise SystemExit(f"cannot reach the registry at {base} -- is it running?")
        if args.model not in served:
            raise SystemExit(f"the server does not support '{args.model}' "
                             f"(it serves: {', '.join(served)})")
        info = served[args.model]
        print(f"loading {MODELS[args.model]} ...")
        torch, tok, model = await asyncio.to_thread(load_model, MODELS[args.model])
        if text_config(model.config).hidden_size != info["dim"]:
            raise SystemExit(f"hidden size {text_config(model.config).hidden_size} != "
                             f"server's {info['dim']} for {args.model}")
        # the layers are the server's to set: it answers the session with them
        request = {"system": SYSTEM, "model_key": args.model,
                   "window": WINDOW, "top_n": TOP_N, **session_label(conversations, default_system)}
        async with Link(http, request, mode, socket_url(base)) as link:
            console.print("[dim]layers:[/dim] "
                          + ", ".join(f"{k} {L}" for k, L in link.layers.items()))
            await run(link, torch, tok, model, mode, conversations, default_system)


def cli():
    """The `hltdot` command (and `python -m hltdot`)."""
    ap = argparse.ArgumentParser(prog="hltdot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    convo = ", ".join(f"convo.{p.stem}" for p in sorted(CONVO.glob("*.json")))
    ap.add_argument("--replay", nargs="?", const="", metavar="CONVERSATION",
                    help=f"replay a scripted conversation instead of typing prompts: a dotted name "
                         f"or a path to a .json; on its own, every conversation in convo/. "
                         f"Available: {convo}")
    ap.add_argument("--model", choices=MODELS, metavar="KEY",
                    help=f"key from models.yml: {', '.join(MODELS)}. Without it, the model is "
                         f"chosen from a list (or {DEFAULT_MODEL}, when there is no terminal to ask at)")
    ap.add_argument("--system", metavar="PROMPT",
                    help=f"the system prompt: a preset ({', '.join(SYSTEM_PRESETS)}), a path to a text "
                         "file holding it, or the text itself in quotes. For typed prompts (default "
                         "assistant), and with --replay in place of each conversation's own")
    ap.add_argument("--to", metavar="HOST:PORT",
                    help="the registry for this run (host:port, or a full URL), instead of choosing "
                         "one of the remembered registries; it is not remembered")
    stored = ap.add_mutually_exclusive_group()
    stored.add_argument("--sessions", nargs="?", const=SYSTEM, metavar="DEVICE",
                        help=f"list the URLs of a device's stored sessions (default this one, {SYSTEM})")
    stored.add_argument("--clear", nargs="?", const=SYSTEM, metavar="DEVICE",
                        help=f"delete every stored session of a device (default this one, {SYSTEM})")
    stored.add_argument("--registry", metavar="HOST:PORT",
                        help="remember a registry to stream to (host:port, or a full URL), "
                             "then list every registry this machine knows")
    stored.add_argument("--registries", action="store_true",
                        help="list the registries this machine knows, in the order they were added")
    shown = ap.add_mutually_exclusive_group()
    shown.add_argument("--info", action="store_true",
                       help="✓ or ✗ after every sentence: whether the server read it")
    shown.add_argument("--debug", action="store_true",
                       help="every sentence's top emotions and top persona, on two lines, "
                            "with its sentence and token count")
    try:
        asyncio.run(main(ap.parse_args()))
    except (KeyboardInterrupt, EOFError):
        pass
