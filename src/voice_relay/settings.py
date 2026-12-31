"""Settings: the config file under the process environment, read again for each voice session."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, set_key, unset_key

from . import engines

CONFIG_DIR = Path(os.environ.get("VOICE_RELAY_HOME", Path.home() / ".config" / "voice-relay"))
CONFIG_FILE = CONFIG_DIR / ".env"
TOKEN_FILE = CONFIG_DIR / "token"  # the mod reads it too
PROMPTS = Path(__file__).parent / "prompts"
PROMPT_FILE = CONFIG_DIR / "prompt.md"
RULES_FILE = CONFIG_DIR / "rules.md"
BASED_ON = "<!-- voice-relay: a copy of the built-in prompt {digest} -->\n"
ENCODING = "utf-8"
HOST = "127.0.0.1"  # the server never listens beyond this computer
TOKEN_BYTES = 16
PROCESS = dict(os.environ)  # wins over the config file

SERVER = "compatible"  # the operator's own server on the OpenAI API, for each stage
APPS = {  # LLM apps the operator installs and runs on this computer, at their default port
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "llamacpp": "http://localhost:8080/v1",
}
# The first provider of each part is its default.
STT = ("elevenlabs", "deepgram", "assemblyai", "cartesia", "openai", "moonshine", "whisper", SERVER)
LLM = ("openrouter", "openai", "anthropic", "google", "groq", *APPS, SERVER)
TTS = (
    "elevenlabs",
    "cartesia",
    "openai",
    "deepgram",
    "kokoro",
    "piper",
    "pocket",
    SERVER,
)
MODELS = {  # fast, cheap, and right on the agent's test commands
    "openrouter": "anthropic/claude-haiku-5.5",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "google": "gemini-3.6-flash",
    "groq": "openai/gpt-oss-120b",
}
VOICES = {
    "cartesia": "5abd2130-146a-41b1-bcdb-974ea8e19f56",
    "elevenlabs": "21m00Tcm4TlvDq8ikWAM",
    **{name: engines.DEFAULTS[name] for name in ("kokoro", "piper", "pocket")},
}
KEYS = {
    "assemblyai": "ASSEMBLYAI_API_KEY",
    "deepgram": "DEEPGRAM_API_KEY",
    "elevenlabs": "ELEVENLABS_API_KEY",
    "cartesia": "CARTESIA_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
}
FIELDS = (
    "VOICE_RELAY_HOSTS",
    "VOICE_RELAY_STT",
    "VOICE_RELAY_STT_MODEL",
    "VOICE_RELAY_STT_LANGUAGE",
    "VOICE_RELAY_STT_URL",
    "VOICE_RELAY_LLM",
    "VOICE_RELAY_LLM_MODEL",
    "VOICE_RELAY_LLM_URL",
    "VOICE_RELAY_LLM_BODY",
    "VOICE_RELAY_TTS",
    "VOICE_RELAY_TTS_MODEL",
    "VOICE_RELAY_TTS_VOICE",
    "VOICE_RELAY_TTS_INSTRUCTIONS",
    "VOICE_RELAY_TTS_URL",
    "VOICE_RELAY_TTS_SPEED",
    "VOICE_RELAY_PROJECTS",
    "VOICE_RELAY_TERMINAL",
    "VOICE_RELAY_NARRATION_SECONDS",
    "VOICE_RELAY_QUIET_MINUTES",
    "VOICE_RELAY_IDLE_SECONDS",
    "VOICE_RELAY_CATCHUP_SECONDS",
    "VOICE_RELAY_OPERATOR_PAUSE",
    "VOICE_RELAY_EARS",
    "VOICE_RELAY_WAKE",
    "VOICE_RELAY_WAKE_SECONDS",
)
SECRETS = (*KEYS.values(), "VOICE_RELAY_STT_KEY", "VOICE_RELAY_LLM_KEY", "VOICE_RELAY_TTS_KEY")
SERVERS = (SERVER, *APPS)  # their key comes from VOICE_RELAY_<STAGE>_KEY
TEXTS = ("rules", "prompt")  # Markdown files, not .env values


class SettingsError(ValueError):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class Service:
    """One speech or language service. An empty model, language or voice keeps the default."""

    provider: str
    model: str = ""
    language: str = ""
    voice: str = ""
    instructions: str = ""
    url: str = ""
    key: str = ""
    body: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    stt: Service
    llm: Service
    tts: Service
    prompt: str
    greeting: str
    quiet_minutes: float
    narration_seconds: float
    speed: float
    operator_pause: float
    ears: bool
    wake: bool
    wake_seconds: float


def environment() -> dict[str, str]:
    """Gives the config file values under the process environment."""
    values = {name: value or "" for name, value in dotenv_values(CONFIG_FILE).items()}
    return {**values, **PROCESS}


def load(env: Mapping[str, str] | None = None) -> Settings:
    """Reads all settings of one session. A value of the wrong shape raises SettingsError."""
    env = environment() if env is None else env
    return Settings(
        stt=_service(env, "STT", STT),
        llm=_service(env, "LLM", LLM),
        tts=_service(env, "TTS", TTS),
        prompt=prompt(),
        greeting=(PROMPTS / "greeting.md").read_text(encoding=ENCODING),
        quiet_minutes=_number(env, "VOICE_RELAY_QUIET_MINUTES", 15.0, 0.0, 240.0),
        narration_seconds=_number(env, "VOICE_RELAY_NARRATION_SECONDS", 30.0, 10.0, 300.0),
        speed=_number(env, "VOICE_RELAY_TTS_SPEED", 1.0, 0.7, 2.0),  # OpenAI accepts up to 4.0; 2.0 is our ceiling
        ears=_flag(env, "VOICE_RELAY_EARS"),
        wake=_flag(env, "VOICE_RELAY_WAKE"),
        wake_seconds=_number(env, "VOICE_RELAY_WAKE_SECONDS", 20.0, 5.0, 120.0),
        operator_pause=_number(env, "VOICE_RELAY_OPERATOR_PAUSE", 4.0, 0.0, 15.0),
    )


def problems(env: Mapping[str, str] | None = None) -> list[str]:
    """Names what stops a session: a wrong value or a missing key of a chosen provider."""
    env = environment() if env is None else env
    try:
        settings = load(env)
    except SettingsError as error:
        return [str(error)]
    found: list[str] = []
    for stage, service in (("STT", settings.stt), ("LLM", settings.llm), ("TTS", settings.tts)):
        name = f"VOICE_RELAY_{stage}"
        if service.provider in KEYS and not service.key:
            found.append(f"{KEYS[service.provider]}: expected an API key for {service.provider}")
        engine = service.provider in engines.ENGINES
        if engine and not engines.ready(service.provider, engines.variant(service.provider, env)):
            found.append(f"{name}: expected the {service.provider} model on this computer")
        if service.provider == SERVER and not service.url:
            found.append(f"{name}_URL: expected the url of your server")
        if service.provider in SERVERS and not service.model:
            found.append(f"{name}_MODEL: expected the model of your server")
            if stage == "TTS" and not service.voice:
                found.append(f"{name}_VOICE: expected a voice your server has")
    return sorted(set(found))


def save(values: Mapping[str, str]) -> None:
    """Writes the given settings and keys into the config file, and the rules and the prompt
    into their files. An empty value removes one."""
    for name in values:
        if name not in FIELDS and name not in SECRETS and name not in TEXTS:
            raise SettingsError(f"{name}: expected a known setting name, got another name")
    env = {name: value.strip() for name, value in values.items() if name not in TEXTS}
    load({**environment(), **env, **PROCESS})
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.touch(mode=0o600)
    if "rules" in values:
        _write(RULES_FILE, values["rules"].strip())
    if "prompt" in values:
        custom = values["prompt"].strip()
        same = custom == builtin().strip()
        _write(
            PROMPT_FILE, "" if same or not custom else BASED_ON.format(digest=_digest()) + custom
        )
    for name, value in env.items():
        if value:
            set_key(CONFIG_FILE, name, value.strip(), quote_mode="auto")
        elif name in dotenv_values(CONFIG_FILE):
            unset_key(CONFIG_FILE, name)


def version() -> str:
    """Changes with a setting, key, rule or the prompt: the voice window reconnects on it."""
    text = json.dumps(environment(), sort_keys=True) + prompt()
    return hashlib.sha256(text.encode(ENCODING)).hexdigest()[:12]


def port() -> int:
    return _number(environment(), "VOICE_RELAY_PORT", 7860, 1024, 65535)


def idle_seconds(default: float = 600.0) -> float:
    return _number(environment(), "VOICE_RELAY_IDLE_SECONDS", default, 0.0, float("inf"))


def catchup_seconds() -> float:
    return _number(environment(), "VOICE_RELAY_CATCHUP_SECONDS", 28800.0, 60.0, 86400.0)


def telegram_map_path() -> Path:
    raw = _text(environment(), "VOICE_RELAY_TELEGRAM_MAP")
    return Path(raw).expanduser() if raw else CONFIG_DIR / "telegram-map.json"


def prompt() -> str:
    """Gives the system prompt: the operator's copy or the built-in one, their rules appended."""
    own = texts()
    text, rules = own["prompt"] or builtin(), own["rules"]
    return f"{text}\n<operator_rules>\n{rules}\n</operator_rules>\n" if rules else text


def builtin() -> str:
    return (PROMPTS / "system.md").read_text(encoding=ENCODING)


def texts() -> dict[str, str]:
    rules = RULES_FILE.read_text(encoding=ENCODING).strip() if RULES_FILE.exists() else ""
    custom = PROMPT_FILE.read_text(encoding=ENCODING) if PROMPT_FILE.exists() else ""
    first, _, rest = custom.partition("\n")
    return {"rules": rules, "prompt": (rest if first.startswith("<!--") else custom).strip()}


def outdated() -> bool:
    """True when the operator's prompt copy was made from an older built-in prompt."""
    if not PROMPT_FILE.exists():
        return False
    first = PROMPT_FILE.read_text(encoding=ENCODING).partition("\n")[0]
    return first.startswith("<!--") and _digest() not in first


def token() -> str:
    """Reads the bridge token, written at mode 600 on first use."""
    if not TOKEN_FILE.exists():
        TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        TOKEN_FILE.touch(mode=0o600)
        TOKEN_FILE.write_text(secrets.token_hex(TOKEN_BYTES), encoding=ENCODING)
    return TOKEN_FILE.read_text(encoding=ENCODING).strip()


def _write(path: Path, text: str) -> None:
    if text:
        path.write_text(f"{text}\n", encoding=ENCODING)
    else:
        path.unlink(missing_ok=True)


def _digest() -> str:
    return hashlib.sha256(builtin().encode(ENCODING)).hexdigest()[:12]


def _text(env: Mapping[str, str], name: str) -> str:
    return (env.get(name) or "").strip()


def _service(env: Mapping[str, str], stage: str, options: tuple[str, ...]) -> Service:
    """Reads one stage the same way for STT, LLM and TTS: VOICE_RELAY_<STAGE>_*."""
    name = f"VOICE_RELAY_{stage}"
    provider = _choice(env, name, options)
    return Service(
        provider=provider,
        model=_text(env, f"{name}_MODEL"),
        language=_text(env, f"{name}_LANGUAGE"),
        voice=_text(env, f"{name}_VOICE"),
        instructions=_text(env, f"{name}_INSTRUCTIONS"),
        url=APPS.get(provider) or (_text(env, f"{name}_URL") if provider == SERVER else ""),
        key=_text(env, f"{name}_KEY") if provider in SERVERS else _key(env, provider),
        body=_body(env) if stage == "LLM" else "",
    )


def _key(env: Mapping[str, str], provider: str) -> str:
    return _text(env, KEYS[provider]) if provider in KEYS else ""


def _choice(env: Mapping[str, str], name: str, options: tuple[str, ...]) -> str:
    value = _text(env, name).lower() or options[0]
    if value not in options:
        raise SettingsError(f"{name}: expected one of {', '.join(options)}, got another value")
    return value


def _flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    value = _text(env, name).lower()
    if not value:
        return default
    if value in ("on", "1", "true", "yes"):
        return True
    if value in ("off", "0", "false", "no"):
        return False
    raise SettingsError(f"{name}: expected on or off")


def _number[N: (int, float)](env: Mapping[str, str], name: str, default: N, low: N, high: N) -> N:
    value = _text(env, name)
    if not value:
        return default
    try:
        number = type(default)(value)
    except ValueError:
        raise SettingsError(
            f"{name}: expected a {type(default).__name__}, got a text of {len(value)} characters"
        ) from None
    if name == "VOICE_RELAY_TTS_SPEED" and number == number:
        return max(low, min(high, number))
    if not low <= number <= high:
        raise SettingsError(f"{name}: expected a number from {low} to {high}, got one outside")
    return number


def _body(env: Mapping[str, str]) -> str:
    text = _text(env, "VOICE_RELAY_LLM_BODY")
    if not text:
        return ""
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        raise SettingsError(
            "VOICE_RELAY_LLM_BODY: expected a JSON object, got invalid JSON"
        ) from None
    if not isinstance(body, dict):
        raise SettingsError(
            f"VOICE_RELAY_LLM_BODY: expected a JSON object, got {type(body).__name__}"
        )
    return text


def wanted_folders() -> set[str]:
    """Folders kept across restarts; a damaged file starts empty."""
    return _load_folder_list(CONFIG_DIR / "linked.json")


def forgotten_folders() -> set[str]:
    """Folders the operator took off the link until they type /voice-relay there again."""
    return _load_folder_list(CONFIG_DIR / "forgotten.json")


def folder_wanted(folder: str) -> bool:
    if not folder:
        return False
    resolved = str(Path(folder).resolve())
    return resolved in wanted_folders() and resolved not in forgotten_folders()


def _load_folder_list(path: Path) -> set[str]:
    try:
        folders = json.loads(path.read_text(encoding=ENCODING))
        if isinstance(folders, list) and all(isinstance(f, str) for f in folders):
            return set(folders)
    except (OSError, ValueError):
        pass
    return set()


def _write_folder_list(path: Path, folders: set[str]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG_DIR / f"{path.stem}-{secrets.token_hex(8)}.tmp"
    try:
        temporary.write_text(json.dumps(sorted(folders)) + "\n", encoding=ENCODING)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def remember_folder(folder: str, *, forget: bool = False) -> None:
    if not folder:
        return
    resolved = str(Path(folder).resolve())
    linked = wanted_folders()
    forgotten = forgotten_folders()
    if forget:
        linked.discard(resolved)
        forgotten.add(resolved)
    else:
        linked.add(resolved)
        forgotten.discard(resolved)
    _write_folder_list(CONFIG_DIR / "linked.json", linked)
    _write_folder_list(CONFIG_DIR / "forgotten.json", forgotten)
