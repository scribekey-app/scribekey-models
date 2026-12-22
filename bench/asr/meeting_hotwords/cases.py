"""50-clip synthetic meeting benchmark for ephemeral calendar hotwords.

Modeled on ``bench/asr/entities/cases.py``. Defines 10 realistic meetings with 5 clips each
(50 clips total). Each meeting carries 5 to 15 ephemeral hotwords (non-owner attendee names and
sanitized project/title terms), mixing spoken and unspoken names across its clips, including
negative-control clips with zero meeting terms spoken so unsaid-attendee false insertions can be
measured accurately at HOTWORDS_SCORE = 1.5.

Each clip marks spoken meeting terms as ``{Written|spoken}``: the reference keeps the written
form, while TTS voices read the spoken phonetic respelling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_SPEECH_HOTWORDS = 100
MAX_EPHEMERAL_HOTWORDS = 25
HOTWORDS_SCORE = 1.5

VOICES = ["Samantha", "Daniel", "Karen", "Moira", "Rishi"]

# 75 static dictionary words so adding up to 15 ephemeral meeting terms stays <= 100 words.
STATIC_DICTIONARY: list[str] = [
    "Kubernetes",
    "Terraform",
    "Grafana",
    "Prometheus",
    "PostgreSQL",
    "Drizzle",
    "Vercel",
    "LiveKit",
    "Tailscale",
    "Unraid",
    "Proxmox",
    "Jellyfin",
    "Immich",
    "Vikunja",
    "Nextcloud",
    "Zigbee2MQTT",
    "Mosquitto",
    "Traefik",
    "Caddy",
    "Authentik",
    "Keycloak",
    "Kotlin",
    "Gradle",
    "Jetpack Compose",
    "detekt",
    "Robolectric",
    "Redroid",
    "sherpa-onnx",
    "ONNX",
    "Whisper",
    "Parakeet",
    "LiteRT",
    "Hugging Face",
    "Cloudflare",
    "Wrangler",
    "Supabase",
    "Neon",
    "Clerk",
    "Turborepo",
    "pnpm",
    "Biome",
    "Vite",
    "Svelte",
    "htmx",
    "gRPC",
    "protobuf",
    "Kafka",
    "Redis",
    "ClickHouse",
    "DuckDB",
    "Strava",
    "Zwift",
    "parkrun",
    "Garmin",
    "Wahoo",
    "Komoot",
    "Ottolenghi",
    "gochujang",
    "za'atar",
    "kombucha",
    "ashwagandha",
    "Lexapro",
    "Duolingo",
    "Anki",
    "Jira",
    "Confluence",
    "Linear",
    "Figma",
    "OKR",
    "RFC",
    "SLA",
    "Warrandyte",
    "Mooroolbark",
    "Healesville",
    "Tullamarine",
]


@dataclass(frozen=True)
class MeetingScenario:
    meeting_id: str
    title: str
    attendees: tuple[str, ...]
    title_terms: tuple[str, ...]
    sentences: tuple[str, ...]

    @property
    def ephemeral_terms(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for term in (*self.attendees, *self.title_terms):
            key = term.strip().lower()
            if key and key not in seen:
                seen.add(key)
                result.append(term.strip())
        return result


MEETINGS: tuple[MeetingScenario, ...] = (
    MeetingScenario(
        meeting_id="m01-kestrel-sync",
        title="Kestrel Robotics Fernhaven LidarMesh Weekly Sync",
        attendees=("Saoirse", "Niamh", "Aoife", "Tadhg", "Siobhan", "Ruairí", "Caoimhe"),
        title_terms=("Kestrel Robotics", "Fernhaven", "LidarMesh"),
        sentences=(
            "{Saoirse|sear sha} confirmed the {LidarMesh|lidar mesh} calibration passed overnight.",
            "Can {Niamh|Neeve} and {Aoife|eefa} review the {Fernhaven|fern haven} field report?",
            "{Tadhg|Tige} said {Kestrel Robotics|kestrel robotics} ships the bracket on Friday.",
            "{Siobhan|shiv awn} is pairing on the sensor harness after lunch.",
            "Let's keep the agenda short and wrap up ten minutes early today.",
        ),
    ),
    MeetingScenario(
        meeting_id="m02-quillon-demo",
        title="Quillon Pathweaver Hoverline Demo Prep",
        attendees=("Thanh Nguyen", "Bartosz", "Wojciech", "Dagný", "Joaquín", "Xiaoling"),
        title_terms=("Quillon", "Pathweaver", "Hoverline"),
        sentences=(
            "{Thanh Nguyen|tan new yen} is walking through the {Quillon|quill on} prototype first.",
            "{Bartosz|bar tosh} and {Wojciech|voy check} fixed the {Pathweaver|path weaver} timeout.",
            "{Dagný|dag nee} updated the slides for the {Hoverline|hover line} chassis test.",
            "Does {Xiaoling|shao ling} have the final latency numbers ready?",
            "Please mute your microphone when you are not speaking.",
        ),
    ),
    MeetingScenario(
        meeting_id="m03-argosense-design",
        title="ArgoSense Torquebox Sprocketeer Design Review",
        attendees=(
            "Oisín",
            "Pádraig",
            "Gráinne",
            "Ngaio",
            "Anahera",
            "Kiri",
            "Priyanka",
            "Siddharth",
            "Lachlan",
            "Mackenzie",
            "Zoë",
        ),
        title_terms=("ArgoSense", "Torquebox", "Sprocketeer"),
        sentences=(
            "{Oisín|oh sheen} and {Pádraig|paw rig} wired the {ArgoSense|argo sense} board.",
            "{Gráinne|grawn ya} wants {Torquebox|torque box} telemetry logged every second.",
            "{Ngaio|nye oh} demonstrated {Sprocketeer|sprocket ear} climbing the ramp.",
            "{Priyanka|pree yanka} and {Siddharth|sid art} will verify the thermal limits.",
            "We have ten minutes left for open questions before we close.",
        ),
    ),
    MeetingScenario(
        meeting_id="m04-veldt-infra",
        title="VeldtCore CinderDB Failover Triage",
        attendees=("Aisling", "Eoghan", "Ciarán", "Fionnuala", "Mairead", "Seamus"),
        title_terms=("VeldtCore", "CinderDB"),
        sentences=(
            "{Aisling|ash ling} spotted the replication lag on {CinderDB|sinder D B}.",
            "{Eoghan|owen} rolled back the {VeldtCore|velt core} routing table this morning.",
            "{Ciarán|keer awn} is drafting the postmortem with exact timestamps.",
            "Ask {Fionnuala|fin oo la} to check the backup snapshot checksums.",
            "Everything else on the dashboard looks completely steady right now.",
        ),
    ),
    MeetingScenario(
        meeting_id="m05-solstice-mobile",
        title="SolsticePay Wayfarer Checkout Review",
        attendees=("Chloé", "Sébastien", "Maëlle", "Théo", "Inès", "Mathilde", "Gaspard"),
        title_terms=("SolsticePay", "Wayfarer"),
        sentences=(
            "{Chloé|klo ee} tested the {SolsticePay|solstice pay} sheet on three phones.",
            "{Sébastien|seb ast yen} and {Maëlle|my ell} simplified the {Wayfarer|way fairer} flow.",
            "{Théo|tay oh} confirmed the receipt export matches the new schema.",
            "Can {Inès|ee ness} sign off on the accessibility contrast?",
            "I will send the updated notes right after this call ends.",
        ),
    ),
    MeetingScenario(
        meeting_id="m06-talon-ml",
        title="TalonASR BrambleEval Quantization Check-in",
        attendees=("Krzysztof", "Małgorzata", "Zbigniew", "Agnieszka", "Piotr", "Ewa"),
        title_terms=("TalonASR", "BrambleEval"),
        sentences=(
            "{Krzysztof|kshish toff} ran {BrambleEval|bramble e val} across all five accents.",
            "{Małgorzata|mal go zha ta} compared {TalonASR|talon A S R} against the baseline.",
            "{Zbigniew|zbig nyev} trimmed twelve megabytes from the decoder weights.",
            "{Agnieszka|ag nyesh ka} will publish the table before noon.",
            "The build pipeline is green and no tests are flaky today.",
        ),
    ),
    MeetingScenario(
        meeting_id="m07-fjord-data",
        title="FjordStream Skagen Warehouse Planning",
        attendees=("Søren", "Freja", "Mikkel", "Astrid", "Niels", "Signe", "Kasper", "Maja"),
        title_terms=("FjordStream", "Skagen"),
        sentences=(
            "{Søren|soren} partitioned the {FjordStream|fyord stream} events by region.",
            "{Freja|fray ya} and {Mikkel|mick el} migrated the {Skagen|skah gen} pipeline.",
            "{Astrid|as trid} flagged a spike in late-arriving records.",
            "{Signe|seeg neh} is reviewing the retention window with legal.",
            "Let's check back on Thursday once the backfill completes.",
        ),
    ),
    MeetingScenario(
        meeting_id="m08-marigold-ops",
        title="MarigoldNet Sunburst Incident Debrief",
        attendees=("Ananya", "Rohan", "Devika", "Vikram", "Meenakshi", "Karthik", "Shreya"),
        title_terms=("MarigoldNet", "Sunburst"),
        sentences=(
            "{Ananya|ah nan ya} isolated the {MarigoldNet|marigold net} packet drops.",
            "{Devika|dev ee ka} and {Meenakshi|mee nak shee} patched {Sunburst|sun burst}.",
            "{Karthik|kar tick} verified the failover drill took under four seconds.",
            "{Shreya|shray ya} updated the on-call runbook for next week.",
            "Thanks everyone for jumping in so quickly over the weekend.",
        ),
    ),
    MeetingScenario(
        meeting_id="m09-cairn-hardware",
        title="CairnWave Lochan Antenna Verification",
        attendees=("Hamish", "Catriona", "Callum", "Iona", "Ewan", "Morag"),
        title_terms=("CairnWave", "Lochan"),
        sentences=(
            "{Catriona|ka tree na} measured the {CairnWave|cairn wave} gain in the chamber.",
            "{Hamish|hay mish} and {Callum|cal um} tuned the {Lochan|lock an} enclosure.",
            "{Iona|eye oh na} logged the battery drain over eight hours.",
            "{Morag|more ag} will share the CAD revisions this afternoon.",
            "We can order the second batch as soon as the lab signs off.",
        ),
    ),
    MeetingScenario(
        meeting_id="m10-tamarack-launch",
        title="TamarackDocs Halcyon Launch Readiness",
        attendees=(
            "Yuki",
            "Haruto",
            "Keiko",
            "Daichi",
            "Satoshi",
            "Aiko",
            "Kenji",
            "Natsumi",
            "Takashi",
        ),
        title_terms=("TamarackDocs", "Halcyon"),
        sentences=(
            "{Keiko|kay ko} finished the {TamarackDocs|tamarack docs} migration guide.",
            "{Haruto|ha roo to} and {Daichi|die chee} verified {Halcyon|hal see on} search.",
            "{Satoshi|sa toe shee} checked the offline fallback on airplane mode.",
            "{Natsumi|nat soo mee} is coordinating the release checklist with support.",
            "No blockers remain, so we are ready to ship tomorrow morning.",
        ),
    ),
)

_MARK = re.compile(r"\{([^|}]+)\|([^}]+)\}")


def reference(sentence: str) -> str:
    return _MARK.sub(lambda m: m.group(1), sentence)


def spoken(sentence: str) -> str:
    return _MARK.sub(lambda m: m.group(2), sentence)


def terms(sentence: str) -> list[str]:
    return [m.group(1) for m in _MARK.finditer(sentence)]


def merge_hotwords(
    ephemeral: list[str],
    static_words: list[str] = STATIC_DICTIONARY,
    max_ephemeral: int = MAX_EPHEMERAL_HOTWORDS,
    max_total: int = MAX_SPEECH_HOTWORDS,
) -> list[str]:
    """Merge ephemeral meeting terms ahead of static dictionary hints within the 100-word cap."""
    seen: set[str] = set()
    merged: list[str] = []
    for raw in ephemeral:
        clean = " ".join(raw.replace("/", " ").split())
        if not clean:
            continue
        k = clean.lower()
        if k in seen:
            continue
        seen.add(k)
        merged.append(clean)
        if len(merged) >= min(max_ephemeral, max_total):
            break
    for raw in static_words:
        if len(merged) >= max_total:
            break
        clean = " ".join(raw.replace("/", " ").split())
        if not clean:
            continue
        k = clean.lower()
        if k in seen:
            continue
        seen.add(k)
        merged.append(clean)
    return merged


def all_clips() -> list[dict]:
    """Return all 50 synthetic meeting clips with spoken and unspoken meeting term metadata."""
    clips: list[dict] = []
    clip_index = 0
    for meeting in MEETINGS:
        meeting_terms = meeting.ephemeral_terms
        for sentence_idx, sentence in enumerate(meeting.sentences):
            voice = VOICES[clip_index % len(VOICES)]
            spoken_terms = terms(sentence)
            spoken_keys = {t.lower() for t in spoken_terms}
            unspoken_terms = [t for t in meeting_terms if t.lower() not in spoken_keys]
            clips.append(
                {
                    "id": f"{meeting.meeting_id}-{sentence_idx:02d}-{voice.lower()}",
                    "clipIndex": clip_index,
                    "meetingId": meeting.meeting_id,
                    "meetingTitle": meeting.title,
                    "voice": voice,
                    "ref": reference(sentence),
                    "spoken": spoken(sentence),
                    "spokenTerms": spoken_terms,
                    "unspokenTerms": unspoken_terms,
                    "ephemeralTerms": meeting_terms,
                }
            )
            clip_index += 1
    return clips
