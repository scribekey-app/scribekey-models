"""Synthetic entity set: a fictional user's Dictionary and sentences that use it. No real dictation.

Each sentence marks a Dictionary term as {Written|spoken}: the reference keeps the written form, the
text-to-speech voice reads the spoken form (a phonetic respelling where a voice would mispronounce the
spelling). Terms and the first 40 sentences come from ScribeKey's vocabulary rerank set
(scripts/research/vocabulary_rerank/dataset.py, #717); the rest were written for this bench to cover
more of the list. Sentences without a term check that hints force nothing in.
"""

import re

DICTIONARY = [
    "Saoirse", "Niamh", "Aoife", "Tadhg", "Siobhan", "Ruairí", "Caoimhe", "Oisín", "Pádraig", "Gráinne",
    "Thanh", "Nguyen", "Xiaoling", "Joaquín", "Dagný", "Bartosz", "Wojciech", "Ngaio", "Anahera", "Kiri",
    "Priyanka", "Siddharth", "Lachlan", "Mackenzie", "Zoë",
    "Kestrel Robotics", "Fernhaven", "Hoverline", "Quillon", "ArgoSense", "LidarMesh", "Pathweaver",
    "Torquebox", "Sprocketeer", "OKR", "RFC", "SLA", "Jira", "Confluence", "Linear", "Figma",
    "Kubernetes", "Terraform", "Grafana", "Prometheus", "PostgreSQL", "Drizzle", "Vercel", "LiveKit",
    "Tailscale", "Unraid", "Proxmox", "Jellyfin", "Immich", "Vikunja", "Nextcloud", "Zigbee2MQTT",
    "Mosquitto", "Traefik", "Caddy", "Authentik", "Keycloak", "Kotlin", "Gradle", "Jetpack Compose",
    "detekt", "Robolectric", "Redroid", "sherpa-onnx", "ONNX", "Whisper", "Parakeet", "LiteRT",
    "Hugging Face", "Cloudflare", "Wrangler", "Supabase", "Neon", "Clerk", "Turborepo", "pnpm",
    "Biome", "Vite", "Svelte", "htmx", "gRPC", "protobuf", "Kafka", "Redis", "ClickHouse", "DuckDB",
    "Warrandyte", "Mooroolbark", "Kalorama", "Healesville", "Yarra Glen", "Dandenong", "Tullamarine",
    "Wangaratta", "Koonwarra", "Mallacoota",
    "Strava", "Zwift", "parkrun", "Garmin", "Wahoo", "Komoot", "bouldering", "Ottolenghi", "gochujang",
    "za'atar", "kombucha", "ashwagandha", "Lexapro", "physiotherapist", "Duolingo", "Anki",
]

SENTENCES = [
    # From the rerank set, respelled the way it lists the misheard form.
    "Hey, can you ask {Saoirse|sear sha} if she can cover the stand-up tomorrow?",
    "{Niamh|Neeve} and {Aoife|eefa} are coming over for dinner on Saturday.",
    "{Tadhg|Tige} said the {Kubernetes|cube er net ees} upgrade broke the ingress again.",
    "We need to move the {Terraform|terra form} state into the new bucket before Friday.",
    "The {Grafana|gra fah na} dashboard shows the latency spike started around two.",
    "Remind me to renew the domain on {Cloudflare|cloud flare} and update the {Wrangler|wrangler} config.",
    "{Siobhan|shiv awn} wants the {PostgreSQL|post gress Q L} migration reviewed by end of day.",
    "Book a physio appointment and tell the {physiotherapist|physio therapist} my knee is worse.",
    "I ran ten K at {parkrun|park run} this morning and it synced to {Strava|strahva} straight away.",
    "The {Jellyfin|jelly fin} server on {Unraid|un raid} keeps dropping the 4K transcode.",
    "Move all the photos from Google into {Immich|imm itch} on the home lab.",
    "Add a task in {Vikunja|vee koon ya} to fix the {Zigbee2MQTT|zig bee two M Q T T} bridge.",
    "{Kestrel Robotics|kestrel robotics} all-hands is moved to Thursday at ten.",
    "The {Fernhaven|fern haven} pilot needs the {LidarMesh|lidar mesh} firmware by next sprint.",
    "Can we get {Pathweaver|path weaver} running on the {Hoverline|hover line} chassis?",
    "Write an {RFC|R F C} for moving the build to {Turborepo|turbo repo} and {pnpm|P N P M}.",
    "The {detekt|detect} rules are failing because {Robolectric|robo electric} changed the SDK.",
    "Try {Parakeet|parakeet} instead of {Whisper|whisper} for the on-device model.",
    "Export the {sherpa-onnx|sherpa onyx} model and push it to {Hugging Face|hugging face}.",
    "Pick up {gochujang|go chew jang} and {za'atar|zah tar} on the way home.",
    "{Ruairí|rory} and {Caoimhe|kweeva} are driving down from {Wangaratta|wang a ratta} tonight.",
    "The drive from {Warrandyte|warren dite} to {Healesville|heels ville} takes about forty minutes.",
    "{Dagný|dag nee} shared the {Figma|fig ma} file for the onboarding flow.",
    "{Bartosz|bar tosh} and {Wojciech|voy check} are both out on leave next week.",
    "{Thanh|tan} {Nguyen|new yen} is presenting the {Quillon|quill on} demo on Monday.",
    "The {Traefik|traffic} proxy on the home lab needs a new cert from {Caddy|caddy}.",
    "Log the {bouldering|bouldering} session in {Garmin|garmin} and set a new {Zwift|zwift} workout.",
    "I'm forty days into my {Duolingo|duo lingo} streak and {Anki|ankee} reviews are piling up.",
    "Check whether {ClickHouse|click house} or {DuckDB|duck D B} is faster for the event table.",
    "Set up {Authentik|off ten tik} in front of {Nextcloud|next cloud} so the family can sign in.",
    "Tell the team the {SLA|S L A} deadline is still on track.",
    # Written for this bench: the rest of the list.
    "{Oisín|oh sheen} and {Pádraig|paw rig} land at {Tullamarine|tulla ma reen} at six.",
    "{Gráinne|grawn ya} sent the {OKR|O K R} draft to {Xiaoling|shao ling} for review.",
    "{Joaquín|wah keen} moved the {Jira|jeera} tickets into the {Confluence|confluence} page.",
    "{Ngaio|nye oh} and {Anahera|ah na heh ra} are walking the dog in {Kalorama|kala rama}.",
    "{Kiri|kee ree} booked a table at the {Ottolenghi|otto lengee} place in {Dandenong|dandy nong}.",
    "{Priyanka|pree yanka} and {Siddharth|sid art} are on call for the {Redis|reddis} cluster.",
    "{Lachlan|lock lan} said the {Kafka|kafka} consumer lags behind the {gRPC|G R P C} gateway.",
    "{Mackenzie|mac kenzie} and {Zoë|zoey} are camping at {Mallacoota|mala coota} this weekend.",
    "The {ArgoSense|argo sense} board talks to the {Torquebox|torque box} over {protobuf|proto buff}.",
    "{Sprocketeer|sprocket ear} is the name of the new demo robot.",
    "Track the bug in {Linear|linear} and link the {Vercel|ver sell} preview.",
    "Restart {Prometheus|pro mee thee us} on the {Proxmox|prox mox} host.",
    "The {Drizzle|drizzle} schema needs a migration before we deploy to {Supabase|soopa base}.",
    "Add {LiveKit|live kit} to the call service and put it behind {Tailscale|tail scale}.",
    "The {Mosquitto|mosquito} broker crashed again after the update.",
    "Switch the login from {Keycloak|key cloak} to {Clerk|clerk} next quarter.",
    "Port the screen to {Jetpack Compose|jetpack compose} and bump {Gradle|gray dull}.",
    "Write the module in {Kotlin|kotlin} and run it on {Redroid|red roid}.",
    "Convert the model to {ONNX|onnix} and then to {LiteRT|lite R T}.",
    "Use {Biome|bio m} instead of prettier and build with {Vite|veet}.",
    "Rewrite the form in {Svelte|svelt} or keep it in {htmx|H T M X}.",
    "The {Neon|neon} database branch is ready for the preview.",
    "Pair the {Wahoo|wa hoo} sensor and plan the ride on {Komoot|ko moot}.",
    "I started taking {ashwagandha|ash wa gandha} and cut back on {kombucha|com boo cha}.",
    "The doctor raised my {Lexapro|lex a pro} dose last week.",
    "We're meeting at the bakery in {Yarra Glen|yarra glen} before heading to {Koonwarra|koon wora}.",
    "My sister just moved to {Mooroolbark|moo rool bark}.",
    # Nothing from the Dictionary.
    "Let's grab a cup of tea at the cafe and catch up after lunch.",
    "The dog chewed the remote again, so we need a new one.",
    "Can you send me the address for the party on Saturday?",
    "Remember to buy milk, eggs and bread on the way home.",
    "The meeting ran long, so I'll call you back in ten minutes.",
    "We had a really calm weekend, just reading and walking.",
    "Put the kettle on and grab the biscuits from the pantry.",
    "The neon sign at the bar was flickering all night.",
    "I need to sort the list before we merge it.",
    "The car needs new tyres before the long drive.",
]

VOICES = ["Samantha", "Daniel", "Karen", "Moira", "Rishi"]

_MARK = re.compile(r"\{([^|}]+)\|([^}]+)\}")


def reference(sentence: str) -> str:
    return _MARK.sub(lambda m: m.group(1), sentence)


def spoken(sentence: str) -> str:
    return _MARK.sub(lambda m: m.group(2), sentence)


def terms(sentence: str) -> list[str]:
    return [m.group(1) for m in _MARK.finditer(sentence)]
