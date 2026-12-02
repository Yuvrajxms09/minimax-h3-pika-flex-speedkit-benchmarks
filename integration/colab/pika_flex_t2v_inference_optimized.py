"""Pika Flex T2V inference with an explicit SpeedKit optimization arm."""
import json
import os
import re
from pathlib import Path


GEMINI_MODEL = "gemini-2.5-flash"
DERIVED_GUIDE_MODE = "T2V"
DERIVED_GUIDE_VERSION = "embedded-production-t2v-v2"
DERIVED_GUIDE = """MiniMax H3 T2V production rewrite guide

Purpose:
Transform the user's text into a faithful audiovisual prompt. Preserve the requested subjects, count, identity, relationships, actions, setting, style, dialogue, language, sound, and music. Never replace a neutral term such as person or people with an inferred gender, age, ethnicity, profession, or appearance.

Required output:
Return only these three sections, exactly once and in this order:
integrated_multimodal_description: [Shot 1] ...
overall_soundscape: ...
non_diegetic_music: ...

Speech-intent rules:
- Infer intent from meaning, not keyword matching. A human merely appearing does not imply speech.
- When one or more animate participants are asked to speak, say, tell, ask, answer, explain, present, narrate, interview, discuss, debate, converse, talk, or verbally argue, intelligible vocalization is intended unless the user explicitly makes it silent, non-verbal, written, muted, unheard, or indistinct.
- Do not treat non-speaking uses such as a document discussing a topic, a sign saying text, or a film exploring a theme as speech.
- For a requested discussion, debate, interview, or conversation without supplied words, generate at least one short, natural, topic-specific intelligible <d> dialogue block. Additional turns are optional.
- If the user supplies exact spoken words, preserve them verbatim. Additional dialogue may be added only when it remains consistent with the request; it is not required.
- Murmurs, chatter, mumbling, or indistinct voices may be used as context-appropriate background ambience, but they cannot be the only representation of requested intelligible communication.
- Write every generated speaker turn in its own <d> block. When multiple turns are generated, identify each speaker immediately before the block using stable parenthesized IDs such as (S1) and (S2). Use the literal grammar <d>[Language] spoken words</d>. For example: The first developer (S1) says: <d>[English] Rust improves safety.</d> The second developer (S2) replies: <d>[English] Python ships faster.</d>
- The square brackets around the language are mandatory. <d>English words</d>, <d>English> words</d>, and <d>[English]> words</d> are invalid. Never put S1:, S2:, stage directions, quotation marks, or sound descriptions inside <d>.
- Keep speaker IDs stable and turns in playback order. Keep dialogue naturally concise for the requested duration.
- Preserve exact user-supplied dialogue verbatim. Infer its language; default to English only when unspecified.
- Explicit silence, non-verbal communication, and no-speech constraints override conversational verbs. In those cases, emit no <d> block and explicitly prohibit dialogue, speech, narration, singing, and indistinct human vocalization.

Writing rules:
- Start [Shot 1] without a timestamp. Add later shots only when the request requires a cut; use increasing timestamps within the supplied duration.
- Make motion physically clear and temporally plausible. Camera movement may be added when it supports the requested action.
- You may add restrained cinematic staging, ambience, and physical action sounds, but do not invent identity or appearance attributes.
- Do not introduce unrequested people, objects, locations, plot events, visible text, speech, narration, singing, music, or background voices.
- Put all dialogue, narration, singing, and every <d> block only inside integrated_multimodal_description, attached to the corresponding speaker and action. Never place or repeat spoken words in overall_soundscape or non_diegetic_music.
- overall_soundscape summarizes only ambient sound, physical action sounds, and non-verbal human sounds. Respect any explicit silence or no-background-voices constraint.
- non_diegetic_music contains audience-only music when requested; otherwise write N/A.

Factuality rule:
Every concrete identity, appearance, clothing, object, location, lighting, or scene fact must come from the user's text. Generic camera and motion language is permitted; unsupported visual characterization is forbidden.
"""


def _guide_bundle(mode):
    if mode != DERIVED_GUIDE_MODE:
        raise ValueError(f"This cell contains the {DERIVED_GUIDE_MODE} guide, not {mode}.")
    return DERIVED_GUIDE, DERIVED_GUIDE_VERSION


def _api_key():
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if key:
        return key
    try:
        from google.colab import userdata

        return (userdata.get("GOOGLE_API_KEY") or "").strip()
    except Exception:
        return ""


ASPECT_RATIO_PRESETS = {
    "Vertical 9:16": (9, 16),
    "Widescreen 16:9": (16, 9),
    "Square 1:1": (1, 1),
    "Portrait 4:5": (4, 5),
    "Portrait 2:3": (2, 3),
    "Standard 4:3": (4, 3),
    "Portrait 3:4": (3, 4),
    "Photo 3:2": (3, 2),
    "Cinematic 21:9": (21, 9),
}


def _resolve_canvas(max_resolution, selection, source_dimensions=None):
    max_resolution = int(max_resolution)
    if max_resolution < 32:
        raise ValueError("MAX_OUTPUT_RESOLUTION must be at least 32.")
    aligned_max = max_resolution // 32 * 32
    selection = str(selection).strip()
    if selection.startswith("Match "):
        if not source_dimensions or min(source_dimensions) <= 0:
            raise ValueError(f"{selection} requires a readable visual reference.")
        ratio = float(source_dimensions[0]) / float(source_dimensions[1])
    elif selection in ASPECT_RATIO_PRESETS:
        ratio_width, ratio_height = ASPECT_RATIO_PRESETS[selection]
        ratio = ratio_width / ratio_height
    else:
        raise ValueError(f"Unknown ASPECT_RATIO: {selection}")
    if ratio < 1 / 8 or ratio > 8:
        raise ValueError("Aspect ratio must be between 1:8 and 8:1.")
    if ratio >= 1:
        width = aligned_max
        height = max(32, min(aligned_max, round((aligned_max / ratio) / 32) * 32))
    else:
        height = aligned_max
        width = max(32, min(aligned_max, round((aligned_max * ratio) / 32) * 32))

    return width, height


def _strip_fences(text):
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _normalize(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _dialogue_blocks(text):
    return [
        _normalize(value)
        for value in re.findall(
            r"<d>\s*\[[^]]+\]\s*(.*?)</d>",
            str(text or ""),
            re.IGNORECASE | re.DOTALL,
        )
    ]


def _tagged_dialogue(user_prompt):
    return [
        _normalize(value)
        for value in re.findall(
            r"<d>\s*\[[^]]+\]\s*(.*?)</d>",
            str(user_prompt or ""),
            re.IGNORECASE | re.DOTALL,
        )
        if _normalize(value)
    ]


def _quoted_literals(user_prompt):
    return [
        _normalize(value)
        for value in re.findall(r'["“]([^"”]+)["”]', str(user_prompt or ""))
        if _normalize(value)
    ]


def _validate_structure(text):
    text = _strip_fences(text)
    if not text:
        raise ValueError("Gemini returned an empty prompt.")
    required = [
        "integrated_multimodal_description",
        "overall_soundscape",
        "non_diegetic_music",
    ]
    actual = re.findall(
        r"(?m)^(" + "|".join(required) + r"):\s*",
        text,
    )
    if actual != required:
        raise ValueError(f"T2V sections are invalid or out of order: {actual}")
    integrated_match = re.search(
        r"(?ms)^integrated_multimodal_description:\s*(.*?)^overall_soundscape:",
        text,
    )
    if not integrated_match or not integrated_match.group(1).lstrip().startswith("[Shot 1]"):
        raise ValueError("integrated_multimodal_description must begin with [Shot 1].")
    return text


def _audit_content(text, user_prompt):
    candidate = _strip_fences(text)
    issues = []
    literal_preservation_issue = False
    if not candidate:
        return candidate, ["Gemini returned an empty prompt."], False

    try:
        _validate_structure(candidate)
    except ValueError as exc:
        issues.append(str(exc))

    blocks = _dialogue_blocks(candidate)
    opening_tags = len(re.findall(r"<d\b", candidate, re.IGNORECASE))
    closing_tags = len(re.findall(r"</d>", candidate, re.IGNORECASE))
    if opening_tags != closing_tags or opening_tags != len(blocks):
        issues.append("Dialogue tags are malformed or missing a [Language] marker.")
    integrated_match = re.search(
        r"(?ms)^integrated_multimodal_description:\s*(.*?)^overall_soundscape:",
        candidate,
    )
    integrated_opening_tags = len(
        re.findall(r"<d\b", integrated_match.group(1), re.IGNORECASE)
    ) if integrated_match else 0
    if opening_tags and integrated_opening_tags != opening_tags:
        issues.append("Dialogue must appear only inside integrated_multimodal_description.")

    expected_dialogue = _tagged_dialogue(user_prompt)
    if expected_dialogue and blocks != expected_dialogue:
        issues.append("Explicit <d> dialogue was altered, omitted, or supplemented.")
        literal_preservation_issue = True

    normalized_candidate = _normalize(candidate)
    missing_literals = [
        literal for literal in _quoted_literals(user_prompt)
        if literal not in normalized_candidate
    ]
    if missing_literals:
        issues.append("Quoted user text was altered or omitted.")
        literal_preservation_issue = True

    return candidate, issues, literal_preservation_issue


def rewrite_h3_prompt(
    user_prompt,
    duration_seconds,
    canvas_width,
    canvas_height,
    aspect_label,
    model=GEMINI_MODEL,
):
    original_prompt = str(user_prompt or "").strip()
    api_key = _api_key()
    if not api_key:
        warning = (
            "Gemini prompt enhancement is unavailable because GOOGLE_API_KEY is not "
            "configured; using the original prompt."
        )
        return original_prompt, "original prompt fallback", [warning]
    if duration_seconds is None or float(duration_seconds) <= 0:
        raise ValueError("duration_seconds must be greater than zero.")
    if int(canvas_width) <= 0 or int(canvas_height) <= 0:
        raise ValueError("Canvas dimensions must be positive.")

    guide, guide_source = _guide_bundle("T2V")
    soft_dialogue_word_target = max(4, round(float(duration_seconds) * 3.0))
    system_instruction = f"""You are the final MiniMax H3 T2V prompt writer.
Follow the supplied guide and return only the final prompt, with no commentary or markdown fences.

Preserve the user's requested subjects, cardinality, relationships, actions, setting, style, camera behavior, timing, sound, music, named entities, visible text, and literal wording. T2V has no visual reference, so expand scene, motion, composition, and audiovisual details only when useful and consistent with the request. Do not add concrete identity, demographic, appearance, clothing, object, location, plot, or character facts that conflict with or unnecessarily narrow the user's request.

You are the semantic authority for speech intent. Determine from the complete request whether intelligible speech, dialogue, narration, singing, or another vocalization is intended. Human presence alone does not create speech intent. Action-only, visual-only, explicitly silent, and ambience-only requests must contain no generated speech. If vocalization is intended and exact words were not supplied, create short, natural, topic-specific words that fit the requested duration. If exact words are supplied in an existing <d> block, quotation marks, or clearly introduced as what a speaker says, preserve them verbatim. Infer language from the request and spoken words; default to English only when unspecified. Follow the guide's conversational-intent, speaker-turn, and dialogue-tag rules exactly. When dialogue is absent, explicitly state that no dialogue, speech, singing, narration, or indistinct human vocalization is heard.
Every <d> block must appear inside integrated_multimodal_description immediately after its speaker's action. overall_soundscape may summarize ambience and non-verbal sounds only; never place or repeat dialogue, narration, lyrics, or spoken words there.
Generated-dialogue pacing target: aim for no more than {soft_dialogue_word_target} spoken words total across all newly generated <d> blocks for this {float(duration_seconds):.2f}-second video. This is soft guidance, not a validation rule: exceed it only when necessary for coherence. Exact user-supplied dialogue is exempt and must never be shortened, paraphrased, or rejected to meet the target.

Describe actions and speech in playback order. Use timestamps only when multiple actions, dialogue turns, or cuts benefit from explicit timing. Keep every timestamp inside the requested duration, do not force speech to begin at a fixed time, and do not invent a cut merely to delay speech.

Return exactly these sections in order:
integrated_multimodal_description:
overall_soundscape:
non_diegetic_music:
Begin integrated_multimodal_description with [Shot 1]. Set non_diegetic_music to N/A unless audience-only music is explicitly requested.

GUIDE SOURCE: {guide_source}
GUIDE:
{guide}
"""
    request = f"""MODE: T2V
DURATION: {float(duration_seconds):.2f} seconds
TARGET CANVAS: {int(canvas_width)}x{int(canvas_height)} ({aspect_label or 'resolved canvas'})

USER REQUEST:
{original_prompt}
"""

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=[types.Content(role="user", parts=[types.Part(text=request)])],
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                max_output_tokens=5000,
            ),
        )
    except Exception as exc:
        warning = (
            f"Gemini prompt enhancement failed ({type(exc).__name__}: {exc}); "
            "using the original prompt."
        )
        return original_prompt, "original prompt fallback", [warning]

    try:
        candidate, issues, literal_preservation_issue = _audit_content(
            response.text,
            original_prompt,
        )
    except Exception as exc:
        candidate = _strip_fences(response.text)
        issues = [f"Prompt audit failed non-fatally ({type(exc).__name__}: {exc})."]
        literal_preservation_issue = False

    if not candidate:
        return original_prompt, "original prompt fallback", issues
    if literal_preservation_issue:
        issues.append("Using the original prompt to preserve the user's literal text exactly.")
        return original_prompt, "original prompt fallback", issues

    source = f"{model} | guide: {guide_source}"
    if issues:
        source += " | non-blocking audit warnings"
    return candidate, source, issues


import json, random, time, uuid
from pathlib import Path
import requests
from IPython.display import Video, display

WORK = Path('/workspace') if Path('/workspace').exists() else Path('/content')
COMFY = WORK / 'ComfyUI'
ASSET_CANDIDATES = [
    WORK,
    WORK / 'sample_data',
    Path.cwd(),
    Path.cwd() / 'production_candidate_1',
]
WORKFLOW_NAME = 't2v_v1_pika_flex.json'
WORKFLOW_PATH = next(
    (path / WORKFLOW_NAME for path in ASSET_CANDIDATES if (path / WORKFLOW_NAME).is_file()),
    WORK / WORKFLOW_NAME,
)
PROMPT = 'two man fighting intensely jumping and kicking each other and running while fighting like a movie scene of mission impossible'  # @param {type:'string'}
ENABLE_PROMPT_ENHANCEMENT = True  # @param {type:'boolean'}
ASPECT_RATIO = "Square 1:1"  # @param ["Square 1:1", "Vertical 9:16", "Widescreen 16:9", "Portrait 4:5", "Portrait 2:3", "Standard 4:3", "Portrait 3:4", "Photo 3:2", "Cinematic 21:9"]
MAX_OUTPUT_RESOLUTION = 704  # @param {type:'integer'}
DURATION_SECONDS = 5.0  # @param {type:'number'}
PIKA_SIGMAS = '1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0'
LORA_NAME = 'minimax/pika_h3_flex_fl2va_v1_bf16.safetensors'
LORA_STRENGTH = 1.0
SAMPLER_NAME = 'lcm'
STEP_COUNT = len(PIKA_SIGMAS.split(',')) - 1
SEED = random.randint(0, 2**63 - 1)
COMFY_URL = 'http://127.0.0.1:8188'

# Approved production arms. The notebook is expected to have installed the
# selected custom nodes and the native INT8 ConvRot VAE checkpoint already.
OPTIMIZATION_ATTENTION_BACKEND = os.environ.get(
    'PIKA_FLEX_ATTENTION_BACKEND', 'dense_int8'
).strip().lower()
if OPTIMIZATION_ATTENTION_BACKEND not in {'dense_int8', 'sage'}:
    raise ValueError(
        "PIKA_FLEX_ATTENTION_BACKEND must be 'dense_int8' or 'sage'; "
        'unsupported attention paths are intentionally rejected.'
    )


def _require_node(graph, node_id, class_type):
    node = graph.get(str(node_id))
    if not isinstance(node, dict) or node.get('class_type') != class_type:
        actual = node.get('class_type') if isinstance(node, dict) else None
        raise ValueError(
            f'Node {node_id!r} must be {class_type!r}, got {actual!r}.'
        )
    if not isinstance(node.get('inputs'), dict):
        raise ValueError(f'Node {node_id!r} has no inputs object.')
    return node


def _allocate_node_id(graph):
    numeric_ids = [int(node_id) for node_id in graph if str(node_id).isdigit()]
    return str(max(numeric_ids, default=0) + 1)


def _configure_optimized_t2v_graph(graph):
    """Apply SpeedKit and the native INT8 VAE to the existing T2V graph."""

    required_nodes = {
        '105:6': 'UNETLoader',
        '105:10': 'VAEDecode',
        '105:11': 'VAELoader',
        '105:16': 'BasicGuider',
        '105:104': 'MiniMaxH3ImageToVideo',
        '117': 'LoraLoaderModelOnly',
        '92': 'SaveVideo',
    }
    for node_id, class_type in required_nodes.items():
        _require_node(graph, node_id, class_type)

    if any(
        node.get('class_type') in {'H3SpeedKitOptimize', 'H3VAEInt8Guard'}
        for node in graph.values()
        if isinstance(node, dict)
    ):
        raise ValueError('T2V graph already contains an optimization patch.')

    lora = graph['117']
    lora_inputs = lora['inputs']
    if lora_inputs.get('lora_name') != LORA_NAME:
        raise ValueError(
            f"The T2V graph must use the fixed Pika Flex LoRA {LORA_NAME!r}."
        )
    if lora_inputs.get('strength_model') != LORA_STRENGTH:
        raise ValueError('The T2V graph must use Pika Flex LoRA strength 1.0.')
    if graph['105:16']['inputs'].get('model') != ['117', 0]:
        raise ValueError('T2V BasicGuider must receive the Pika Flex LoRA model.')

    if OPTIMIZATION_ATTENTION_BACKEND == 'dense_int8':
        sage = _require_node(graph, '116', 'PathchSageAttentionKJ')
        if sage['inputs'].get('model') != ['105:6', 0]:
            raise ValueError('T2V Sage node is not connected to the base model.')
        del graph['116']
        lora_inputs['model'] = ['105:6', 0]
    else:
        sage = _require_node(graph, '116', 'PathchSageAttentionKJ')
        if sage['inputs'].get('model') != ['105:6', 0]:
            raise ValueError('T2V Sage node is not connected to the base model.')
        lora_inputs['model'] = ['116', 0]

    speedkit_id = _allocate_node_id(graph)
    graph[speedkit_id] = {
        'class_type': 'H3SpeedKitOptimize',
        'inputs': {
            'enabled': True,
            'strict': True,
            'attention_backend': OPTIMIZATION_ATTENTION_BACKEND,
            'release_embeddings': False,
            'model': ['117', 0],
        },
    }
    graph['105:16']['inputs']['model'] = [speedkit_id, 0]

    video_vae = graph['105:11']
    video_vae['inputs']['vae_name'] = (
        'minimax_h3_video_vae_int8_convrot.safetensors'
    )
    guard_id = _allocate_node_id(graph)
    graph[guard_id] = {
        'class_type': 'H3VAEInt8Guard',
        'inputs': {'vae': ['105:11', 0]},
    }
    graph['105:10']['inputs']['vae'] = [guard_id, 0]
    graph['105:104']['inputs']['vae'] = [guard_id, 0]
    return graph


def assert_optimization_nodes_registered():
    response = requests.get(f'{COMFY_URL}/object_info', timeout=60)
    response.raise_for_status()
    registered = response.json()
    required = {'H3SpeedKitOptimize', 'H3VAEInt8Guard'}
    if OPTIMIZATION_ATTENTION_BACKEND == 'sage':
        required.add('PathchSageAttentionKJ')
    missing = sorted(node_name for node_name in required if node_name not in registered)
    if missing:
        raise RuntimeError(
            'ComfyUI is missing required optimization nodes: ' + ', '.join(missing)
        )

WIDTH, HEIGHT = _resolve_canvas(
    MAX_OUTPUT_RESOLUTION, ASPECT_RATIO,
)
if not WORKFLOW_PATH.is_file():
    raise FileNotFoundError(f'Production workflow not found: {WORKFLOW_PATH}')
if WIDTH <= 0 or HEIGHT <= 0 or WIDTH % 32 or HEIGHT % 32:
    raise ValueError('WIDTH and HEIGHT must be positive multiples of 32.')
if DURATION_SECONDS <= 0:
    raise ValueError('DURATION_SECONDS must be greater than zero.')

def set_input(workflow, node_id, key, value):
    node = workflow.get(str(node_id))
    if not isinstance(node, dict) or key not in node.get('inputs', {}):
        raise KeyError(f'Missing API node/input: {node_id}.{key}')
    node['inputs'][key] = value

def wait_for_completion(prompt_id, queued_at):
    while True:
        if time.perf_counter() - queued_at > 3600:
            raise TimeoutError(f'Timed out waiting for ComfyUI prompt {prompt_id}.')
        response = requests.get(f'{COMFY_URL}/history/{prompt_id}', timeout=15)
        response.raise_for_status()
        entry = response.json().get(prompt_id, {})
        status = entry.get('status') or {}
        if status.get('status_str') == 'error':
            raise RuntimeError(f'ComfyUI workflow failed: {status}')
        if status.get('completed'):
            return entry
        time.sleep(2)

def download_mp4(entry):
    files = [item for bucket in (entry.get('outputs') or {}).values()
             if isinstance(bucket, dict) for values in bucket.values()
             if isinstance(values, list) for item in values
             if isinstance(item, dict) and item.get('filename', '').lower().endswith('.mp4')]
    if not files:
        raise RuntimeError('ComfyUI completed without an MP4 output. Check node 92 and the video output.')
    item = files[0]
    response = requests.get(f'{COMFY_URL}/view', params={
        'filename': item['filename'], 'subfolder': item.get('subfolder', ''),
        'type': item.get('type', 'output')}, timeout=300)
    response.raise_for_status()
    output = COMFY / 'output' / f'minimax_h3_t2v_pika_flex6_{int(time.time())}.mp4'
    output.write_bytes(response.content)
    return output

workflow = json.loads(WORKFLOW_PATH.read_text())
if workflow.get('105:9', {}).get('class_type') != 'ManualSigmas':
    raise ValueError(f'{WORKFLOW_PATH} is not the Pika Flex workflow: node 105:9 must be ManualSigmas.')
if workflow.get('105:14', {}).get('inputs', {}).get('latent_image') != ['105:104', 1]:
    raise ValueError('Pika T2V workflow must use MiniMaxH3ImageToVideo output 1 as latent_image.')
if ENABLE_PROMPT_ENHANCEMENT:
    EFFECTIVE_PROMPT, PROMPT_MODEL, PROMPT_WARNINGS = rewrite_h3_prompt(
        user_prompt=PROMPT,
        duration_seconds=DURATION_SECONDS,
        canvas_width=WIDTH,
        canvas_height=HEIGHT,
        aspect_label=ASPECT_RATIO,
    )
else:
    EFFECTIVE_PROMPT, PROMPT_MODEL, PROMPT_WARNINGS = PROMPT, 'disabled', []
set_input(workflow, '105:104', 'prompt', EFFECTIVE_PROMPT)
set_input(workflow, '118', 'value', HEIGHT)
set_input(workflow, '119', 'value', WIDTH)
set_input(workflow, '105:111', 'value', float(DURATION_SECONDS))
set_input(workflow, '105:15', 'noise_seed', SEED)
set_input(workflow, '105:9', 'sigmas', PIKA_SIGMAS)
set_input(workflow, '105:17', 'sampler_name', SAMPLER_NAME)
set_input(workflow, '117', 'lora_name', LORA_NAME)
set_input(workflow, '117', 'strength_model', LORA_STRENGTH)
set_input(workflow, '92', 'filename_prefix', 'video/MiniMax_H3_T2V_PikaFlex6')
workflow = _configure_optimized_t2v_graph(workflow)
assert_optimization_nodes_registered()

for warning in PROMPT_WARNINGS:
    print(f'Prompt enhancement warning: {warning}')
print(f'Enhanced prompt: {EFFECTIVE_PROMPT}')
print(f'Output: {WIDTH}x{HEIGHT} | Duration: {DURATION_SECONDS:.1f}s | Steps: {STEP_COUNT} | Sampler: {SAMPLER_NAME}')
response = requests.post(f'{COMFY_URL}/prompt', json={'prompt': workflow, 'client_id': str(uuid.uuid4())}, timeout=30)
response.raise_for_status()
prompt_id = response.json()['prompt_id']
queued = time.perf_counter()
entry = wait_for_completion(prompt_id, queued)
completed = time.perf_counter()
output = download_mp4(entry)
print(f'Inference time: {completed - queued:.2f}s')
print(f'Saved: {output}')
display(Video(str(output), embed=True, width=640))
