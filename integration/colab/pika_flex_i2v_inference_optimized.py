"""Pika Flex I2V inference with an explicit SpeedKit optimization arm."""
import json
import os
import random
import re
import shutil
import time
import uuid
from pathlib import Path

import requests
from IPython.display import Video, display


GEMINI_MODEL = "gemini-2.5-flash"
BASE_GUIDE_NAME = "VIDEO_PROMPT_WRITING_GUIDE_base_en.md"

WORK = Path("/workspace") if Path("/workspace").exists() else Path("/content")
COMFY = WORK / "ComfyUI"

WORKFLOW_CANDIDATES = [
    WORK / "production_candidate_1" / "i2v_v1_pika_flex.json",
    WORK / "sample_data" / "i2v_v1_pika_flex.json",
    WORK / "i2v_v1_pika_flex.json",
    Path.cwd() / "production_candidate_1" / "i2v_v1_pika_flex.json",
    Path.cwd() / "i2v_v1_pika_flex.json",
]
WORKFLOW_PATH = next(
    (path for path in WORKFLOW_CANDIDATES if path.is_file()),
    WORKFLOW_CANDIDATES[0],
)

I2V_MODE = "I2V"  # @param ["I2V", "L2V"]

# I2V: first-frame image.
# L2V: final-frame image, unless LAST_FRAME_FILENAME is used instead.
REFERENCE_IMAGE_FILENAME = "/content/ComfyUI/input/I2V__leo_young_face_reference.png"  # @param {type:"string"}

# L2V: optional alternative final-frame image.
# Leave empty for I2V.
LAST_FRAME_FILENAME = ""  # @param {type:"string"}

PROMPT = "make him talk about coding"  # @param {type:"string"}
ENABLE_PROMPT_ENHANCEMENT = True  # @param {type:"boolean"}

ASPECT_RATIO = "Square 1:1"  # @param ["Square 1:1", "Vertical 9:16", "Widescreen 16:9", "Portrait 4:5", "Portrait 2:3", "Standard 4:3", "Portrait 3:4", "Photo 3:2", "Cinematic 21:9"]

MAX_OUTPUT_RESOLUTION = 480  # @param {type:"integer"}
DURATION_SECONDS = 5.0  # @param {type:"number"}

# Fixed Pika Flex settings. The seven sigma values define six sampling steps.
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
STEP_COUNT = len(PIKA_SIGMAS.split(",")) - 1
LORA_NAME = "minimax/pika_h3_flex_fl2va_v1_bf16.safetensors"
LORA_STRENGTH = 1.0
SAMPLER_NAME = "lcm"

SEED = random.randint(0, 2**63 - 1)
COMFY_URL = "http://127.0.0.1:8188"

# Approved production arms. The notebook is expected to have installed the
# selected custom nodes and the native INT8 ConvRot VAE checkpoint already.
OPTIMIZATION_ATTENTION_BACKEND = os.environ.get(
    "PIKA_FLEX_ATTENTION_BACKEND", "dense_int8"
).strip().lower()
if OPTIMIZATION_ATTENTION_BACKEND not in {"dense_int8", "sage"}:
    raise ValueError(
        "PIKA_FLEX_ATTENTION_BACKEND must be 'dense_int8' or 'sage'; "
        "unsupported attention paths are intentionally rejected."
    )



def _require_node(graph, node_id, class_type):
    node = graph.get(str(node_id))
    if not isinstance(node, dict) or node.get("class_type") != class_type:
        actual = node.get("class_type") if isinstance(node, dict) else None
        raise ValueError(f"Node {node_id!r} must be {class_type!r}, got {actual!r}.")
    if not isinstance(node.get("inputs"), dict):
        raise ValueError(f"Node {node_id!r} has no inputs object.")
    return node


def _allocate_node_id(graph):
    numeric_ids = [int(node_id) for node_id in graph if str(node_id).isdigit()]
    return str(max(numeric_ids, default=0) + 1)


def _configure_optimized_i2v_graph(graph):
    """Apply SpeedKit and the native INT8 VAE to the existing I2V graph."""

    required_nodes = {
        "105:6": "UNETLoader",
        "105:10": "VAEDecode",
        "105:11": "VAELoader",
        "105:16": "BasicGuider",
        "105:104": "MiniMaxH3ImageToVideo",
        "114": "LoadImage",
        "121": "PathchSageAttentionKJ",
        "122": "LoraLoaderModelOnly",
        "92": "SaveVideo",
    }
    for node_id, class_type in required_nodes.items():
        _require_node(graph, node_id, class_type)

    if any(
        node.get("class_type") in {"H3SpeedKitOptimize", "H3VAEInt8Guard"}
        for node in graph.values()
        if isinstance(node, dict)
    ):
        raise ValueError("I2V graph already contains an optimization patch.")

    lora_inputs = graph["122"]["inputs"]
    if lora_inputs.get("lora_name") != LORA_NAME:
        raise ValueError(f"The I2V graph must use the fixed Pika Flex LoRA {LORA_NAME!r}.")
    if lora_inputs.get("strength_model") != LORA_STRENGTH:
        raise ValueError("The I2V graph must use Pika Flex LoRA strength 1.0.")
    if graph["105:16"]["inputs"].get("model") != ["122", 0]:
        raise ValueError("I2V BasicGuider must receive the Pika Flex LoRA model.")

    sage = graph["121"]
    if sage["inputs"].get("model") != ["105:6", 0]:
        raise ValueError("I2V Sage node is not connected to the base model.")
    if OPTIMIZATION_ATTENTION_BACKEND == "dense_int8":
        del graph["121"]
        lora_inputs["model"] = ["105:6", 0]
    else:
        lora_inputs["model"] = ["121", 0]

    speedkit_id = _allocate_node_id(graph)
    graph[speedkit_id] = {
        "class_type": "H3SpeedKitOptimize",
        "inputs": {
            "enabled": True,
            "strict": True,
            "attention_backend": OPTIMIZATION_ATTENTION_BACKEND,
            "release_embeddings": False,
            "model": ["122", 0],
        },
    }
    graph["105:16"]["inputs"]["model"] = [speedkit_id, 0]

    graph["105:11"]["inputs"]["vae_name"] = (
        "minimax_h3_video_vae_int8_convrot.safetensors"
    )
    guard_id = _allocate_node_id(graph)
    graph[guard_id] = {
        "class_type": "H3VAEInt8Guard",
        "inputs": {"vae": ["105:11", 0]},
    }
    graph["105:10"]["inputs"]["vae"] = [guard_id, 0]
    graph["105:104"]["inputs"]["vae"] = [guard_id, 0]
    return graph


ASPECT_RATIO_PRESETS = {
    "Square 1:1": (1, 1),
    "Vertical 9:16": (9, 16),
    "Widescreen 16:9": (16, 9),
    "Portrait 4:5": (4, 5),
    "Portrait 2:3": (2, 3),
    "Standard 4:3": (4, 3),
    "Portrait 3:4": (3, 4),
    "Photo 3:2": (3, 2),
    "Cinematic 21:9": (21, 9),
}


def resolve_canvas(max_resolution, aspect_ratio):
    max_resolution = int(max_resolution)

    if max_resolution < 32:
        raise ValueError("MAX_OUTPUT_RESOLUTION must be at least 32.")

    max_resolution = (max_resolution // 32) * 32
    ratio_width, ratio_height = ASPECT_RATIO_PRESETS[aspect_ratio]
    ratio = ratio_width / ratio_height

    if ratio >= 1:
        width = max_resolution
        height = round((width / ratio) / 32) * 32
    else:
        height = max_resolution
        width = round((height * ratio) / 32) * 32

    width = max(32, width)
    height = max(32, height)
    return width, height


def api_key():
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if key:
        return key

    try:
        from google.colab import userdata

        return (userdata.get("GOOGLE_API_KEY") or "").strip()
    except Exception:
        return ""


def guide_path():
    candidates = [
        WORK / "sample_data" / BASE_GUIDE_NAME,
        WORK / BASE_GUIDE_NAME,
        Path.cwd() / BASE_GUIDE_NAME,
        Path.cwd() / "sample_data" / BASE_GUIDE_NAME,
        WORKFLOW_PATH.parent / BASE_GUIDE_NAME,
    ]

    return next((path for path in candidates if path.is_file()), None)


def load_guide():
    path = guide_path()

    if path is not None:
        return path.read_text(encoding="utf-8"), str(path)

    return (
        """
MiniMax H3 I2VA / L2VA rules:
- I2VA uses a first-frame anchor at 0.00 seconds.
- L2VA uses Picture 1 at the final timestamp and describes a preceding state converging to it.
- Use integrated_multimodal_description, overall_soundscape, and non_diegetic_music.
- Put dialogue only inside <d>[Language] exact words</d>.
- Do not invent visual details that are not supplied by the user.
- Preserve the reference image as the authoritative visual anchor.
""",
        "embedded fallback guide",
    )


def strip_code_fences(text):
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def normalize_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def dialogue_blocks(text):
    return [
        normalize_text(value)
        for value in re.findall(
            r"<d>\s*\[[^]]+\]\s*(.*?)</d>",
            str(text or ""),
            re.IGNORECASE | re.DOTALL,
        )
    ]


def tagged_dialogue(user_prompt):
    return [
        normalize_text(value)
        for value in re.findall(
            r"<d>\s*\[[^]]+\]\s*(.*?)</d>",
            str(user_prompt or ""),
            re.IGNORECASE | re.DOTALL,
        )
        if normalize_text(value)
    ]


def quoted_literals(user_prompt):
    return [
        normalize_text(value)
        for value in re.findall(r'["“]([^"”]+)["”]', str(user_prompt or ""))
        if normalize_text(value)
    ]


def validate_prompt_structure(text, mode):
    text = strip_code_fences(text)
    if not text:
        raise ValueError("Gemini returned an empty prompt.")

    first_line = text.splitlines()[0].strip()
    if mode == "I2V":
        expected = (
            "For the target video, at 0.00 seconds into the target video, "
            "<Picture 1> (from [Shot 1]) is fully referenced."
        )
        if first_line != expected:
            raise ValueError("I2V prompt has an invalid first-frame instruction.")
    elif mode == "L2V":
        expected_pattern = (
            r"How the reference pictures align with the target video — "
            r"<Picture 1> \(from \[Shot \d+\]\) aligns with the "
            r"\d+\.\d{2}-second mark of the target video\."
        )
        if not re.fullmatch(expected_pattern, first_line):
            raise ValueError("L2V prompt has an invalid final-frame instruction.")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    required_sections = [
        "integrated_multimodal_description",
        "overall_soundscape",
        "non_diegetic_music",
    ]
    found_sections = re.findall(
        r"(?m)^(" + "|".join(required_sections) + r"):\s*",
        text,
    )
    if found_sections != required_sections:
        raise ValueError(f"Prompt sections are invalid or out of order: {found_sections}")

    integrated_match = re.search(
        r"(?ms)^integrated_multimodal_description:\s*(.*?)^overall_soundscape:",
        text,
    )
    if not integrated_match or not integrated_match.group(1).lstrip().startswith("[Shot 1]"):
        raise ValueError("integrated_multimodal_description must begin with [Shot 1].")
    return text


def audit_prompt(text, mode, user_prompt, reference_context):
    candidate = strip_code_fences(text)
    issues = []
    literal_preservation_issue = False
    if not candidate:
        return candidate, ["Gemini returned an empty prompt."], False

    try:
        validate_prompt_structure(candidate, mode)
    except ValueError as exc:
        issues.append(str(exc))

    blocks = dialogue_blocks(candidate)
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

    exact_tagged_dialogue = tagged_dialogue(user_prompt)
    if exact_tagged_dialogue and blocks != exact_tagged_dialogue:
        issues.append("Explicit <d> dialogue was altered, omitted, or supplemented.")
        literal_preservation_issue = True

    normalized_candidate = normalize_text(candidate)
    missing_literals = [
        literal for literal in quoted_literals(user_prompt)
        if literal not in normalized_candidate
    ]
    if missing_literals:
        issues.append("Quoted user text was altered or omitted.")
        literal_preservation_issue = True

    required_labels = set(re.findall(r"<Picture\s+\d+>", reference_context or ""))
    present_picture_numbers = set(re.findall(r"<?Picture\s+(\d+)>?", candidate, re.IGNORECASE))
    missing_labels = sorted(
        label for label in required_labels
        if re.search(r"\d+", label).group(0) not in present_picture_numbers
    )
    if missing_labels:
        issues.append(f"Enhanced prompt omitted reference labels: {', '.join(missing_labels)}.")

    return candidate, issues, literal_preservation_issue


def rewrite_h3_prompt(
    user_prompt,
    mode,
    reference_context,
    duration_seconds,
    canvas_width,
    canvas_height,
    aspect_label,
):
    key = api_key()
    original_prompt = str(user_prompt or "").strip()
    if not key:
        warning = (
            "Gemini prompt enhancement is unavailable because GOOGLE_API_KEY is not "
            "configured; using the original prompt."
        )
        return original_prompt, "original prompt fallback", [warning]
    if float(duration_seconds) <= 0:
        raise ValueError("duration_seconds must be greater than zero.")
    if int(canvas_width) <= 0 or int(canvas_height) <= 0:
        raise ValueError("Canvas dimensions must be positive.")

    guide, guide_source = load_guide()
    soft_dialogue_word_target = max(4, round(float(duration_seconds) * 2.0))
    if mode == "I2V":
        alignment_rule = (
            "Begin with exactly: For the target video, at 0.00 seconds into the "
            "target video, <Picture 1> (from [Shot 1]) is fully referenced."
        )
        mode_rule = (
            "Picture 1 is the authoritative first frame. Describe the requested "
            "action developing forward from that frame."
        )
    elif mode == "L2V":
        alignment_rule = (
            "Begin with exactly: How the reference pictures align with the target "
            f"video — <Picture 1> (from [Shot 1]) aligns with the "
            f"{float(duration_seconds):.2f}-second mark of the target video."
        )
        mode_rule = (
            "Picture 1 is the authoritative final frame. Infer a compatible preceding "
            "state and describe a continuous path that converges to it."
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    system_instruction = f"""You are the final MiniMax H3 {mode} prompt writer.
Follow the official guide and return only the final prompt, with no commentary or markdown fences.

The actual reference image is intentionally not provided to you. MiniMax H3 and its internal Qwen multimodal encoder receive the image directly. Never identify or guess visual facts such as gender, age, identity, clothing, hair, ethnicity, location, objects, lighting, or expression. Use neutral reference labels and preserve the user's exact subject wording, action, cardinality, and explicit visual facts.

{mode_rule}
{alignment_rule}

You are the semantic authority for speech intent. Determine from the complete user request whether intelligible speech, dialogue, narration, singing, or other vocalization is intended. A person appearing in a reference image does not create speech intent. Action-only, visual-only, explicitly silent, and ambience-only requests must contain no generated speech. If vocalization is intended and exact words were not supplied, create short, natural, topic-specific words that fit the requested duration. If exact words are supplied in an existing <d> block, quotation marks, or clearly introduced as what a speaker says, preserve them verbatim. Infer the language from the request and spoken words; default to English only when unspecified. Use stable speaker IDs and sequential turns for multiple speakers. Put only spoken words inside <d>[Language] ...</d>. Do not add generic filler. When dialogue is present, state that no additional dialogue or background voices are heard. When dialogue is absent, explicitly state that no dialogue, speech, singing, narration, or indistinct human vocalization is heard.
Every <d> block must appear inside integrated_multimodal_description immediately after its speaker's action. overall_soundscape may summarize ambience and non-verbal sounds only; never place or repeat dialogue, narration, lyrics, or spoken words there.
Generated-dialogue pacing target: aim for no more than {soft_dialogue_word_target} spoken words total across all newly generated <d> blocks for this {float(duration_seconds):.2f}-second video. This is soft guidance, not a validation rule: exceed it only when necessary for coherence. Exact user-supplied dialogue is exempt and must never be shortened, paraphrased, or rejected to meet the target.

Describe actions and speech in playback order. Use timestamps only when multiple actions, dialogue turns, cuts, or keyframe transitions benefit from explicit timing. Keep timestamps inside the requested duration, do not force speech to start at a fixed time, and do not invent a cut merely to delay speech.

Return the exact mode-specific alignment line followed by exactly these sections in order:
integrated_multimodal_description:
overall_soundscape:
non_diegetic_music:
Begin integrated_multimodal_description with [Shot 1].

GUIDE SOURCE: {guide_source}
OFFICIAL GUIDE:
{guide}

FINAL REFERENCE-ABSTRACTION CONTRACT (overrides conflicting guide examples):
- You do not receive or inspect the reference image pixels. MiniMax H3/Qwen handles visual grounding inside ComfyUI.
- Never describe, identify, classify, or guess what a supplied <Picture N> contains. Do not infer a subject's gender, age, identity, body, face, hair, clothing, expression, ethnicity, or voice characteristics. Do not infer an object's identity, color, material, or condition. Do not infer a setting, background, location, lighting, or visual style from the reference.
- Facts explicitly written in USER REQUEST may be repeated exactly. A filename, reference label, or official-guide example is not evidence for a visual fact.
- Refer neutrally to the referenced subject, referenced object, referenced scene, supplied first frame, or supplied final frame. Use they/their for an unspecified animate subject and it/its only when the user identifies the reference as an object.
- Preserve identity, appearance, composition, and continuity generically; never enumerate allegedly visible attributes. Describe only the user's requested action or transformation, reference relationship, camera/timing needed to express it, and requested sound or dialogue.
- Use only concrete nouns and visual attributes already present in USER REQUEST. Do not add a setting, prop, style, shot size, lighting treatment, expression, pose, surface, or other visual content. In particular, never add stock terms such as live-action, cinematic, realistic, natural lighting, room, office, park, desk, or background unless the user wrote them.
- In overall_soundscape, include only audio requested by the user or a direct sound of the requested physical action. Otherwise use N/A. Never invent room tone, environmental ambience, music, or voices.
- Prefer a concise reference-relative prompt. The official guide's descriptive examples demonstrate structure, not permission to fill unknown visual details.
- Before returning, silently replace every unsupported visual claim with the appropriate neutral reference label.
"""
    request = f"""MODE: {mode}
DURATION: {float(duration_seconds):.2f} seconds
TARGET CANVAS: {int(canvas_width)}x{int(canvas_height)} ({aspect_label})
REFERENCE CONTEXT:
{reference_context}

USER REQUEST:
{original_prompt}

FINAL REMINDER: do not caption or describe either supplied frame. Use neutral reference labels and only facts explicitly present in USER REQUEST.
"""

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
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
        candidate, issues, literal_preservation_issue = audit_prompt(
            response.text,
            mode,
            original_prompt,
            reference_context,
        )
    except Exception as exc:
        candidate = strip_code_fences(response.text)
        issues = [f"Prompt audit failed non-fatally ({type(exc).__name__}: {exc})."]
        literal_preservation_issue = False

    if not candidate:
        return original_prompt, "original prompt fallback", issues
    if literal_preservation_issue:
        issues.append("Using the original prompt to preserve the user's literal text exactly.")
        return original_prompt, "original prompt fallback", issues

    source = f"{GEMINI_MODEL} | official guide: {guide_source}"
    if issues:
        source += " | non-blocking audit warnings"
    return candidate, source, issues


def set_input(workflow, node_id, key, value):
    node = workflow.get(str(node_id))

    if not isinstance(node, dict):
        raise KeyError(f"Missing workflow node: {node_id}")

    if not isinstance(node.get("inputs"), dict):
        raise KeyError(f"Node has no inputs: {node_id}")

    if key not in node["inputs"]:
        raise KeyError(f"Missing workflow input: {node_id}.{key}")

    node["inputs"][key] = value


def assert_optimization_nodes_registered():
    response = requests.get(f"{COMFY_URL}/object_info", timeout=60)
    response.raise_for_status()
    registered = response.json()
    required = {"H3SpeedKitOptimize", "H3VAEInt8Guard"}
    if OPTIMIZATION_ATTENTION_BACKEND == "sage":
        required.add("PathchSageAttentionKJ")
    missing = sorted(node_name for node_name in required if node_name not in registered)
    if missing:
        raise RuntimeError(
            "ComfyUI is missing required optimization nodes: "
            + ", ".join(missing)
        )


def stage_image_input(path_value):
    path_value = str(path_value).strip()

    if not path_value:
        raise ValueError("Image path cannot be empty.")

    input_dir = COMFY / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    source = Path(path_value)

    if source.is_file():
        destination = input_dir / source.name

        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)

        return destination.name

    existing = input_dir / path_value

    if existing.is_file():
        return path_value

    raise FileNotFoundError(f"Input image not found: {path_value}")


def wait_for_completion(prompt_id, queued_at):
    while True:
        if time.perf_counter() - queued_at > 3600:
            raise TimeoutError(f"Timed out waiting for ComfyUI prompt {prompt_id}.")

        response = requests.get(
            f"{COMFY_URL}/history/{prompt_id}",
            timeout=15,
        )
        response.raise_for_status()

        entry = response.json().get(prompt_id, {})
        status = entry.get("status") or {}

        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI workflow failed: {status}")

        if status.get("completed"):
            return entry

        time.sleep(2)


def download_mp4(entry, prefix):
    files = [
        item
        for bucket in (entry.get("outputs") or {}).values()
        if isinstance(bucket, dict)
        for values in bucket.values()
        if isinstance(values, list)
        for item in values
        if isinstance(item, dict)
        and item.get("filename", "").lower().endswith(".mp4")
    ]

    if not files:
        raise RuntimeError("ComfyUI completed without an MP4 output.")

    item = files[0]

    response = requests.get(
        f"{COMFY_URL}/view",
        params={
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        },
        timeout=300,
    )
    response.raise_for_status()

    output = (
        COMFY
        / "output"
        / f"minimax_h3_{I2V_MODE.lower()}_pika_flex6_{int(time.time())}.mp4"
    )
    output.write_bytes(response.content)
    return output


if I2V_MODE not in {"I2V", "L2V"}:
    raise ValueError("I2V_MODE must be I2V or L2V.")

if not WORKFLOW_PATH.is_file():
    raise FileNotFoundError(f"Workflow not found: {WORKFLOW_PATH}")

if DURATION_SECONDS <= 0:
    raise ValueError("DURATION_SECONDS must be greater than zero.")

reference_image_filename = REFERENCE_IMAGE_FILENAME.strip()
last_frame_filename = LAST_FRAME_FILENAME.strip()

if I2V_MODE == "I2V":
    if not reference_image_filename:
        raise ValueError("I2V requires REFERENCE_IMAGE_FILENAME.")

    if last_frame_filename:
        raise ValueError(
            "LAST_FRAME_FILENAME is only used as the alternative L2V final-frame field."
        )

else:
    if bool(reference_image_filename) == bool(last_frame_filename):
        raise ValueError(
            "L2V requires exactly one final-frame image: fill either "
            "REFERENCE_IMAGE_FILENAME or LAST_FRAME_FILENAME, not both."
        )

final_frame_filename = last_frame_filename or reference_image_filename

IMAGE_INPUT = stage_image_input(
    reference_image_filename or final_frame_filename
)

FIRST_FRAME_INPUT = IMAGE_INPUT if I2V_MODE == "I2V" else None

LAST_FRAME_INPUT = (
    stage_image_input(final_frame_filename)
    if I2V_MODE == "L2V"
    else None
)

WIDTH, HEIGHT = resolve_canvas(
    MAX_OUTPUT_RESOLUTION,
    ASPECT_RATIO,
)

if I2V_MODE == "I2V":
    REFERENCE_CONTEXT = (
        "<Picture 1> = supplied first-frame visual anchor at 0.00 seconds."
    )

else:
    REFERENCE_CONTEXT = (
        f"<Picture 1> = supplied final-frame visual anchor at "
        f"{float(DURATION_SECONDS):.2f} seconds."
    )


workflow = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))
if workflow.get("105:9", {}).get("class_type") != "ManualSigmas":
    raise ValueError(
        f"{WORKFLOW_PATH} is not the Pika Flex workflow: node 105:9 must be ManualSigmas."
    )

if I2V_MODE == "I2V":
    set_input(workflow, "114", "image", FIRST_FRAME_INPUT)

    workflow["105:104"]["inputs"]["first_frame"] = ["114", 0]
    workflow["105:104"]["inputs"].pop("last_frame", None)
    workflow.pop("115", None)

else:
    workflow.pop("114", None)

    if "115" not in workflow:
        workflow["115"] = {
            "inputs": {"image": ""},
            "class_type": "LoadImage",
            "_meta": {"title": "Final Frame"},
        }

    set_input(workflow, "115", "image", LAST_FRAME_INPUT)

    workflow["105:104"]["inputs"].pop("first_frame", None)
    workflow["105:104"]["inputs"]["last_frame"] = ["115", 0]


if ENABLE_PROMPT_ENHANCEMENT:
    EFFECTIVE_PROMPT, PROMPT_MODEL, PROMPT_WARNINGS = rewrite_h3_prompt(
        user_prompt=PROMPT,
        mode=I2V_MODE,
        reference_context=REFERENCE_CONTEXT,
        duration_seconds=DURATION_SECONDS,
        canvas_width=WIDTH,
        canvas_height=HEIGHT,
        aspect_label=ASPECT_RATIO,
    )
else:
    EFFECTIVE_PROMPT, PROMPT_MODEL, PROMPT_WARNINGS = PROMPT, "disabled", []


if I2V_MODE != "I2V":
    raise ValueError(
        "The optimized copy is intentionally limited to the production Pika Flex I2V path; "
        "L2V remains available in the unmodified runner."
    )

set_input(workflow, "105:104", "prompt", EFFECTIVE_PROMPT)
set_input(workflow, "151", "value", WIDTH)
set_input(workflow, "152", "value", HEIGHT)
set_input(workflow, "105:111", "value", float(DURATION_SECONDS))
set_input(workflow, "105:15", "noise_seed", SEED)
set_input(workflow, "105:9", "sigmas", PIKA_SIGMAS)
set_input(workflow, "105:17", "sampler_name", SAMPLER_NAME)
set_input(workflow, "122", "lora_name", LORA_NAME)
set_input(workflow, "122", "strength_model", LORA_STRENGTH)
set_input(
    workflow,
    "92",
    "filename_prefix",
    f"video/MiniMax_H3_{I2V_MODE}_PikaFlex6",
)
workflow = _configure_optimized_i2v_graph(workflow)
assert_optimization_nodes_registered()


print(f"Mode: {I2V_MODE}")
print(f"Prompt enhancement: {PROMPT_MODEL}")
for warning in PROMPT_WARNINGS:
    print(f"Prompt enhancement warning: {warning}")
print("Gemini visual attachment: disabled")
print("Reference image analysis: handled by MiniMax H3/Qwen inside ComfyUI")
print(f"Enhanced prompt: {EFFECTIVE_PROMPT}")
print(
    f"Output: {WIDTH}x{HEIGHT} | Duration: {DURATION_SECONDS:.1f}s "
    f"| Steps: {STEP_COUNT} | Sampler: {SAMPLER_NAME}"
)

inference_started = time.perf_counter()

response = requests.post(
    f"{COMFY_URL}/prompt",
    json={
        "prompt": workflow,
        "client_id": str(uuid.uuid4()),
    },
    timeout=30,
)
response.raise_for_status()

prompt_id = response.json()["prompt_id"]
queued_at = time.perf_counter()

print(f"Prompt queued: {prompt_id}")

history_entry = wait_for_completion(prompt_id, queued_at)
completed_at = time.perf_counter()

output = download_mp4(
    history_entry,
    f"minimax_h3_{I2V_MODE.lower()}_pika_flex6",
)

finished_at = time.perf_counter()

print(f"Inference time: {completed_at - queued_at:.2f}s")
print(f"Total time: {finished_at - inference_started:.2f}s")
print(f"Saved: {output}")

display(Video(str(output), embed=True, width=640))
