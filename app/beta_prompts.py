"""Small, server-owned beta modes. No arbitrary free-text prompt forwarding."""
MODE_PROMPTS = {
    "auto": "根据参考照片生成简洁卡通插画。保留原图中的主体类型、数量、身份、主要物件及构图，不擅自替换成其他人物或动物，背景简洁，不添加文字。",
    "person": "根据参考照片生成人物简洁卡通插画。保持人物五官、发型、发色、服装与可辨认特征，主体居中，背景简洁，不添加文字。",
    "cat": "根据参考照片生成猫咪简洁卡通插画。保持猫耳形状、脸部花纹、毛色、眼睛与主体姿态，主体居中，背景简洁，不添加文字。",
    "dog": "根据参考照片生成狗狗简洁卡通插画。保持狗耳形状、鼻口特征、毛色、眼睛与主体姿态，主体居中，背景简洁，不添加文字。",
}


CRAFT_RULES = (
    "Make the image readable as a small bead craft: use a limited number of large, coherent color regions, "
    "clear contours, and simplified background and shadows. Preserve the original subject types, count, "
    "identity, pose and composition. Do not add or replace subjects or objects. "
    "Avoid individual hair or fur strands, skin texture, grain, tiny scattered details and complex gradients. "
    "Do not add text."
)


SUBJECT_ISOLATION_RECIPE = "SUBJECT_ISOLATION_V1"
# V3 changes Java grid selection only; Provider prompt and subject semantics stay identical.
CRAFT_SIZING_MODES = frozenset({"AUTO_CRAFT_V2", "AUTO_CONTINUOUS_V3"})
SUBJECT_ISOLATION_RULES = (
    "Make a small bead craft illustration using a limited number of large, flat, coherent color regions. "
    "Preserve every main foreground subject, their count, identity, pose, proportions, main colors, "
    "important foreground props and relative arrangement within the original canvas. "
    "Remove the original scene and background scenery completely. Isolate the foreground subjects "
    "against one uniform pure white background, with a small clear margin around their silhouettes. "
    "Use a continuous, clearly visible outer contour and clean internal boundaries. "
    "Do not add cast shadows, ground shadows, background texture, scenery, frames or text. "
    "Avoid individual hair or fur strands, skin texture, grain, tiny scattered details and gradients. "
    "Do not add, replace or merge foreground subjects."
)


def subject_isolation(message):
    return message.generationRecipeVersion == SUBJECT_ISOLATION_RECIPE


def subject_mode(message):
    """Only new craft tasks default to the source; never rewrite a queued snapshot."""
    mode = message.mode
    if message.patternSizingMode in CRAFT_SIZING_MODES and (mode is None or not mode.strip()):
        return "auto"
    return mode


def mode_prompt(mode, sizing_mode=None):
    if sizing_mode in CRAFT_SIZING_MODES:
        subject = {"auto": "subjects and objects", "person": "people", "cat": "cats", "dog": "dogs"}[mode]
        return f"Create a simple illustration based on the same {subject} in the reference. " + CRAFT_RULES
    return MODE_PROMPTS[mode]
