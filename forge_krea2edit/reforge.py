# Krea 2 Edit V2 — reForge (Panchovix) glue
# reForge runs Krea 2 on ComfyUI's own code (comfy/ldm/krea2/model.py), the code upstream's node (comfyui-krea2edit)
# was written for. Its edit path is the qwen_edit_plus recipe (ComfyUI's TextEncodeQwenImageEditPlus: the pictures
# shown to Qwen3-VL at 384x384 of area, the references encoded at 1024x1024 of area) and the model's own reference
# tokens (result first, references after it, clean timestep). While the extension is on for a generation, all in
# memory (no reForge or comfy file is edited):
#   * the recipe fits each picture in pixels to the result's size before the VAE and shows it to Qwen3-VL at the
#     grounding size, also for the negative prompt when asked (encode_prompt marks the positive phase);
#   * a DIFFUSION_MODEL wrapper on a clone of the unet patcher runs upstream's edit forward (text, references at frames
#     1..N, result at frame 0, one timestep) with the placements and boosts - the geometry the V2 LoRAs trained on;
#   * the edit's noise is shuffled by its pictures, so the seed that made a picture can edit it (edit_noise.py).
# Everything else runs reForge's own code. Imports of reForge and comfy stay inside functions.

import math

import torch
import torch.nn.functional as F

from . import edit_noise, geometry, state
from .forward import edit_forward
from .state import ReferenceSet

TAG = "[Krea2 Edit V2]"
SCRIPT_TITLE = "Krea 2 Edit V2"  # the title of the extension's script, as reForge lists it
WRAPPER_KEY = "krea2_edit_v2"
RECIPE_MODULE = "modules_forge.comfy_recipes.qwen"
RECIPE = "text_encode_qwen_image_edit_plus"
MAX_PICTURES = 10
LLAMA_TEMPLATE = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"

REQUIRED = {
    "comfy.ldm.krea2.model": ("SingleStreamDiT",),
    "comfy.ldm.flux.layers": ("timestep_embedding",),
    "comfy.ldm.common_dit": ("pad_to_patch_size",),
    "comfy.patcher_extension": ("WrappersMP",),
    "comfy.utils": ("common_upscale",),
    "node_helpers": ("conditioning_set_values",),
    RECIPE_MODULE: (RECIPE,),
    "modules_forge.prompt_route": ("encode_prompt",),
    "modules_forge.unet_patcher": ("UnetPatcher",),
}
DIT_METHODS = ("forward", "_unpack_context", "process_img")

_original_recipe = None
_phase = {"negative": False}  # False while encode_prompt runs (the positive prompt), True after it (the negative)
# the running generation, the token its reference sets belong to, and what its noise is shuffled by (its pictures)
_generation = {"p": None, "token": None, "edit_key": 0}


def available() -> bool:
    """True on reForge: its comfy Krea 2 model and native recipes import."""
    try:
        import comfy.ldm.krea2.model  # noqa: F401
        import modules_forge.comfy_recipes.qwen  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    import importlib

    problems: list[str] = []
    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")
    if problems:
        return problems
    from comfy.ldm.krea2.model import SingleStreamDiT
    from modules_forge.unet_patcher import UnetPatcher

    missing = [m for m in DIT_METHODS if not hasattr(SingleStreamDiT, m)]
    if missing:
        problems.append(f"comfy's Krea 2 DiT is missing {', '.join(missing)}")
    if not hasattr(UnetPatcher, "add_wrapper_with_key"):
        problems.append("UnetPatcher has no add_wrapper_with_key")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} this reForge is too old or too new for the extension, so it stays disabled (reForge's own Krea 2 edit keeps working as usual):")
    for problem in problems:
        print(f"          {problem}")


def is_krea2(sd_model) -> bool:
    family = getattr(getattr(sd_model, "family", None), "name", None)
    if family is not None:
        return family == "Krea2"
    try:
        from comfy.ldm.krea2.model import SingleStreamDiT

        return isinstance(sd_model.forge_objects.unet.model.diffusion_model, SingleStreamDiT)
    except Exception:
        return False


def start(p) -> None:
    """A generation begins (the script's process): reference sets of earlier generations no longer apply."""
    _generation["p"] = p
    # a new, non-empty list: state.lookup reads an empty owner as "no references"
    _generation["token"] = [id(p)] if state.options is not None else None
    _generation["edit_key"] = 0
    _phase["negative"] = False


def finish() -> None:
    _generation["p"] = None
    _generation["token"] = None
    _generation["edit_key"] = 0


# --- conditioning -------------------------------------------------------------------------------------------------

def _target(p) -> tuple[int, int] | None:
    """The result's latent size (height, width) of the pass being conditioned (the hires one in the hires pass)."""
    if p is None:
        return None
    if getattr(p, "is_hr_pass", False):
        width, height = getattr(p, "hr_upscale_to_x", 0), getattr(p, "hr_upscale_to_y", 0)
    else:
        width, height = getattr(p, "width", 0), getattr(p, "height", 0)
    if not width or not height:
        return None
    return int(height) // geometry.VAE_SCALE, int(width) // geometry.VAE_SCALE


def _grounding(picture: torch.Tensor, longest: int) -> torch.Tensor:
    """(1, H, W, C) -> (1, h, w, 3) at the grounding size (area, as upstream); reForge's recipe uses 384x384 of area."""
    h, w = geometry.grounding_size(picture.shape[1], picture.shape[2], longest)
    samples = picture.movedim(-1, 1)[:, :3]
    if (h, w) != tuple(samples.shape[-2:]):
        samples = F.interpolate(samples.float(), size=(h, w), mode="area")
    return samples.movedim(1, -1)


def _processed(p, latent: torch.Tensor) -> torch.Tensor:
    """A VAE latent in the space the DiT reads (what ComfyUI's model_base does to reference_latents), 4D."""
    latent = p.sd_model.forge_objects.unet.model.process_latent_in(latent)
    return latent.squeeze(2) if latent.ndim == 5 else latent


def edit_plus(clip, prompt, vae=None, image1=None, image2=None, image3=None, image4=None, image5=None, image6=None,
              image7=None, image8=None, image9=None, image10=None):
    """reForge's qwen_edit_plus recipe with the V2 fit and grounding while the extension is on; reForge's own otherwise."""
    pictures = [x for x in (image1, image2, image3, image4, image5, image6, image7, image8, image9, image10) if x is not None]
    options, p, token = state.options, _generation["p"], _generation["token"]
    target = _target(p)
    if options is None or token is None or target is None or not is_krea2(p.sd_model):
        return _original_recipe(clip, prompt, vae=vae, image1=image1, image2=image2, image3=image3)

    import node_helpers

    negative = _phase["negative"]
    if pictures and (not negative or options.ground_negative):
        images_vl = [_grounding(x, options.grounding_px) for x in pictures]
        image_prompt = "".join(f"Picture {i + 1}: <|vision_start|><|image_pad|><|vision_end|>" for i in range(len(images_vl)))
        tokens = clip.tokenize(image_prompt + prompt, images=images_vl, llama_template=LLAMA_TEMPLATE)
    else:
        tokens = clip.tokenize(prompt)  # the negative as plain text, as Forge Neo's engine encodes it without pictures
    conditioning = clip.encode_from_tokens_scheduled(tokens)

    if not negative and pictures and vae is not None:
        _generation["edit_key"] = edit_noise.pictures_key(pictures)
        lat_h, lat_w = target
        if not state.sets or state.owner is not token or target not in state.sets:
            with torch.inference_mode():
                latents = [vae.encode(geometry.fit_pixels(x, lat_h, lat_w, options.fit_mode)) for x in pictures]
            state.store(target, ReferenceSet([_processed(p, lat) for lat in latents], options.fit_mode == geometry.FIT), token)
            # reForge's own reference tokens are not used while the wrapper runs, but the latents stay on the
            # conditioning so ComfyUI's memory estimate counts them (memory_usage_factor_conds)
            conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": latents}, append=True)
    return conditioning


def _encode_prompt(original):
    def encode_prompt(*args, **kwargs):
        _phase["negative"] = False
        try:
            return original(*args, **kwargs)
        finally:
            _phase["negative"] = True  # native_pipeline.conds encodes the negative right after the positive

    encode_prompt._krea2_edit_original = original
    return encode_prompt


def mark_verified() -> None:
    """Puts the extension's script in reForge's list of verified third-party scripts, for every family: it acts on
    Krea 2 only and does nothing on the others, so reForge's "not verified with third-party scripts" notice, written
    on every generation of a family reForge has not verified, need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    mark_verified()
    global _original_recipe
    import importlib

    from modules_forge import prompt_route

    recipes = importlib.import_module(RECIPE_MODULE)
    current = getattr(recipes, RECIPE)
    if getattr(current, "_krea2_edit_original", None) is None:
        _original_recipe = current
        edit_plus._krea2_edit_original = current
        setattr(recipes, RECIPE, edit_plus)
    else:
        _original_recipe = current._krea2_edit_original
    if getattr(prompt_route.encode_prompt, "_krea2_edit_original", None) is None:
        prompt_route.encode_prompt = _encode_prompt(prompt_route.encode_prompt)
    edit_noise.hook_comfy(lambda: _generation["edit_key"])
    print(f"{TAG} enabled: Krea 2 edits get the V2 reference controls (txt2img / img2img accordion)")


# --- the DiT ------------------------------------------------------------------------------------------------------

def _adaptive_resize(latent: torch.Tensor, width: int, height: int, mode: str = "area", crop: str = "center") -> torch.Tensor:
    """A reference latent of another size brought to the result's, as upstream's _fit_src: center-crop to its
    proportions, then resize (only for a pass whose references were made for another size)."""
    sh, sw = latent.shape[-2:]
    s = max(height / sh, width / sw)
    ch, cw = min(sh, int(round(height / s))), min(sw, int(round(width / s)))
    y0, x0 = (sh - ch) // 2, (sw - cw) // 2
    latent = latent[..., y0:y0 + ch, x0:x0 + cw]
    return F.interpolate(latent.float(), size=(height, width), mode="bilinear").to(latent.dtype)


def _helpers():
    from comfy.ldm.common_dit import pad_to_patch_size
    from comfy.ldm.flux.layers import timestep_embedding

    return _adaptive_resize, timestep_embedding, pad_to_patch_size


def _wrapper(executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
    """SingleStreamDiT.forward's DIFFUSION_MODEL wrapper: upstream's edit forward while the extension has references
    for this result size; ComfyUI's own forward otherwise."""
    options, token = state.options, _generation["token"]
    if options is not None and token is not None:
        references, exact = state.lookup((x.shape[-2], x.shape[-1]), token)
        if references is not None:
            m = executor.class_obj
            return edit_forward(m, x if x.ndim == 5 else x.unsqueeze(2), timesteps, context, transformer_options or {},
                                references, exact, options, helpers=_helpers(), unpack=m._unpack_context).reshape(x.shape)
    return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)


def patch_unet(unet):
    """A clone of the unet patcher whose Krea 2 DiT goes through the wrapper (reForge rebuilds forge_objects at every
    batch, so nothing stays on)."""
    from comfy.patcher_extension import WrappersMP

    unet = unet.clone()
    unet.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, _wrapper)
    return unet
