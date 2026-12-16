"""reForge CPU check of krea2-edit's reForge glue on a tiny Krea 2 built with reForge's own ComfyUI code.
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\Scripts\python.exe <extension>\tests\reforge_cpu_check.py <extension folder>
It builds a tiny model with reForge's own ComfyUI code and samples it on the CPU; no checkpoint or GPU needed."""
import os
import sys

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.path[:0] = [REFORGE, EXT]

import torch

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.model_management  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.supported_models  # noqa: E402
from modules_forge.unet_patcher import UnetPatcher  # noqa: E402

from forge_krea2edit import edit_noise, forward as fwd, geometry, reforge, state  # noqa: E402
from forge_krea2edit.state import Options, ReferenceSet  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


cfg = dict(image_model="krea2", features=96, tdim=32, txtdim=32, heads=4, kvheads=2, multiplier=2, layers=2, patch=2,
           channels=16, txtlayers=2, txtheads=2, txtkvheads=2)
mc = comfy.supported_models.Krea2(cfg)
mc.set_inference_dtype(torch.float32, None)
model = mc.get_model({}, device=torch.device("cpu"))
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for name, p in model.diffusion_model.named_parameters():
        p.copy_(torch.randn(p.shape, generator=g) * 0.05)
cpu = torch.device("cpu")
unet = UnetPatcher(model, load_device=cpu, offload_device=cpu)
dm = model.diffusion_model
print("DiT:", type(dm).__module__ + "." + type(dm).__name__, "| blocks:", len(dm.blocks))

ctx = torch.randn(1, 12, 2 * 32, generator=g)
positive, negative = [[ctx, {}]], [[torch.randn(1, 12, 64, generator=g), {}]]
latent = torch.zeros(1, 16, 1, 8, 8)
noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(7))


def sample(patcher):
    return comfy.sample.sample(patcher, noise, 3, 3.0, "euler", "simple", positive, negative, latent, denoise=1.0, seed=7, disable_pbar=True)


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))

base = sample(unet)
check("baseline finite", torch.isfinite(base).all())

# --- the DiT wrapper -----------------------------------------------------------------------------------------------
fake_p = type("P", (), {"width": 64, "height": 64, "is_hr_pass": False})()
state.start(None)
reforge.start(fake_p)
check("off: wrapper is identical", torch.equal(sample(reforge.patch_unet(unet)), base))

calls = {"n": 0}
orig_edit = fwd.edit_forward


def counting(*a, **k):
    calls["n"] += 1
    return orig_edit(*a, **k)


reforge.edit_forward = counting
state.start(Options())
reforge.start(fake_p)
refs = [torch.randn(1, 16, 8, 8, generator=g), torch.randn(1, 16, 6, 8, generator=g)]  # a scene and a subject (fitted, smaller)
state.store((8, 8), ReferenceSet(refs, True), reforge._generation["token"])
out_neutral = sample(reforge.patch_unet(unet))
check("on: edit forward runs on every model call", calls["n"] > 0, f"{calls['n']} calls")
check("on: finite and differs from no references", torch.isfinite(out_neutral).all() and not torch.allclose(out_neutral, base))

state.options = Options(subject_boost=3.0, subject_position=geometry.BESIDE, scene_boost=2.0)
out_boost = sample(reforge.patch_unet(unet))
check("boosts and placement change the result", torch.isfinite(out_boost).all() and not torch.allclose(out_boost, out_neutral),
      f"mean |diff| {(out_boost - out_neutral).abs().mean():.3e}")

state.options = Options()
calls["n"] = 0
other = type("P", (), {"width": 64, "height": 64, "is_hr_pass": False})()
reforge.start(other)  # a new generation: the sets of the previous one no longer apply
check("a new generation drops earlier references", torch.equal(sample(reforge.patch_unet(unet)), base) and calls["n"] == 0)
reforge.edit_forward = orig_edit

# direct check against ComfyUI's tensors: the edit forward through the wrapper equals calling it on the model
state.start(Options())
reforge.start(fake_p)
state.store((8, 8), ReferenceSet(refs, True), reforge._generation["token"])
x = torch.randn(1, 16, 1, 8, 8, generator=g)
t = torch.tensor([0.5])
with torch.no_grad():
    direct = fwd.edit_forward(dm, x, t, ctx, {}, ReferenceSet(refs, True), True, Options(), helpers=reforge._helpers(), unpack=dm._unpack_context)
    via = dm(x, t, ctx, transformer_options={"wrappers": {"diffusion_model": {"k": [reforge._wrapper]}}})
check("wrapper output equals the edit forward on the same inputs", torch.allclose(direct, via), f"max diff {(direct - via).abs().max():.2e}")

# --- the recipe ----------------------------------------------------------------------------------------------------
seen = []


class FakeClip:
    def tokenize(self, text, images=None, llama_template=None):
        seen.append({"text": text, "images": [tuple(i.shape[1:3]) for i in (images or [])], "template": llama_template is not None})
        return {"text": text}

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 4, 64), {}]]


class FakeVae:
    def __init__(self):
        self.sizes = []

    def encode(self, pixels):
        self.sizes.append(tuple(pixels.shape[1:3]))
        return torch.zeros(1, 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8)


import comfy.k_diffusion.sampling  # noqa: E402

LATENT = torch.zeros(1, 16, 1, 48, 64)
PLAIN_NOISE = comfy.sample.prepare_noise(LATENT, 42)
PLAIN_DRAW = comfy.k_diffusion.sampling.default_noise_sampler(LATENT, seed=42)(1.0, 0.5)
reforge.apply()
later = comfy.sample.prepare_noise
comfy.sample.prepare_noise = lambda *a, **k: later(*a, **k)  # another extension, before the UI reloads
reforge.apply()


def noise_of(key):
    """Whether reForge's noise is the seed's own, shuffled once by key: the starting one and an ancestral sampler's."""
    draw = comfy.k_diffusion.sampling.default_noise_sampler(LATENT, seed=42)(1.0, 0.5)
    return torch.equal(comfy.sample.prepare_noise(LATENT, 42), edit_noise.shuffle(PLAIN_NOISE, key)) and torch.equal(draw, edit_noise.shuffle(PLAIN_DRAW, key))


from modules_forge.comfy_recipes import qwen  # noqa: E402
from modules_forge import prompt_route  # noqa: E402

check("recipe replaced in its module", qwen.text_encode_qwen_image_edit_plus is reforge.edit_plus)
check("encode_prompt wrapped", getattr(prompt_route.encode_prompt, "_krea2_edit_original", None) is not None)

big_p = type("P", (), {"width": 1024, "height": 1024, "is_hr_pass": False, "sd_model": type("SD", (), {"family": type("F", (), {"name": "Krea2"})(), "forge_objects": type("FO", (), {"unet": unet})()})()})()
state.start(Options(grounding_px=768, fit_mode=geometry.FIT, ground_negative=False))
reforge.start(big_p)
portrait = torch.rand(1, 1536, 1024, 3)
vae = FakeVae()
reforge._phase["negative"] = False
check("noise: the seed's own before an edit", noise_of(0))
room = torch.rand(1, 1024, 1024, 3)
cond = reforge.edit_plus(FakeClip(), "put her in the room", vae=vae, image1=room, image2=portrait)
key = edit_noise.pictures_key([room, portrait])
check("an edit's noise is shuffled once by its pictures, after a UI reload too", key != 0 and noise_of(key))
check("grounding caps the longest side at 768", seen[-1]["images"] == [(768, 768), (768, 512)], str(seen[-1]["images"]))
check("references fitted to the result before the VAE", vae.sizes == [(1024, 1024), (1024, 672)], str(vae.sizes))
ref_set, exact = state.lookup((128, 128), reforge._generation["token"])
check("reference set stored for the result size", ref_set is not None and exact and len(ref_set.latents) == 2 and ref_set.centered)
check("reference latents on the conditioning", "reference_latents" in cond[0][1])
reforge._phase["negative"] = True
reforge.edit_plus(FakeClip(), "blurry", vae=vae, image1=torch.rand(1, 1024, 1024, 3), image2=portrait)
check("the negative prompt leaves the noise as it is", noise_of(key))
check("negative without grounding: plain text", seen[-1]["images"] == [] and not seen[-1]["template"])
state.options = Options(ground_negative=True)
reforge.edit_plus(FakeClip(), "blurry", vae=vae, image1=torch.rand(1, 1024, 1024, 3), image2=portrait)
check("negative with grounding: the pictures too", len(seen[-1]["images"]) == 2)

big_p.is_hr_pass, big_p.hr_upscale_to_x, big_p.hr_upscale_to_y = True, 1536, 1536
reforge._phase["negative"] = False
reforge.edit_plus(FakeClip(), "put her in the room", vae=vae, image1=torch.rand(1, 1024, 1024, 3), image2=portrait)
check("hires pass: references made for the hires size", state.lookup((192, 192), reforge._generation["token"])[1])

state.start(None)
reforge.start(big_p)
called = {}
reforge._original_recipe, keep = (lambda clip, prompt, **k: called.setdefault("orig", k) or [[0, {}]]), reforge._original_recipe
reforge.edit_plus(FakeClip(), "x", vae=vae, image1=portrait)
check("off: reForge's own recipe runs, with the seed's own noise", "orig" in called and noise_of(0))
reforge._original_recipe = keep

print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
