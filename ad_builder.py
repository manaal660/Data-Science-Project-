"""LaunchPulse AI - brand, ad and posting helpers (no Streamlit imports here)."""
import io
import json
import os
import random
import re
import tempfile
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

# If Gemini says the model is not found, change this to a current model name
# from Google AI Studio (or set the GEMINI_MODEL environment variable).
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

TONES = ["Modern", "Playful", "Luxury", "Techy"]

PLATFORMS = {
    "TikTok (9:16)": {
        "app": "TikTok", "size": (1080, 1920), "format": "Vertical video",
        "length": "15-30 seconds", "link": "https://www.tiktok.com/upload",
        "tips": ["Show the product in the first 2 seconds",
                 "Add on-screen text; many people watch with sound off",
                 "Post it normally first, then promote it with TikTok Ads if you have a budget"],
    },
    "Instagram Feed (4:5)": {
        "app": "Instagram", "size": (1080, 1350), "format": "Image or multi-slide carousel",
        "length": "Carousel: 3-7 slides", "link": "https://www.instagram.com/",
        "tips": ["Put the strongest slide first",
                 "End a carousel with a clear call to action",
                 "Use 3-5 focused hashtags rather than a long list"],
    },
    "Instagram Reels (9:16)": {
        "app": "Instagram", "size": (1080, 1920), "format": "Vertical video",
        "length": "15-30 seconds", "link": "https://www.instagram.com/",
        "tips": ["Keep key text away from the top and bottom edges",
                 "Use a hook in the first 2 seconds",
                 "Add a short caption with one clear call to action"],
    },
    "YouTube Shorts (9:16)": {
        "app": "YouTube", "size": (1080, 1920), "format": "Short vertical video",
        "length": "15-30 seconds", "link": "https://studio.youtube.com/",
        "tips": ["Say what the product is in the title",
                 "Add #Shorts to the title or description",
                 "Put a link to your campaign page in the description"],
    },
    "YouTube Video (16:9)": {
        "app": "YouTube", "size": (1920, 1080), "format": "Horizontal video",
        "length": "15-30 second ad or longer", "link": "https://studio.youtube.com/",
        "tips": ["Use a clear thumbnail with big text",
                 "Put the key message in the first 5 seconds",
                 "Add a link and call to action in the description"],
    },
}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
_FONT_FILES = ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf",
               "LiberationSans-Bold.ttf", "Helvetica.ttc"]


def get_font(size):
    size = max(int(size), 10)
    for f in _FONT_FILES:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def hex_to_rgb(h):
    h = (h or "#6C5CE7").lstrip("#")
    if len(h) != 6:
        h = "6C5CE7"
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def darken(rgb, f):
    return tuple(int(c * f) for c in rgb)


def text_color_for(rgb):
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (20, 20, 25) if lum > 160 else (255, 255, 255)


def text_w(draw, text, font):
    return draw.textlength(text, font=font)


def wrap_text(draw, text, font, max_w):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if text_w(draw, trial, font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit_font(draw, text, max_w, start, minimum=24):
    size = start
    while size > minimum:
        f = get_font(size)
        if text_w(draw, text, f) <= max_w:
            return f
        size -= 4
    return get_font(minimum)


def center_text(draw, xy, text, font, fill):
    try:
        draw.text(xy, text, font=font, fill=fill, anchor="mm")
    except ValueError:  # very old bitmap font without anchor support
        box = draw.textbbox((0, 0), text, font=font)
        draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1] - (box[3] - box[1]) / 2),
                  text, font=font, fill=fill)


def initials(name):
    parts = re.findall(r"[A-Za-z0-9]+", name)
    if not parts:
        return "L"
    if len(parts) == 1:
        return parts[0][:2].capitalize()
    return (parts[0][0] + parts[1][0]).upper()


def gradient(size, top, bottom):
    w, h = size
    t = np.linspace(0, 1, h)[:, None, None]
    arr = np.array(top) * (1 - t) + np.array(bottom) * t
    arr = np.repeat(arr, w, axis=1).astype("uint8")
    return Image.fromarray(arr, "RGB")


def pil_to_png_bytes(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def zip_images(images, prefix="slide"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, im in enumerate(images, 1):
            z.writestr(f"{prefix}_{i}.png", pil_to_png_bytes(im))
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Gemini (names + ad copy) with offline fallbacks
# ----------------------------------------------------------------------------
def _gemini_json(api_key, prompt):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=GEMINI_MODEL, contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json",
                                           temperature=0.9))
    text = (resp.text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    return json.loads(text)


_STOP = {"that", "with", "your", "this", "from", "have", "will", "into", "self",
         "smart", "make", "makes", "which", "their", "them", "for", "and", "the"}


def _keyword(text):
    words = [w for w in re.findall(r"[A-Za-z]{4,}", text or "") if w.lower() not in _STOP]
    return (max(words, key=len) if words else "Nova").capitalize()


_TONE_BITS = {
    "Modern": ["ly", "io", "a", "ify"],
    "Playful": ["y", "ie", "Pop", "Joy"],
    "Luxury": ["Maison", "Royale", "Atelier", "Noir"],
    "Techy": ["Labs", "Byte", "ex", "Core"],
}
_PREFIXES = ["Nova", "Pure", "Zen", "Neo", "Volt", "Luma", "Aero", "Peak", "Glow",
             "Swift", "Kiva", "Orbi"]
CATEGORY_WORDS = {
    "Technology": ["Byte", "Volt", "Pulse", "Circuit"], "Design": ["Form", "Studio", "Craft", "Line"],
    "Games": ["Quest", "Play", "Pixel", "Arcade"], "Fashion": ["Thread", "Loom", "Atelier", "Muse"],
    "Food": ["Bite", "Savor", "Spice", "Crumb"], "Music": ["Tune", "Chord", "Echo", "Beat"],
    "Art": ["Canvas", "Hue", "Brush", "Muse"], "Film & Video": ["Reel", "Frame", "Lens", "Cut"],
    "Publishing": ["Page", "Ink", "Chapter", "Quill"], "Photography": ["Lens", "Focus", "Snap", "Aperture"],
    "Crafts": ["Knot", "Stitch", "Maker", "Weave"], "Comics": ["Panel", "Ink", "Hero", "Bubble"],
    "Dance": ["Step", "Move", "Groove", "Sway"], "Theater": ["Stage", "Spotlight", "Curtain", "Act"],
    "Journalism": ["Press", "Brief", "Dispatch", "Scoop"],
}


def fallback_names(description, idea="", category="", tone="Modern", avoid=None, n=6):
    """Offline names. Different every call, different per category, never repeats `avoid`."""
    k = _keyword(idea or description)
    words = CATEGORY_WORDS.get(category, ["Spark", "Wave", "Nest", "Forge"])
    sufs = _TONE_BITS.get(tone, _TONE_BITS["Modern"])
    pool = {k + s for s in sufs} | {w + s for w in words for s in sufs}
    pool |= {p + k for p in _PREFIXES} | {p + w for p in random.sample(_PREFIXES, 5) for w in words}
    seen = {a.lower() for a in (avoid or [])}
    pool = [x for x in pool if x.lower() not in seen]
    random.shuffle(pool)
    return pool[:n]


def generate_names(api_key, description, category, tone, idea="", n=6, avoid=None):
    """Returns (list_of_names, error_message_or_None). `avoid` = names already shown."""
    avoid = list(avoid or [])
    if not api_key:
        return (fallback_names(description, idea, category, tone, avoid, n),
                "No Gemini key: showing simple offline names.")
    prompt = (
        "You are a brand naming expert. Suggest short, memorable, original product names "
        f"that feel right for the {category} category.\n"
        f"Category: {category}\nProduct: {description}\nTone: {tone}\n"
        f"Founder's own idea or keywords (may be empty): {idea}\n"
        f"Never suggest any of these names, which were already shown: {', '.join(avoid) or 'none'}\n"
        f'Return JSON only: {{"names": [{n} unique names, max 2 words each]}}')
    try:
        data = _gemini_json(api_key, prompt)
        seen = {a.lower() for a in avoid}
        names = [str(x).strip() for x in data.get("names", [])
                 if str(x).strip() and str(x).strip().lower() not in seen][:n]
        if names:
            return names, None
        return (fallback_names(description, idea, category, tone, avoid, n),
                "Gemini returned no new names; showing offline names.")
    except Exception as e:  # noqa: BLE001
        return fallback_names(description, idea, category, tone, avoid, n), f"Gemini error: {e}"


def age_style(age):
    """Audience-aware creative direction, including a 5-10 second opening hook."""
    if age <= 24:
        return {
            "label": "Gen Z / bold and creator-led", "n_scenes": 5,
            "seconds": 15, "zoom": 0.12, "upper": True, "hook_secs": 5.5,
            "brief": "Bold, energetic, creator-led and visually playful. Use a curiosity gap, "
                     "a relatable everyday frustration or a surprising product reveal. "
                     "Use short punchy lines and natural language; avoid forced slang."
        }
    if age <= 34:
        return {
            "label": "Young adults / modern and benefit-led", "n_scenes": 4,
            "seconds": 16, "zoom": 0.09, "upper": False, "hook_secs": 6.0,
            "brief": "Modern, relatable and benefit-led. Open with a recognisable problem, "
                     "then quickly reveal how the product fits into everyday life."
        }
    if age <= 44:
        return {
            "label": "Practical / confident and credible", "n_scenes": 4,
            "seconds": 18, "zoom": 0.07, "upper": False, "hook_secs": 7.0,
            "brief": "Confident, clear and practical. Lead with a useful outcome or time-saving "
                     "benefit, then show the product and explain why it is worth considering."
        }
    return {
        "label": "Mature / reassuring and trustworthy", "n_scenes": 3,
        "seconds": 20, "zoom": 0.05, "upper": False, "hook_secs": 8.5,
        "brief": "Warm, calm and trustworthy. Start with a clear everyday need, use plain "
                 "language, and emphasise usefulness, ease and reliability without hype."
    }


def fallback_copy(name, description, category, age=25, n=3):
    tag = re.sub(r"[^A-Za-z0-9]", "", name) or "Launch"
    cat = re.sub(r"[^A-Za-z0-9]", "", category) or "Product"
    short = (description or "").strip().rstrip(".")
    if age <= 24:
        hook = f"WAIT — have you seen {name}?"
        cta = "Be first to try"
    elif age <= 34:
        hook = f"A smarter way to {name}"
        cta = "Discover it"
    elif age <= 44:
        hook = f"Make room for something better"
        cta = "Explore the launch"
    else:
        hook = f"A simpler way to enjoy {name}"
        cta = "Learn more"
    mids = [short[:80] or f"Meet {name}", "Designed around everyday needs",
            "See how it fits your routine", "Join the first backers"]
    n = max(int(n), 2)
    return {
        "hook": hook,
        "headline": hook,
        "tagline": short[:70] if short else "Made for people like you",
        "cta": cta,
        "caption": f"{name}: {short}. Discover the idea and follow the launch." if short else
                   f"Meet {name}. Discover the idea and follow the launch.",
        "hashtags": [f"#{tag}", "#NewLaunch", f"#{cat}", "#ProductLaunch", "#MadeByFounders"],
        "slides": [hook] + mids[:n - 2] + [cta],
        "script": [f"0-{5 if age <= 24 else 8} sec — Hook: {hook}",
                   f"Show the product: {short or name}",
                   "Show it solving a relatable need", f"CTA: {cta}"],
    }


def generate_ad_copy(api_key, name, description, category, age, platform_label):
    """Returns (copy_dict, error_message_or_None). Style depends on the audience age."""
    st = age_style(age)
    n = st["n_scenes"]
    base = fallback_copy(name, description, category, age, n)
    if not api_key:
        return base, "No Gemini key: using template copy."
    prompt = (
        "You write high-converting social ad copy for new products.\n"
        f"Brand: {name}\nCategory: {category}\nProduct: {description}\n"
        f"Target age: {age} ({st['label']})\nPlatform: {platform_label}\n"
        f"Writing style: {st['brief']}\n"
        f"Keep the opening hook visually and verbally compelling for {st['hook_secs']:g} seconds.\n"
        'Return JSON only with keys: "hook" (max 8 words, the very first line viewers see; design it to hold attention '
        f'for the first {st["hook_secs"]:g} seconds), "headline" (max 7 words), "tagline" (max 12 words), '
        '"cta" (max 3 words), "caption" (max 220 characters), "hashtags" (5 strings starting with #), '
        f'"slides" (exactly {n} strings of max 10 words: the first is the hook, the last is the call '
        'to action, the ones between build desire), "script" (4 to 6 short lines for a video, '
        'starting with the hook). Do not invent statistics, prices or claims.')
    try:
        data = _gemini_json(api_key, prompt)
        out = {**base, **{k: v for k, v in data.items() if k in base and v}}
        slides = [str(s) for s in out["slides"]] if isinstance(out["slides"], list) else []
        out["slides"] = slides[:n] if len(slides) >= n else base["slides"]
        if not isinstance(out["hashtags"], list):
            out["hashtags"] = base["hashtags"]
        if not isinstance(out["script"], list):
            out["script"] = base["script"]
        return out, None
    except Exception as e:  # noqa: BLE001
        return base, f"Gemini error: {e}"


# Optional: AI-generated background image (needs an image-capable Gemini model/key).
GEMINI_IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")


def ai_image_prompt(description, category, age):
    mood = ("vibrant, bold, trendy, social-media style with energetic colors" if age <= 24 else
            "clean, bright, modern lifestyle photography" if age <= 44 else
            "warm, natural, trustworthy product photography")
    return (f"Professional advertising photo of {description}. {category} product. {mood}. "
            "Vertical composition, product centered, empty space at the bottom for text. "
            "No text, no letters, no logos, no watermark.")


def generate_ai_image(api_key, prompt):
    """Returns (PIL image or None, error or None)."""
    if not api_key:
        return None, "No Gemini key, so no AI image."
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=GEMINI_IMAGE_MODEL, contents=prompt,
            config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]))
        for cand in resp.candidates or []:
            for part in (cand.content.parts or []):
                inline = getattr(part, "inline_data", None)
                if inline and inline.data:
                    return Image.open(io.BytesIO(inline.data)).convert("RGB"), None
        return None, "The image model returned no image."
    except Exception as e:  # noqa: BLE001
        return None, f"AI image error: {e}"


# ----------------------------------------------------------------------------
# Logo
# ----------------------------------------------------------------------------
def make_logo(name, brand_hex="#6C5CE7", tone="Modern", size=1024):
    """Create a polished futuristic brand tile with a luminous monogram."""
    rgb = hex_to_rgb(brand_hex)
    img = gradient((size, size), (8, 17, 38), (17, 25, 55)).convert("RGBA")
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    cx = cy = size // 2
    pad = int(size * 0.13)
    # Soft concentric rings create a subtle tech/launch-system feel.
    for inset, alpha, width in [(0, 65, 10), (size * .035, 95, 6), (size * .075, 125, 4)]:
        box = [pad + inset, pad + inset, size - pad - inset, size - pad - inset]
        d.rounded_rectangle(box, radius=int(size * .22), outline=(*rgb, alpha), width=width)
    # Accent orbital strokes and a central luminous badge.
    badge = int(size * .43)
    box = [cx - badge // 2, cy - badge // 2 - int(size * .04),
           cx + badge // 2, cy + badge // 2 - int(size * .04)]
    if tone == "Luxury":
        d.ellipse(box, fill=(10, 17, 36, 255), outline=(*rgb, 255), width=max(8, size // 70))
    elif tone == "Playful":
        d.rounded_rectangle(box, radius=int(badge * .34), fill=(*rgb, 255), outline=(255, 255, 255, 170), width=5)
    elif tone == "Techy":
        d.rounded_rectangle(box, radius=int(badge * .12), fill=(12, 28, 54, 255), outline=(*rgb, 255), width=max(8, size // 75))
        d.line((box[0] + 35, box[3] - 35, box[2] - 35, box[1] + 35), fill=(99, 230, 255, 150), width=max(5, size // 110))
    else:
        d.ellipse(box, fill=(12, 28, 54, 255), outline=(*rgb, 255), width=max(8, size // 75))
    initials_text = initials(name)
    monogram_color = (255, 255, 255, 255) if tone != "Luxury" else (*rgb, 255)
    f = get_font(int(size * .22))
    try:
        d.text((cx, cy - int(size * .04)), initials_text, font=f, fill=monogram_color, anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255, 35))
    except TypeError:
        center_text(d, (cx, cy - int(size * .04)), initials_text, f, monogram_color)
    # Wordmark and accent line.
    label = name.upper() if tone in ("Luxury", "Techy") else name
    lf = fit_font(d, label, size * .78, int(size * .085), minimum=int(size * .035))
    center_text(d, (cx, int(size * .79)), label, lf, (245, 249, 255, 255))
    d.rounded_rectangle([size * .40, size * .875, size * .60, size * .887], radius=10, fill=(*rgb, 255))
    img = Image.alpha_composite(img, overlay)
    return img.convert("RGB")


# ----------------------------------------------------------------------------
# Image / carousel / video-overlay layout
# ----------------------------------------------------------------------------
def _scrim(size, start=0.38, strength=215):
    w, h = size
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    y0 = int(h * start)
    for y in range(y0, h):
        a = int(strength * ((y - y0) / max(h - y0, 1)) ** 1.1)
        ld.line([(0, y), (w, y)], fill=(0, 0, 0, a))
    return layer


def _draw_layout(img, name, headline, tagline, cta, brand_rgb, logo=None,
                 middle=False, badge=None):
    w, h = img.size
    u = min(w, h)
    d = ImageDraw.Draw(img)
    mx, bottom = int(w * 0.08), int(u * 0.09)
    maxw = int(min(w - 2 * mx, u * 0.84))
    hf, tf, cf, nf = get_font(u * 0.095), get_font(u * 0.042), get_font(u * 0.046), get_font(u * 0.04)
    lh_h, lh_t, gap = int(u * 0.095 * 1.18), int(u * 0.042 * 1.35), int(u * 0.035)
    hl = wrap_text(d, headline, hf, maxw) if headline else []
    tl = wrap_text(d, tagline, tf, maxw) if tagline else []
    btn_h = int(u * 0.115)
    btn_w = int(text_w(d, cta, cf) + u * 0.10) if cta else 0

    block = len(hl) * lh_h + (gap + len(tl) * lh_t if tl else 0) + (gap * 1.5 + btn_h if cta else 0)
    y = (h - block) / 2 if middle else h - bottom - block

    # Dark glass panel behind the text: keeps it readable on any colour, photo or video frame.
    if hl or tl or cta:
        widest = max([text_w(d, l, hf) for l in hl] + [text_w(d, l, tf) for l in tl] + [btn_w, 1])
        pad = int(u * 0.035)
        panel = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(panel).rounded_rectangle(
            [mx - pad, y - pad, mx + widest + pad, y + block + pad],
            radius=int(u * 0.04), fill=(5, 8, 22, 170))
        img.alpha_composite(panel)
        d = ImageDraw.Draw(img)

    sw = max(u // 450, 2)  # thin dark outline so letters never wash out
    for line in hl:
        d.text((mx, y), line, font=hf, fill=(255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0))
        y += lh_h
    if tl:
        y += gap
        for line in tl:
            d.text((mx, y), line, font=tf, fill=(250, 252, 255), stroke_width=sw, stroke_fill=(0, 0, 0))
            y += lh_t
    if cta:
        y += gap * 1.5
        d.rounded_rectangle([mx, y, mx + btn_w, y + btn_h], radius=btn_h // 2,
                            fill=brand_rgb, outline=(255, 255, 255), width=max(u // 270, 3))
        center_text(d, (mx + btn_w / 2, y + btn_h / 2), cta, cf, text_color_for(brand_rgb))

    top = int(u * 0.06)
    if logo is not None:
        ls = int(u * 0.15)
        lg = logo.convert("RGB").resize((ls, ls), Image.LANCZOS)
        mask = Image.new("L", (ls, ls), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, ls, ls], radius=ls // 5, fill=255)
        img.paste(lg, (mx, top), mask)
    elif name:
        d.text((mx, top), name.upper(), font=nf, fill=(255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0))
    if badge:
        bw = text_w(d, badge, nf)
        d.text((w - mx - bw, top), badge, font=nf, fill=(255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0))
    return img


def _calm_background(rgb):
    """Light brand colours (yellow, white, pink) are blended toward navy so white text stays readable."""
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    t = min(max((lum - 90) / 140.0, 0.0), 0.7)
    navy = (10, 14, 34)
    return tuple(int(rgb[k] * (1 - t) + navy[k] * t) for k in range(3))


def make_ad_image(size, name, headline, tagline, cta, brand_hex, photo=None, logo=None,
                  middle=False, badge=None, shade=0.0, upper=False):
    if upper:
        headline = headline.upper()
    rgb = hex_to_rgb(brand_hex)
    if photo is not None:
        base = ImageOps.fit(photo.convert("RGB"), size, Image.LANCZOS)
    else:
        bg = _calm_background(rgb)
        base = gradient(size, darken(bg, 1.0 - 0.35 * shade), darken(bg, 0.40 - 0.1 * shade))
    base = base.convert("RGBA")
    base = Image.alpha_composite(base, _scrim(size, start=0.30 if photo is None else 0.38))
    img = _draw_layout(base, name, headline, tagline, cta, rgb, logo, middle, badge)
    return img.convert("RGB")


def make_carousel_slides(size, name, slides, cta, brand_hex, photo=None, logo=None,
                         show_index=True, photo_all=False, upper=False):
    out = []
    n = len(slides)
    for i, text in enumerate(slides):
        last = i == n - 1
        out.append(make_ad_image(
            size, name, text, "", cta if last else "", brand_hex,
            photo=photo if (i == 0 or photo_all) else None, logo=logo if i == 0 else None,
            middle=(i != 0 and not photo_all), badge=f"{i + 1}/{n}" if show_index else None,
            shade=i / max(n, 1), upper=upper))
    return out


def make_video_overlay(size, name, headline, cta, brand_hex, logo=None):
    """Transparent RGBA layer (scrim + text) to put on top of an uploaded video."""
    rgb = hex_to_rgb(brand_hex)
    layer = _scrim(size, start=0.45, strength=200)
    return _draw_layout(layer, name, headline, "", cta, rgb, logo)


# ----------------------------------------------------------------------------
# Video (moviepy 1.x and 2.x compatible)
# ----------------------------------------------------------------------------
def _moviepy():
    try:
        from moviepy import (CompositeVideoClip, ImageClip, VideoClip, VideoFileClip)
    except ImportError:
        from moviepy.editor import (CompositeVideoClip, ImageClip, VideoClip, VideoFileClip)
    return CompositeVideoClip, ImageClip, VideoClip, VideoFileClip


def _m(clip, new_name, old_name, *a, **k):
    f = getattr(clip, new_name, None) or getattr(clip, old_name)
    return f(*a, **k)


def _even(x):
    return max(int(x) // 2 * 2, 2)


def _write(clip, fps, audio):
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    try:
        clip.write_videofile(tmp.name, fps=fps, codec="libx264", audio=audio,
                             preset="veryfast", ffmpeg_params=["-pix_fmt", "yuv420p"],
                             logger=None)
        with open(tmp.name, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(tmp.name)
        except OSError:
            pass


def _zoom(im, z):
    w, h = im.size
    cw, ch = w / z, h / z
    l, t = (w - cw) / 2, (h - ch) / 2
    return im.resize((w, h), Image.BILINEAR, box=(l, t, l + cw, t + ch))


def make_video_from_scenes(scene_images, seconds=10, fps=24, scale=0.67,
                           zoom=0.07, hook_seconds=None):
    """Slideshow video with a deliberately longer first hook scene and cross-fades."""
    if not scene_images:
        raise ValueError("At least one scene image is required.")
    _, _, VideoClip, _ = _moviepy()
    w, h = scene_images[0].size
    vw, vh = _even(w * scale), _even(h * scale)
    scenes = [s.convert("RGB").resize((vw, vh), Image.LANCZOS) for s in scene_images]
    n = len(scenes)
    total = float(seconds)
    if n == 1:
        durations = [total]
    else:
        first = float(hook_seconds if hook_seconds is not None else total / n)
        first = min(max(first, 1.0), total - 0.5 * (n - 1))
        rest = (total - first) / (n - 1)
        durations = [first] + [rest] * (n - 1)
    starts = np.cumsum([0.0] + durations[:-1]).tolist()
    fade = 0.35

    def frame(t):
        i = max(j for j, start in enumerate(starts) if start <= t) if t > 0 else 0
        local = max(0.0, t - starts[i])
        seg = durations[i]
        cur = _zoom(scenes[i], 1 + zoom * min(local / max(seg, 0.001), 1.0))
        if i > 0 and local < fade:
            prev = _zoom(scenes[i - 1], 1 + zoom)
            cur = Image.blend(prev, cur, min(local / fade, 1.0))
        return np.array(cur)

    clip = VideoClip(frame, duration=total)
    try:
        return _write(clip, fps, audio=False)
    finally:
        clip.close()


def make_video_on_upload(video_path, size, hook_overlay, main_overlay, hook_secs=3.0,
                         max_seconds=15, fps=24, scale=0.67):
    """Crops the user's video to the platform shape. Shows the hook text first,
    then the main text and call to action."""
    CompositeVideoClip, ImageClip, _, VideoFileClip = _moviepy()
    tw, th = _even(size[0] * scale), _even(size[1] * scale)
    clip = VideoFileClip(video_path)
    comp = None
    try:
        dur = min(clip.duration, max_seconds)
        clip = _m(clip, "subclipped", "subclip", 0, dur)
        s = max(tw / clip.w, th / clip.h)
        nw, nh = int(np.ceil(clip.w * s)), int(np.ceil(clip.h * s))
        clip = _m(clip, "resized", "resize", (nw, nh))
        x1, y1 = (nw - tw) // 2, (nh - th) // 2
        clip = _m(clip, "cropped", "crop", x1=x1, y1=y1, x2=x1 + tw, y2=y1 + th)
        layers = [clip]
        hs = min(float(hook_secs), dur * 0.6)  # leave time for the call to action
        for img, start, end in ((hook_overlay, 0.0, hs), (main_overlay, hs, dur)):
            if end - start <= 0.05:
                continue
            oc = ImageClip(np.array(img.resize((tw, th), Image.LANCZOS)))
            oc = _m(oc, "with_start", "set_start", start)
            oc = _m(oc, "with_duration", "set_duration", end - start)
            oc = _m(oc, "with_position", "set_position", (0, 0))
            layers.append(oc)
        comp = CompositeVideoClip(layers, size=(tw, th))
        comp = _m(comp, "with_duration", "set_duration", dur)
        return _write(comp, fps, audio=comp.audio is not None)
    finally:
        clip.close()
        if comp is not None:
            comp.close()


# ----------------------------------------------------------------------------
# Posting guide
# ----------------------------------------------------------------------------
def recommend_formats(age, category):
    """General platform best practice (NOT derived from the ad dataset)."""
    visual = {"Design", "Fashion", "Art", "Photography", "Food", "Crafts", "Comics", "Publishing"}
    if age <= 24:
        ranked = [("TikTok (9:16)", "Short vertical video", "short vertical video is the most common ad format for younger audiences"),
                  ("Instagram Reels (9:16)", "Short vertical video", "reuses the same video as TikTok"),
                  ("YouTube Shorts (9:16)", "Short vertical video", "the same video also works here")]
    elif age <= 34:
        ranked = [("Instagram Reels (9:16)", "Short vertical video", "a strong match for this age range"),
                  ("Instagram Feed (4:5)", "Carousel", "good for showing features step by step"),
                  ("TikTok (9:16)", "Short vertical video", "extra reach from the same video")]
    elif age <= 44:
        ranked = [("Instagram Feed (4:5)", "Carousel or image", "clear visuals plus a caption suit this age range"),
                  ("YouTube Video (16:9)", "Horizontal video", "good for showing the product in more detail"),
                  ("Instagram Reels (9:16)", "Short vertical video", "adds short-video reach")]
    else:
        ranked = [("YouTube Video (16:9)", "Horizontal video", "long-form video fits this audience well"),
                  ("Instagram Feed (4:5)", "Image or carousel", "simple, clear visuals"),
                  ("YouTube Shorts (9:16)", "Short vertical video", "short-form reach")]
    if category in visual and age > 24:
        ranked.sort(key=lambda r: 0 if r[1].startswith(("Carousel", "Image")) else 1)
    return ranked