import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import ad_builder as ab
import launch_utils as lu
import name_utils as nu

BASE = Path(__file__).parent

# Find Models or models regardless of capitalization.
MODELS = next(
    (p for p in BASE.iterdir()
     if p.is_dir() and p.name.lower() == "models"),
    BASE / "models"
)

st.set_page_config(
    page_title="LaunchPulse AI",
    page_icon="🚀",
    layout="wide"
)


# ---------------------------------------------------------
# LOAD TRAINED MODELS
# ---------------------------------------------------------

@st.cache_resource
def load_assets():
    return {
        "model": joblib.load(MODELS / "xgb_launch_model.pkl"),
        "cmm": joblib.load(MODELS / "category_median_map.pkl"),
        "subs": joblib.load(MODELS / "subcategory_list_by_main.pkl"),
        "meta": joblib.load(MODELS / "metadata.pkl"),
    }


try:
    A = load_assets()

except Exception as e:
    st.error(
        f"Could not load the models: {e}\n\n"
        "Check your Models folder and installed library versions."
    )
    st.stop()


model = A["model"]
cmm = A["cmm"]
subs = A["subs"]
countries = A["meta"]["valid_countries"]

# Streamlit remembers the last ad between code edits. An ad made by an older version of this
# code has no "hook" or "style" in it and would crash the page (KeyError), so drop it.
_old = st.session_state.get("ad")
if _old and ("hook" not in _old.get("copy", {}) or "style" not in _old):
    st.session_state.pop("ad", None)


def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


# ---------------------------------------------------------
# FUTURISTIC DESIGN
# ---------------------------------------------------------

st.markdown("""
<style>

:root {
    --lp-cyan: #63e6ff;
    --lp-violet: #9b8cff;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 12% 8%,
            rgba(25,190,220,.19),
            transparent 34%
        ),
        radial-gradient(
            ellipse at 88% 18%,
            rgba(132,91,255,.20),
            transparent 32%
        ),
        radial-gradient(
            ellipse at 50% 100%,
            rgba(31,83,145,.22),
            transparent 42%
        ),
        linear-gradient(
            135deg,
            #050a18 0%,
            #0a1024 48%,
            #080d1b 100%
        );

    color: #eef5ff;
}

[data-testid="stSidebar"] {
    display: none;
}

[data-testid="stHeader"] {
    background: rgba(4,9,22,.55);
}

.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

.lp-hero {
    text-align: center;
    padding: 1.3rem 0 .8rem;
}

.lp-kicker {
    color: var(--lp-cyan);
    letter-spacing: .22em;
    text-transform: uppercase;
    font-size: .76rem;
    font-weight: 700;
}

.lp-title {
    font-size: clamp(2.2rem,5vw,3.6rem);
    line-height: 1.05;
    font-weight: 850;

    background: linear-gradient(
        90deg,
        #fff 5%,
        #8deeff 48%,
        #b8a8ff 92%
    );

    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    margin: .35rem 0;
}

.lp-subtitle {
    color: #aab9d4;
    font-size: 1.02rem;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid rgba(111,207,255,.24)!important;

    background: linear-gradient(
        145deg,
        rgba(15,29,58,.88),
        rgba(12,18,39,.86)
    )!important;

    box-shadow:
        0 16px 48px rgba(0,0,0,.25),
        inset 0 1px 0 rgba(255,255,255,.04);

    border-radius: 20px!important;
}

.stButton>button[kind="primary"] {
    background: linear-gradient(
        90deg,
        #11b9d4,
        #7167ef
    );

    border: 0;
    color: white;
    font-weight: 750;
}

.stButton>button {
    border-radius: 11px;
}

[data-testid="stMetric"] {
    background: rgba(20,35,66,.55);
    border: 1px solid rgba(120,180,255,.15);
    padding: 12px;
    border-radius: 14px;
}

[data-testid="stTabs"] button {
    font-weight: 650;
}

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,.025);
    border-radius: 12px;
}



/* LaunchPulse refinements */
.stApp, [data-testid="stAppViewContainer"] {
    background-color: #070d1c;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1160px;
    padding-left: 2rem;
    padding-right: 2rem;
}

[data-testid="stWidgetLabel"] p,
.stMarkdown, .stCaption {
    color: #e8efff;
}

.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
    background: rgba(9, 18, 39, .88) !important;
    border-color: rgba(99, 230, 255, .28) !important;
    color: #f4f7ff !important;
    border-radius: 12px !important;
}

.stButton > button, .stDownloadButton > button {    border-radius: 12px !important;
    min-height: 2.6rem;
}

[data-testid="stImage"] img, [data-testid="stVideo"] video {
    border-radius: 14px;
}

[data-testid="stMetric"] {
    background: rgba(16, 31, 59, .72);
    border: 1px solid rgba(99, 230, 255, .18);
    border-radius: 16px;
}

</style>

<div class="lp-hero">

    <div class="lp-kicker">
        Launch intelligence • creative studio • geo targeting
    </div>

    <div class="lp-title">
        LAUNCHPULSE AI
    </div>

    <div class="lp-subtitle">
        Turn product ideas into smarter launch plans
        and scroll-stopping creative.
    </div>

</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# CENTERED PRODUCT INPUTS
# ---------------------------------------------------------

left, center, right = st.columns([1.25, 2, 1.25])

with center:

    with st.container(border=True):

        st.markdown("#### ◈ Your product brief")

        main_cat = st.selectbox(
            "Product category",
            sorted(cmm),
            key="brief_main_cat"
        )

        sub_cat = st.selectbox(
            "Sub-category",
            sorted(subs.get(main_cat, [main_cat])),
            key="brief_sub_cat"
        )

        desc = st.text_area(
            "Describe your product in one sentence",
            max_chars=200,
            placeholder="A self-cleaning smart water bottle",
            key="brief_desc"
        )

        c1, c2 = st.columns(2)

        brand_color = c1.color_picker(
            "Brand accent colour",
            "#6C5CE7",
            key="brief_brand_color"
        )

        age = c2.slider(
            "Target audience age",
            18,
            65,
            25,
            key="brief_age"
        )

        upload = st.file_uploader(
            "Optional product photo or video",
            type=["png", "jpg", "jpeg", "mp4", "mov"],
            key="brief_upload"
        )

        api_key = get_api_key() or st.text_input(
            "Gemini API key (optional)",
            type="password",
            key="gemini_key"
        )

        if not api_key:
            st.caption(
                "No Gemini key? The app still works with "
                "built-in naming and ad-copy templates."
            )


photo = None
video_bytes = None

if upload is not None:

    if upload.type.startswith("video"):

        video_bytes = upload.getvalue()

        with center:
            st.video(video_bytes, autoplay=False)

    else:

        photo = ImageOps.exif_transpose(
            Image.open(upload)
        ).convert("RGB")

        with center:
            st.image(
                photo,
                caption="Uploaded product photo",
                width=240
            )


st.markdown(" ")
st.markdown("### Your launch workspace")


# ---------------------------------------------------------
# MAIN TABS
# ---------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Launch Predictor",
    "🏷️ Brand Studio",
    "🎬 Ad Studio",
    "📲 Posting Guide"
])


# ---------------------------------------------------------
# TAB 1: LAUNCH PREDICTOR
# ---------------------------------------------------------

with tab1:

    st.subheader("Where, how much and how long?")

    if st.button("Analyze my launch", type="primary"):

        ref_goal = float(cmm[main_cat])

        top3 = lu.rank_countries(
            model,
            cmm,
            main_cat,
            sub_cat,
            ref_goal,
            30,
            countries,
            top_n=3
        )

        goals = sorted({
            max(
                100.0,
                float(np.round(ref_goal * f, -1))
            )
            for f in [
                0.1, 0.2, 0.35, 0.5,
                0.75, 1, 1.5, 2, 3
            ]
        })

        rec = lu.recommend_goal_and_duration(
            model,
            cmm,
            main_cat,
            sub_cat,
            top3.loc[0, "country"],
            goals
        )

        st.session_state["launch"] = {
            "top3": top3,
            "rec": rec,
            "ref_goal": ref_goal,
            "goals": goals,
            "key": (main_cat, sub_cat)
        }

    L = st.session_state.get("launch")

    if not L:

        st.info(
            "Complete your product brief above, "
            "then click Analyze my launch."
        )

    else:

        if L["key"] != (main_cat, sub_cat):

            st.warning(
                "You changed the category. "
                "Click Analyze my launch again to refresh."
            )

        st.markdown(
            f"**Top 3 countries** for a typical "
            f"{L['key'][0]} / {L['key'][1]} launch "
            f"(goal ${L['ref_goal']:,.0f}, 30 days)"
        )

        cols = st.columns(3)

        for i, row in L["top3"].iterrows():

            cols[i].metric(
                f"#{i + 1} {row['country_name']}",
                f"{row['success_prob']:.0%}",
                help="Estimated chance of reaching the funding goal"
            )

        rec = L["rec"]

        msg = (
            f"Suggested goal ceiling for "
            f"**{L['top3'].loc[0, 'country_name']}**: "
            f"**${rec['goal']:,.0f}** over "
            f"**{rec['duration']} days**, about "
            f"**{rec['success_prob']:.0%}** estimated success."
        )

        (st.success if rec["meets_target"] else st.warning)(msg)

        tbl = rec["table"].pivot(
            index="usd_goal_real",
            columns="duration_days",
            values="success_prob"
        )

        st.markdown("**Estimated success by goal and duration**")

        st.line_chart(tbl)

        with st.expander("Test my own plan"):

            c1, c2, c3 = st.columns(3)

            my_goal = c1.number_input(
                "Goal (USD)",
                100.0,
                1_000_000.0,
                float(rec["goal"]),
                step=100.0
            )

            my_dur = c2.slider(
                "Duration (days)",
                7,
                90,
                int(rec["duration"])
            )

            my_country = c3.selectbox(
                "Country",
                countries,
                index=countries.index(
                    L["top3"].loc[0, "country"]
                )
            )

            p = lu.simulate(
                model,
                cmm,
                main_cat,
                sub_cat,
                [my_country],
                [my_goal],
                [my_dur]
            )

            st.metric(
                "Estimated success",
                f"{p['success_prob'].iloc[0]:.0%}"
            )

        st.caption(
            "Estimates come from a model trained on historical "
            "Kickstarter projects (2009-2018). They show relative "
            "patterns, not guarantees. Differences between "
            "countries are small, so treat the ranking as a hint."
        )


# ---------------------------------------------------------
# TAB 2: BRAND STUDIO
# ---------------------------------------------------------

@st.cache_resource
def load_name_model():

    try:

        return (
            joblib.load(MODELS / "name_score_model.pkl"),
            joblib.load(MODELS / "name_score_ref.pkl")
        )

    except Exception:

        return None


with tab2:

    st.subheader("Name and logo")

    NS = load_name_model()

    if st.session_state.get("names_cat") != main_cat:

        st.session_state.update(
            names_cat=main_cat,
            names=[],
            seen_names=[]
        )

    tone = st.radio(
        "Style",
        ab.TONES,
        horizontal=True
    )

    idea = st.text_input(
        "Type your own idea or keywords (optional)",
        placeholder="e.g. something fresh, short, ends with 'ly'"
    )

    has_names = bool(st.session_state["names"])

    if st.button(
        "🔄 Generate new names" if has_names else "Generate names"
    ):

        if not desc.strip() and not idea.strip():

            st.warning(
                "Add a product description above, "
                "or type an idea here."
            )

        else:

            with st.spinner("Thinking of names..."):

                new, err = ab.generate_names(
                    api_key,
                    desc,
                    main_cat,
                    tone,
                    idea,
                    avoid=st.session_state["seen_names"]
                )

            st.session_state["names"] = new

            st.session_state["seen_names"] = (
                st.session_state["seen_names"] + new
            )

            if err:
                st.warning(err)

    names = st.session_state["names"]

    scores = {}

    if names and NS:

        scores = dict(
            zip(
                names,
                nu.score_names(NS[0], NS[1], names, main_cat)
            )
        )

        names = sorted(
            names,
            key=lambda x: -scores[x]
        )

    choice = None

    if names:

        choice = st.radio(
            "Pick a name",
            names,
            horizontal=True,
            format_func=(
                lambda x: f"{x} ({scores[x]})"
            ) if scores else str
        )

        if scores:

            st.caption(
                f"Number = name style score (0-100) compared "
                f"with past {main_cat} Kickstarter titles. "
                "It is a weak signal: goal size and category "
                "matter far more than the name."
            )

    custom = st.text_input(
        "...or use your own exact name"
    )

    if custom.strip() and NS:

        s_custom = nu.score_names(
            NS[0],
            NS[1],
            [custom.strip()],
            main_cat
        )[0]

        st.caption(
            f"Style score for your name: {s_custom}"
        )

    final_name = custom.strip() or choice or ""

    st.session_state["brand_name"] = final_name

    if final_name:

        logo = ab.make_logo(
            final_name,
            brand_color,
            tone
        )

        st.session_state["logo"] = logo

        c1, c2 = st.columns([1, 2])

        c1.image(
            logo,
            width=160
        )

        c2.markdown("**Your brand mark is ready**")

        c2.download_button(
            "Download logo (PNG)",
            ab.pil_to_png_bytes(logo),
            file_name=f"{final_name}_logo.png".replace(" ", "_"),
            mime="image/png"
        )

    else:

        st.info(
            "Generate names and pick one, or type your own."
        )


# ---------------------------------------------------------
# TAB 3: AD STUDIO
# ---------------------------------------------------------

with tab3:

    st.subheader("Ad studio")

    brand_name = st.session_state.get("brand_name", "")

    if not brand_name:

        st.info(
            "Create a name in Brand Studio first."
        )

    else:

        c1, c2 = st.columns(2)

        platform = c1.selectbox(
            "Platform",
            list(ab.PLATFORMS)
        )

        ad_type = c2.radio(
            "Ad type",
            ["Image ad", "Carousel ad", "Video ad"],
            horizontal=True
        )

        size = ab.PLATFORMS[platform]["size"]

        style = ab.age_style(age)

        st.caption(
            f"Ad style for age {age}: **{style['label']}**. "
            f"The opening hook stays on screen for "
            f"{style['hook_secs']:g} seconds, "
            f"with {style['n_scenes']} quick scenes over "
            f"about {style['seconds']} seconds."
        )

        source = st.radio(
            "Ad source",
            [
                "AI-designed ad (made for me)",
                "Use my own photo or video"
            ],
            horizontal=True
        )

        use_own = source.startswith("Use my own")

        use_photo = None
        use_video = None
        use_ai_image = False

        if use_own:

            if photo is None and video_bytes is None:

                st.warning(
                    "Upload your product photo or video "
                    "in the product brief above, or switch "
                    "to the AI-designed ad."
                )

            elif photo is not None:

                use_photo = photo

                st.caption(
                    "Your photo will be the background."
                )

            elif ad_type == "Video ad":

                use_video = video_bytes

                st.caption(
                    "Your video will be edited with an age-tailored opening hook. "
                    "used, with text added on top."
                )

            else:

                st.warning(
                    "You uploaded a video. Choose Video ad, "
                    "or upload a photo for image and carousel ads."
                )

        else:

            st.caption(
                "AI writes the copy for your audience "
                "and the app designs the ad."
            )

            use_ai_image = st.checkbox(
                "Also create an AI background image with Gemini "
                "(needs image access; may not work on every free key)"
            )

        blocked = (
            use_own
            and use_photo is None
            and use_video is None
        )

        label = (
            "🔄 Generate a new version"
            if st.session_state.get("ad")
            else "Generate ad"
        )

        if st.button(
            label,
            type="primary",
            disabled=blocked
        ):

            with st.spinner(
                "Writing copy and building your ad..."
            ):

                copy, err = ab.generate_ad_copy(
                    api_key,
                    brand_name,
                    desc,
                    main_cat,
                    age,
                    platform
                )

                if err:
                    st.warning(err)

                logo = st.session_state.get("logo")

                bg = use_photo

                if use_ai_image:

                    bg, ierr = ab.generate_ai_image(
                        api_key,
                        ab.ai_image_prompt(
                            desc or main_cat,
                            main_cat,
                            age
                        )
                    )

                    if ierr:
                        st.warning(
                            f"{ierr} Using the designed background instead."
                        )

                result = {
                    "type": ad_type,
                    "platform": platform,
                    "copy": copy,
                    "style": style
                }

                try:

                    if ad_type == "Image ad":

                        result["images"] = [
                            ab.make_ad_image(
                                size,
                                brand_name,
                                copy["headline"],
                                copy["tagline"],
                                copy["cta"],
                                brand_color,
                                photo=bg,
                                logo=logo,
                                upper=style["upper"]
                            )
                        ]

                    elif ad_type == "Carousel ad":

                        result["images"] = ab.make_carousel_slides(
                            size,
                            brand_name,
                            copy["slides"],
                            copy["cta"],
                            brand_color,
                            photo=bg,
                            logo=logo,
                            upper=style["upper"]
                        )

                    elif use_video is not None:

                        with tempfile.NamedTemporaryFile(
                            suffix=".mp4",
                            delete=False
                        ) as t:

                            t.write(use_video)
                            vpath = t.name

                        try:

                            hook_txt = (
                                copy["hook"].upper()
                                if style["upper"]
                                else copy["hook"]
                            )

                            hook_ov = ab.make_video_overlay(
                                size,
                                brand_name,
                                hook_txt,
                                "",
                                brand_color,
                                logo=logo
                            )

                            main_ov = ab.make_video_overlay(
                                size,
                                brand_name,
                                copy["headline"],
                                copy["cta"],
                                brand_color,
                                logo=logo
                            )

                            result["video"] = ab.make_video_on_upload(
                                vpath,
                                size,
                                hook_ov,
                                main_ov,
                                hook_secs=style["hook_secs"]
                            )

                        finally:

                            os.remove(vpath)

                    else:

                        scenes = ab.make_carousel_slides(
                            size,
                            brand_name,
                            copy["slides"],
                            copy["cta"],
                            brand_color,
                            photo=bg,
                            logo=logo,
                            show_index=False,
                            photo_all=True,
                            upper=style["upper"]
                        )

                        result["video"] = ab.make_video_from_scenes(
                            scenes,
                            seconds=style["seconds"],
                            zoom=style["zoom"],
                            hook_seconds=style["hook_secs"]
                        )

                    st.session_state["ad"] = result

                except Exception as e:

                    st.error(
                        f"Could not build the ad: {e}"
                    )

        R = st.session_state.get("ad")

        if R:

            st.markdown(
                f"**{R['type']} for {R['platform']}**"
            )

            st.caption(
                f"Hook: {R['copy'].get('hook', '')} | "
                f"Style: {R['style']['label']}"
            )

            safe = brand_name.replace(" ", "_")

            if "video" in R:

                v1, v2, v3 = st.columns([1.5, 1, 1.5])

                with v2:

                    st.video(
                        R["video"],
                        autoplay=False
                    )

                st.download_button(
                    "Download video (MP4)",
                    R["video"],
                    file_name=f"{safe}_ad.mp4",
                    mime="video/mp4"
                )

            elif len(R["images"]) == 1:

                st.image(
                    R["images"][0],
                    width=220
                )

                st.download_button(
                    "Download image ad (PNG)",
                    ab.pil_to_png_bytes(R["images"][0]),
                    file_name=f"{safe}_ad.png",
                    mime="image/png"
                )

            else:

                cols = st.columns(min(3, len(R["images"])))

                for i, im in enumerate(R["images"]):

                    with cols[i % len(cols)]:
                        st.image(im, width=170)

                st.download_button(
                    "Download all slides (ZIP of PNGs)",
                    ab.zip_images(R["images"]),
                    file_name=f"{safe}_carousel.zip",
                    mime="application/zip"
                )


# ---------------------------------------------------------
# TAB 4: POSTING GUIDE
# ---------------------------------------------------------

with tab4:

    st.subheader("Posting guide")

    st.markdown(
        f"Recommended places to post for an audience around "
        f"**{age}** in **{main_cat}** "
        "(general platform best practice):"
    )

    for plat, fmt, why in ab.recommend_formats(age, main_cat):

        st.markdown(
            f"- **{plat}**: {fmt}, because {why}."
        )

    R = st.session_state.get("ad")

    pick = st.selectbox(
        "Platform details",
        list(ab.PLATFORMS),
        index=(
            list(ab.PLATFORMS).index(R["platform"])
            if R else 0
        )
    )

    info = ab.PLATFORMS[pick]

    st.markdown(
        f"**Size:** {info['size'][0]} x {info['size'][1]} px | "
        f"**Format:** {info['format']} | "
        f"**Length:** {info['length']}"
    )

    for tip in info["tips"]:

        st.markdown(f"- {tip}")

    if R:

        st.markdown(
            "**Caption and hashtags from your latest ad**"
        )

        st.text_area(
            "Caption",
            R["copy"]["caption"] + "\n\n" +
            " ".join(R["copy"]["hashtags"]),
            height=120
        )

        with st.expander("Video script (hook first)"):

            for line in R["copy"]["script"]:

                st.markdown(f"- {line}")

    st.markdown("**How to post**")

    st.markdown(
        "1. Download your ad from the Ad Studio tab.\n"
        "2. Open the platform below and upload the file.\n"
        "3. Paste the caption and hashtags.\n"
        "4. Optional: promote the post with the platform's own ad tools."
    )

    st.link_button(
        f"Open {info['app']}",
        info["link"]
    )

    st.info(
        "No tool can guarantee that your ad appears after "
        "a certain number of scrolls. That depends on each "
        "platform's algorithm and on your ad budget."
    )

    with st.expander("What does our ad data say?"):

        st.write(
            "The Social Media Ad dataset showed no statistically "
            "significant link between audience, device or ad "
            "category and purchases (chi-square p > 0.05, "
            "model ROC-AUC about 0.50). The platform advice "
            "above is therefore general best practice, not "
            "a finding from the data."
        )