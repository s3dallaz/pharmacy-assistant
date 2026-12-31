"""Fixed rules that run before the AI, so sensitive cases never depend on the model."""

import re

# Written in the simplified spelling that _normalize() produces.
_PREFIX = r"(?<!\w)(?:و|ف)?(?:ال|لل|بال|ب|ل)?"
_SENSITIVE = re.compile(
    _PREFIX
    + r"(?:حامل|حمل|حملي|مرضع|مرضعه|رضاعه|رضاعتي|ارضع|برضع|بارضع"  # pregnancy, breastfeeding
    r"|رضيع|رضيعي|رضيعه|مولود|حديثي الولاده"  # babies
    r"|حساسيه|حساسيتي"  # allergy (not "حساسه", which is just sensitive skin)
    r"|اكزيما|اكزيمه|صدفيه|ثعلبه|بهاق|فطريات"  # skin and hair diseases
    r"|روكتان|راكوتان|ايزوتريتينوين|مضاد حيوي"
    r"|حقن|حقنه|امبول|امبولات|اقراص|فيتامين دال|فيتامين د)(?!\w)"  # medicines
)
_URGENT = re.compile(
    r"ضيق (?:في |ف )?(?:ال)?(?:تنفس|نفس)|(?:مش|مو|لا|ما) ?(?:قادر|قادره|اقدر|استطيع) (?:ا?تنفس|اخد نفسي)"
    r"|(?:تورم|ورم|انتفاخ) (?:في |ف )?(?:ال)?(?:وجه|وش|وشي|وجهي|شفايف|شفايفي|لسان|لساني|حلق|زور)"
    r"|(?:وشي|وجهي|شفايفي|لساني|عيني) (?:ورم|ورمت|وارم|وارمه|تورم|تورمت|انتفخ|انتفخت)"
)


def _normalize(text: str) -> str:
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)  # vowel marks and stretching
    text = re.sub("[أإآ]", "ا", text)
    return re.sub(r"\s+", " ", text.replace("ى", "ي").replace("ة", "ه"))


def is_sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(_normalize(text)))


def is_urgent(text: str) -> bool:
    return bool(_URGENT.search(_normalize(text)))
