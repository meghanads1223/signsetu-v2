"""
Rule-based grammar for SignSetu (no machine learning, just rules).

  translate(signs)  ISL sign order -> English sentence
                    ISL puts the time first and the verb last (e.g. TOMORROW I SCHOOL GO),
                    English puts the verb after the subject and the time last (I will go to school tomorrow).
  reverse(text)     English sentence -> ISL sign order (the opposite direction)

The lexicon has the 32 signs of the INCLUDE subset you downloaded (greetings, pronouns, days and time)
plus a few EXTRA words (marked below) so the verb and tense rules can be shown. The extra words
do not have sign videos yet. Add a word to LEXICON to teach the rules a new sign.
"""
import re

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

# pos: greet (fixed phrase) | pron (subject) | time (time word) | noun | verb
LEXICON = {
    # ---- greetings: fixed English phrases
    "hello": {"pos": "greet", "text": "Hello."},
    "how are you": {"pos": "greet", "text": "How are you?"},
    "alright": {"pos": "greet", "text": "Alright."},
    "good morning": {"pos": "greet", "text": "Good morning."},
    "good afternoon": {"pos": "greet", "text": "Good afternoon."},
    "good evening": {"pos": "greet", "text": "Good evening."},
    "good night": {"pos": "greet", "text": "Good night."},
    "thank you": {"pos": "greet", "text": "Thank you."},
    "pleased": {"pos": "greet", "text": "Pleased to meet you."},   # assumed meaning, edit if needed
    # ---- pronouns
    "i": {"pos": "pron", "text": "I", "third": False},
    "you": {"pos": "pron", "text": "you", "third": False},
    "he": {"pos": "pron", "text": "he", "third": True},
    "she": {"pos": "pron", "text": "she", "third": True},
    "it": {"pos": "pron", "text": "it", "third": True},
    "we": {"pos": "pron", "text": "we", "third": False},
    "they": {"pos": "pron", "text": "they", "third": False},
    "you (plural)": {"pos": "pron", "text": "you all", "third": False},
    # ---- time words
    "today": {"pos": "time", "text": "today", "tense": "present"},
    "tomorrow": {"pos": "time", "text": "tomorrow", "tense": "future"},
    "yesterday": {"pos": "time", "text": "yesterday", "tense": "past"},
    # ---- time as nouns
    "week": {"pos": "noun", "text": "week"},
    "month": {"pos": "noun", "text": "month"},
    "year": {"pos": "noun", "text": "year"},
    "hour": {"pos": "noun", "text": "hour"},
    "minute": {"pos": "noun", "text": "minute"},
    # ---- EXTRA words (no sign videos yet), only here to show the verb and tense rules
    "water": {"pos": "noun", "text": "water", "extra": True},
    "food": {"pos": "noun", "text": "food", "extra": True},
    "school": {"pos": "noun", "text": "school", "extra": True, "place": "to"},
    "home": {"pos": "noun", "text": "home", "extra": True, "place": ""},
    "eat": {"pos": "verb", "base": "eat", "past": "ate", "third": "eats", "extra": True},
    "drink": {"pos": "verb", "base": "drink", "past": "drank", "third": "drinks", "extra": True},
    "go": {"pos": "verb", "base": "go", "past": "went", "third": "goes", "motion": True, "extra": True},
    "come": {"pos": "verb", "base": "come", "past": "came", "third": "comes", "motion": True, "extra": True},
    "want": {"pos": "verb", "base": "want", "past": "wanted", "third": "wants", "extra": True},
    "like": {"pos": "verb", "base": "like", "past": "liked", "third": "likes", "extra": True},
    "need": {"pos": "verb", "base": "need", "past": "needed", "third": "needs", "extra": True},
    "work": {"pos": "verb", "base": "work", "past": "worked", "third": "works", "extra": True},
}
for _day in WEEKDAYS:
    LEXICON[_day] = {"pos": "time", "text": f"on {_day.capitalize()}", "tense": "present"}

DISPLAY = {   # nicer names for the signs whose label is not just the capitalised key
    "i": "I", "you (plural)": "you (plural)", "how are you": "How are you",
    "good morning": "Good Morning", "good afternoon": "Good afternoon",
    "good evening": "Good evening", "good night": "Good night", "thank you": "Thank you",
    "he": "he", "she": "she", "it": "it", "we": "we", "they": "they", "you": "you",
}


def label_of(key):
    """The sign label used in the dataset (for example 'Good Morning', 'he')."""
    return DISPLAY.get(key, key.capitalize())


def key_of(label):
    return re.sub(r"\s+", " ", label.strip().lower())


# ---------------------------------------------------------------- sign order -> English
def _finish(words):
    text = " ".join(w for w in words if w).strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    if text[-1] not in ".?!":
        text += "."
    return text


def _clause(entries, notes):
    subj = next((e for e in entries if e["pos"] == "pron"), None)
    verbs = [e for e in entries if e["pos"] == "verb"]
    times = [e for e in entries if e["pos"] == "time"]
    nouns = [e for e in entries if e["pos"] == "noun"]

    tenses = [e["tense"] for e in times]
    tense = "future" if "future" in tenses else "past" if "past" in tenses else "present"

    if not verbs:
        if len(entries) > 1:
            notes.append("No verb sign found, so the signs are shown in the order you signed them.")
        words = ([subj["text"]] if subj else []) + [n["text"] for n in nouns] + [t["text"] for t in times]
        return _finish(words)

    v = verbs[0]
    words = []
    if subj:
        words.append(subj["text"])
        if tense == "future":
            words += ["will", v["base"]]
        elif tense == "past":
            words.append(v["past"])
        else:
            words.append(v["third"] if subj["third"] else v["base"])
    else:
        words.append(v["base"])          # no subject: treated as a command, e.g. "Drink water."
    for n in nouns:
        prep = n.get("place", "") if v.get("motion") else ""
        words.append((prep + " " + n["text"]).strip())
    words += [t["text"] for t in times]
    return _finish(words)


def translate(signs):
    """signs: list of sign labels in the order they were signed. Returns {sentence, notes, entries}."""
    notes, parts, clause, shown = [], [], [], []
    for label in signs:
        entry = LEXICON.get(key_of(label))
        if entry is None:
            notes.append(f'"{label}" is not in the grammar lexicon yet and was skipped.')
            continue
        shown.append(label)
        if entry["pos"] == "greet":
            if clause:
                parts.append(_clause(clause, notes))
                clause = []
            parts.append(entry["text"])
        else:
            clause.append(entry)
    if clause:
        parts.append(_clause(clause, notes))
    return {"sentence": " ".join(p for p in parts if p), "notes": notes, "signs": shown}


# ---------------------------------------------------------------- English -> sign order
PHRASES = {
    ("how", "are", "you"): "how are you",
    ("good", "morning"): "good morning",
    ("good", "afternoon"): "good afternoon",
    ("good", "evening"): "good evening",
    ("good", "night"): "good night",
    ("thank", "you"): "thank you",
    ("thanks",): "thank you",
    ("nice", "to", "meet", "you"): "pleased",
    ("pleased", "to", "meet", "you"): "pleased",
    ("pleased",): "pleased",
    ("you", "all"): "you (plural)",
    ("you", "guys"): "you (plural)",
    ("y'all",): "you (plural)",
    ("hello",): "hello",
    ("hi",): "hello",
    ("hey",): "hello",
    ("alright",): "alright",
}
PRONOUNS = {"i": "i", "me": "i", "you": "you", "he": "he", "him": "he", "she": "she", "her": "she",
            "it": "it", "we": "we", "us": "we", "they": "they", "them": "they"}
STOPWORDS = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "will", "would", "shall",
             "do", "does", "did", "to", "on", "in", "at", "this", "that", "please", "and", "my", "your"}

VERB_FORMS = {}
for _key, _e in LEXICON.items():
    if _e["pos"] == "verb":
        VERB_FORMS[_e["base"]] = (_key, "present")
        VERB_FORMS[_e["third"]] = (_key, "present")
        VERB_FORMS[_e["past"]] = (_key, "past")


def _tokens(text):
    text = text.lower().replace("’", "'")
    return re.findall(r"[a-z']+", text)


def _lookup(word):
    """Single word -> (lexicon key, tense or None) or None."""
    if word in PRONOUNS:
        return PRONOUNS[word], None
    if word in VERB_FORMS:
        key, tense = VERB_FORMS[word]
        return key, tense
    if word in LEXICON and LEXICON[word]["pos"] in ("time", "noun"):
        return word, None
    return None


def _isl_order(items, notes):
    """items: list of dicts with key/pos. ISL order: time, subject, objects, verb."""
    times = [i for i in items if i["pos"] == "time"]
    subj = [i for i in items if i["pos"] == "pron"]
    objs = [i for i in items if i["pos"] in ("noun", "unknown")]
    verbs = [i for i in items if i["pos"] == "verb"]
    if verbs:
        tenses = {i.get("tense") for i in verbs} - {None}
        if "past" in tenses and not times:
            notes.append("Past tense: ISL shows time with a time sign such as Yesterday, which was not in the sentence.")
    return times + subj + objs + verbs


def reverse(text):
    """English text -> signs in ISL order. Returns {signs: [{word, label, key}], notes}."""
    words = _tokens(text)
    notes, out, segment = [], [], []

    def flush():
        nonlocal segment
        out.extend(_isl_order(segment, notes))
        segment = []

    i = 0
    while i < len(words):
        matched = False
        for n in (4, 3, 2, 1):
            chunk = tuple(words[i:i + n])
            if len(chunk) == n and chunk in PHRASES:
                key = PHRASES[chunk]
                entry = LEXICON[key]
                if entry["pos"] == "greet":
                    flush()
                    out.append({"word": " ".join(chunk), "key": key, "pos": "greet"})
                else:
                    segment.append({"word": " ".join(chunk), "key": key, "pos": entry["pos"]})
                i += n
                matched = True
                break
        if matched:
            continue

        w = words[i]
        i += 1
        found = _lookup(w)
        if found:
            key, tense = found
            segment.append({"word": w, "key": key, "pos": LEXICON[key]["pos"], "tense": tense})
        elif w in STOPWORDS:
            continue
        else:
            segment.append({"word": w, "key": None, "pos": "unknown"})
    flush()

    signs = [{"word": o["word"], "key": o["key"], "label": label_of(o["key"]) if o["key"] else None} for o in out]
    if any(s["label"] is None for s in signs):
        notes.append("Words without a sign are shown in grey.")
    return {"signs": signs, "notes": notes}
