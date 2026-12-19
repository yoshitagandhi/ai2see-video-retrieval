"""Check with an open-vocabulary object detector that the named object is in the answer frame.

CLIP's word test (retrieval/rejection.py) cannot tell an absent object from a
present one when the rest of the scene matches: a gym with people walking
supports "a cyclist riding across the gym floor" almost as well as a real
cyclist would. A detector looks for the object itself and must place a box on
it. OWL-ViT and OWLv2 (Minderer et al. 2022 and 2023), loaded with Hugging Face
transformers, score every image patch as a box against free-text queries; the
sigmoid score is between 0 and 1.

What is looked for comes from the query's target phrase (the words before
"on", "near", "beside" and similar; time clauses dropped):
  the subject     the words before the first preposition, "-ing" verb or comma
                  ("a cyclist", "a bright yellow school bus", "a red bicycle");
                  "rows of benches" gives "benches", and a place ("the waiting
                  area") gives nothing, since a detector looks for objects
  worn or held    the words after "wearing", "holding", "carrying", "pushing",
                  "pulling" or "riding" ("a bright yellow motorcycle helmet")
Words that only name a role ("someone", "customer", "seller") become "person".
The frame stored for the answer (retrieval/frames_store.py) is cut into two
overlapping squares, left and right, so small objects are seen larger; each
phrase's score is its best box in either square, and the answer's detector
score is the lowest of its phrases' scores: every named object must be found.
The rule's min_detector (fitted by retrieval/calibrate_detector.py) turns a
score below it into NOT_FOUND.

With OWL-ViT B/32 on 960 px frames no limit helped (a real fire hydrant scored
0.010, an absent police car 0.468). The default is OWLv2 on full-HD frames, cut
off at 0.155 on 97 calibration items; see NOTES.md, Stage 4 step 5.
"""

from __future__ import annotations

import logging
import re

import numpy as np

from retrieval.search import LEADING_INSTRUCTION, TIME_CLAUSE, target_phrase

logger = logging.getLogger(__name__)

DETECTOR_ID = "google/owlv2-base-patch16-ensemble"
DETECTORS = {
    "owlvit-b32": "google/owlvit-base-patch32",
    "owlvit-b16": "google/owlvit-base-patch16",
    "owlv2-b16": "google/owlv2-base-patch16-ensemble",
}
PROMPT = "a photo of {}"
CUT_WORDS = {
    "in", "on", "at", "with", "near", "beside", "behind", "across", "along", "through", "over", "under", "from",
    "to", "toward", "towards", "of", "by", "between", "past", "into", "onto", "inside", "outside", "around",
    "next", "as", "while", "and", "who", "that", "which", "is", "are", "after", "before", "among", "against",
    "down", "up", "above", "below", "beneath", "beyond", "within", "left", "right", "away", "forward", "back",
}
CARRY_WORDS = {"wearing", "holding", "carrying", "pushing", "pulling", "riding"}
ROLE_WORDS = {"someone", "somebody", "anyone", "anybody", "customer", "seller", "shopper", "vendor", "visitor",
              "passenger", "individual", "people"}
PARTICIPLES = {"parked", "seated", "placed", "stacked", "mounted", "positioned", "located", "dressed", "upright"}
DETERMINERS = {"a", "an", "the", "some", "one", "two", "three", "several", "its", "their", "his", "her", "many"}
SKIPPED = {"again", "still", "now", "then", "already", "also", "just"}
QUANTITY_WORDS = {"row", "rows", "pair", "pairs", "group", "groups", "line", "lines", "set", "sets", "stack", "stacks",
                  "pile", "piles", "bunch", "couple", "number", "lot", "lots"}
PLACE_NOUNS = {"area", "room", "lot", "hallway", "corridor", "gym", "floor", "wall", "scene", "view", "space", "hall",
               "lobby", "street", "road", "driveway", "court", "field", "station", "building", "entrance", "foreground",
               "background", "side", "edge", "corner", "middle", "centre", "center"}
MAX_PHRASE_WORDS = 4


def _chunk(tokens: list[str]) -> str | None:
    """Join a run of tokens into a detector phrase, or None for a place ("the waiting area") or nothing.

    Determiners and time adverbs are dropped, role words become "person",
    trailing participles ("parked") are removed and at most MAX_PHRASE_WORDS
    words are kept, counted from the end where the noun is.
    """
    words = [word for word in tokens if word not in DETERMINERS and word not in SKIPPED]
    words = ["person" if word in ROLE_WORDS else word for word in words]
    while words and words[-1] in PARTICIPLES:
        words.pop()
    words = words[-MAX_PHRASE_WORDS:]
    if not words or words[-1] in PLACE_NOUNS:
        return None
    return " ".join(words)


def _ends_chunk(token: str, following: str | None) -> bool:
    """Whether a token ends the current noun phrase.

    An "-ing" word is a verb ("riding across", "walking left", "passing the
    cars") when a cut word, a determiner or nothing follows it, and a modifier
    ("waiting area", "freestanding sign") when a noun follows.
    """
    if token == "," or token in CUT_WORDS or token in CARRY_WORDS:
        return True
    if token.endswith("ing"):
        return following is None or following == "," or following in CUT_WORDS or following in DETERMINERS
    return False


def object_phrases(text: str) -> list[str]:
    """The objects a frame must show for this query, as short detector phrases."""
    source = TIME_CLAUSE.sub("", target_phrase(LEADING_INSTRUCTION.sub("", text))).strip().rstrip(".")
    tokens = re.findall(r"[a-z][a-z'-]*|,", source.lower())
    phrases, current, collecting = [], [], True
    for position, token in enumerate(tokens + [","]):
        following = tokens[position + 1] if position + 1 < len(tokens) else None
        if token == "of" and current and current[-1] in QUANTITY_WORDS:
            current = []
            continue
        if not _ends_chunk(token, following):
            if collecting:
                current.append(token)
            continue
        if collecting and current:
            phrase = _chunk(current)
            if phrase and phrase not in phrases:
                phrases.append(phrase)
        current = []
        collecting = token in CARRY_WORDS
    return phrases


CROPS = ("halves", "tiles")


def squares(image_rgb: np.ndarray) -> list[np.ndarray]:
    """The left and right squares of a wide frame (the whole frame when it is not wide)."""
    height, width = image_rgb.shape[:2]
    if width <= height:
        return [image_rgb]
    return [image_rgb[:, :height], image_rgb[:, width - height:]]


def crops_of(image_rgb: np.ndarray, mode: str = "halves") -> list[np.ndarray]:
    """The squares the detector sees: two halves, or the six overlapping 2x3 tiles used for CLIP's evidence index."""
    if mode == "halves":
        return squares(image_rgb)
    if mode == "tiles":
        from retrieval.encoder import tile_boxes

        height, width = image_rgb.shape[:2]
        return [image_rgb[y:y + side, x:x + side] for x, y, side in tile_boxes(width, height, 2, 3)] or [image_rgb]
    raise ValueError(f"Unknown crops '{mode}', expected one of {CROPS}")


def resolve_detector(name: str | None) -> str:
    """A short name from DETECTORS, or a Hugging Face model ID, as a model ID."""
    return DETECTORS.get(name or "", name or DETECTOR_ID)


class ObjectDetector:
    """OWL-ViT or OWLv2 on CPU or GPU; scores phrases on images.

    OWLv2 (Minderer et al., "Scaling Open-Vocabulary Object Detection", 2023)
    sees 960 px inputs in 16 px patches, against OWL-ViT B/32's 768 px in 32 px
    patches, so a 30 px object covers several patches instead of part of one.
    """

    def __init__(self, model_id: str = DETECTOR_ID, device: str | None = None, crops: str = "halves"):
        import torch

        if crops not in CROPS:
            raise ValueError(f"Unknown crops '{crops}', expected one of {CROPS}")
        self.crops = crops
        model_id = resolve_detector(model_id)
        if "owlv2" in model_id:
            from transformers import Owlv2ForObjectDetection as DetectorModel
            from transformers import Owlv2Processor as DetectorProcessor
        else:
            from transformers import OwlViTForObjectDetection as DetectorModel
            from transformers import OwlViTProcessor as DetectorProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading detector %s on %s", model_id, self.device)
        self.processor = DetectorProcessor.from_pretrained(model_id)
        self.model = DetectorModel.from_pretrained(model_id).to(self.device).eval()
        self.model_id = model_id
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def phrase_scores(self, image_rgb: np.ndarray, phrases: list[str]) -> dict[str, float]:
        """Best box score of each phrase over the frame's squares."""
        import torch
        from PIL import Image

        if not phrases:
            return {}
        crops = [Image.fromarray(np.ascontiguousarray(crop)) for crop in crops_of(image_rgb, self.crops)]
        prompts = [PROMPT.format(phrase) for phrase in phrases]
        inputs = self.processor(text=[prompts] * len(crops), images=crops, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        best = torch.sigmoid(logits.float()).amax(dim=1).amax(dim=0).cpu().numpy()
        return {phrase: round(float(value), 4) for phrase, value in zip(phrases, best)}

    def describe(self) -> dict:
        return {"model_id": self.model_id, "revision": self.revision, "device": self.device, "prompt": PROMPT,
                "crops": self.crops}


def detector_evidence(detector: ObjectDetector, image_rgb: np.ndarray | None, text: str) -> dict:
    """The detector score of one answer frame: the lowest best-box score over the query's object phrases."""
    phrases = object_phrases(text)
    if image_rgb is None or not phrases:
        return {"detector": None, "detector_phrases": {}}
    scores = detector.phrase_scores(image_rgb, phrases)
    return {"detector": min(scores.values()), "detector_phrases": scores}
