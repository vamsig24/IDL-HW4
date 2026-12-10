"""Training-only data augmentation for HW4P2.

The competition test set uses WebNLG graphs whose entities were renamed to
fictional names, and includes domains/relations not seen in training. These
helpers build extra *training* examples from the training records only:

- rename:    consistently replace rare name words in triples AND references
             with invented or borrowed words (teaches copying unseen names)
- shuffle:   permute triple order
- disambig:  append a WebNLG-style disambiguator, e.g. ``_(band)``, to an
             entity without changing the reference text
- punct:     surface noise in triples (spacing around ``|``, quote style)
- merge:     join two small graphs into one larger graph; references joined

"""
from __future__ import annotations

import copy
import random
import re
from collections import Counter

_NUMERIC = re.compile(r"^[\"']?[-+−]?\d[\d.,:/\s-]*[\"']?$")
_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]+")
_KEEP = {"of", "the", "and", "de", "la", "le", "von", "van", "der", "del", "da", "do",
         "du", "di", "y", "in", "at", "on", "for", "a", "an", "St", "Jr", "Sr"}
_ONSETS = ["b", "br", "c", "ch", "d", "dr", "f", "g", "gr", "h", "k", "l", "m", "n", "p",
           "pr", "r", "s", "sh", "st", "t", "tr", "v", "w", "z", "th", "cl", "fl", "j"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "io", "ou", "y"]
_CODAS = ["", "", "n", "r", "l", "s", "th", "nd", "rk", "m", "x", "ck", "st", "ra", "na", "ia"]

DEFAULT_AUGMENTATION = {
    "enabled": False,
    "copies": 1,            # augmented copies per training record (originals kept)
    "seed": 11785,
    "rename_prob": 0.8,     # chance a copy has its rare name words renamed
    "rename_word_prob": 0.8,  # per rare word, chance it is renamed
    "invented_prob": 0.5,   # invented pseudo-word vs. borrowed rare training word
    "shuffle_prob": 0.5,
    "disambig_prob": 0.1,
    "punct_prob": 0.1,
    "merge_prob": 0.1,
    "max_triples": 7,
}


def _split(triple):
    parts = [part.strip() for part in triple.split("|")]
    return parts if len(parts) == 3 else None


def _join(parts):
    return " | ".join(parts)


def _entity_words(entity):
    if _NUMERIC.match(entity):
        return []
    return _WORD.findall(entity)


class _Vocab:
    """Name-word statistics from the training triples."""

    def __init__(self, records, common_min_entities=12):
        entities = set()
        disambig = Counter()
        for record in records:
            for triple in record["triples"]:
                parts = _split(triple)
                if parts:
                    entities.update((parts[0], parts[2]))
        per_word = Counter()  # number of DISTINCT entities containing the word
        for entity in entities:
            for word in set(_entity_words(entity)):
                per_word[word] += 1
            match = re.search(r"_\(([^()]+)\)$", entity)
            if match:
                disambig[match.group(1)] += 1
        # Words written in lowercase in references are ordinary English
        # (house music, fried chicken, fighter pilot): never rename them.
        lower_text = Counter(word for record in records for ref in record["references"]
                             for word in _WORD.findall(ref) if word.islower())
        english = {w for w, n in lower_text.items() if n >= 2}
        # Frequent words (Airport, University, River, F, C, ...) carry meaning; keep them.
        self.common = {w for w, n in per_word.items() if n >= common_min_entities}
        self.common |= {w for w in per_word if w.lower() in english}
        self.rare = sorted(w for w in per_word if w not in self.common
                           and w not in _KEEP and len(w) > 1 and w[0].isupper())
        self.disambig = [d for d, _ in disambig.most_common(200)] or ["band", "film", "album"]

    def is_renamable(self, word):
        return (len(word) > 1 and word[0].isupper() and word not in self.common
                and word not in _KEEP)


def _invent_word(rng, like):
    syllables = max(1, min(4, round(len(like) / 3.5)))
    word = "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(syllables))
    word += rng.choice(_CODAS)
    word = word[: max(3, len(like) + 2)]
    if like.isupper() and len(like) > 1:
        return word.upper()
    return word[0].upper() + word[1:]


def _rename(record, vocab, rng, cfg):
    words = []
    for triple in record["triples"]:
        parts = _split(triple)
        if parts:
            for entity in (parts[0], parts[2]):
                words.extend(w for w in _entity_words(entity) if vocab.is_renamable(w))
    mapping = {}
    for word in dict.fromkeys(words):
        if rng.random() >= cfg["rename_word_prob"]:
            continue
        if rng.random() < cfg["invented_prob"] or not vocab.rare:
            new = _invent_word(rng, word)
        else:
            new = rng.choice(vocab.rare)
        if new != word:
            mapping[word] = new
    if not mapping:
        return record
    pattern = re.compile(r"(?<![A-Za-zÀ-ÿĀ-ž])(" + "|".join(
        re.escape(w) for w in sorted(mapping, key=len, reverse=True)) + r")(?![A-Za-zÀ-ÿĀ-ž])")
    swap = lambda text: pattern.sub(lambda m: mapping[m.group(1)], text)

    triples = []
    for triple in record["triples"]:
        parts = _split(triple)
        # Relations are camelCase identifiers; only rename subject/object.
        triples.append(_join([swap(parts[0]), parts[1], swap(parts[2])]) if parts else triple)
    out = dict(record, triples=triples, references=[swap(r) for r in record["references"]])
    return out


def _disambig(record, vocab, rng):
    triples = list(record["triples"])
    index = rng.randrange(len(triples))
    parts = _split(triples[index])
    if not parts:
        return record
    side = rng.choice((0, 2))
    entity = parts[side]
    if _NUMERIC.match(entity) or entity.startswith('"') or entity.endswith(")"):
        return record
    new_entity = f"{entity}_({rng.choice(vocab.disambig)})"
    # Rename the entity everywhere in this graph so triples stay consistent.
    triples = [_join([new_entity if p == entity and i != 1 else p for i, p in enumerate(_split(t))])
               if _split(t) else t for t in triples]
    return dict(record, triples=triples)


def _punct(record, rng):
    triples = []
    for triple in record["triples"]:
        parts = _split(triple)
        if not parts or rng.random() > 0.5:
            triples.append(triple)
            continue
        subject, relation, obj = parts
        choice = rng.randrange(3)
        if choice == 0 and not _NUMERIC.match(obj) and not obj.startswith('"'):
            obj = f'"{obj.replace("_", " ")}"'
        elif choice == 1 and obj.startswith('"') and obj.endswith('"'):
            obj = obj[1:-1]
        triples.append(_join([subject, relation, obj]))
    return dict(record, triples=triples)


def _merge(record, others, rng, max_triples):
    for _ in range(5):
        other = rng.choice(others)
        if other is record or len(record["triples"]) + len(other["triples"]) > max_triples:
            continue
        if set(record["triples"]) & set(other["triples"]):
            continue
        references = [f"{rng.choice(record['references']).rstrip()} "
                      f"{rng.choice(other['references']).lstrip()}"]
        return dict(record, triples=record["triples"] + other["triples"], references=references)
    return record


def augment_records(records, config=None):
    """Return ``records`` plus augmented copies built only from ``records``.

    Pass the *training* records only. The originals are returned unchanged and
    first; augmented copies get ids ``<id>-aug<k>``.
    """
    cfg = {**DEFAULT_AUGMENTATION, **(config or {})}
    if not cfg["enabled"] or cfg["copies"] <= 0:
        return list(records)
    rng = random.Random(cfg["seed"])
    vocab = _Vocab(records)
    small = [r for r in records if len(r["triples"]) <= 3]
    augmented = []
    for copy_index in range(cfg["copies"]):
        for record in records:
            new = copy.deepcopy(record)
            if small and rng.random() < cfg["merge_prob"]:
                new = _merge(new, small, rng, cfg["max_triples"])
            if rng.random() < cfg["rename_prob"]:
                new = _rename(new, vocab, rng, cfg)
            if rng.random() < cfg["disambig_prob"]:
                new = _disambig(new, vocab, rng)
            if rng.random() < cfg["punct_prob"]:
                new = _punct(new, rng)
            if rng.random() < cfg["shuffle_prob"]:
                new["triples"] = rng.sample(new["triples"], len(new["triples"]))
            new["id"] = f"{record['id']}-aug{copy_index}"
            augmented.append(new)
    return list(records) + augmented


_CURLY = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", " ": " "})


def normalize_triples(triples):
    """Inference-time cleanup: straight quotes, single spaces, ``s | r | o`` form."""
    out = []
    for triple in triples:
        text = re.sub(r"\s+", " ", triple.translate(_CURLY)).strip()
        parts = [part.strip() for part in text.split("|")]
        out.append(" | ".join(parts) if len(parts) == 3 else text)
    return out


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

DEFAULT_PREPROCESS = {
    "enabled": False,
    "underscores_to_spaces": True,  # Leach_Choutura -> Leach Choutura (matches text form)
    "split_relations": True,        # birthPlace -> birth place
}


def preprocess_triples(triples, config=None):
    """Prompt-side formatting applied identically to training inputs and inference.

    Entities are shown in their text form so unseen names can be copied
    token-for-token, and camelCase relations become words so unseen relations
    (musicComposer, releaseDate) read as plain English. No data is added.
    """
    cfg = {**DEFAULT_PREPROCESS, **(config or {})}
    triples = normalize_triples(triples)
    if not cfg["enabled"]:
        return triples
    out = []
    for triple in triples:
        parts = _split(triple)
        if not parts:
            out.append(triple)
            continue
        subject, relation, obj = parts
        if cfg["underscores_to_spaces"]:
            subject = re.sub(r"\s+", " ", subject.replace("_", " ")).strip()
            obj = re.sub(r"\s+", " ", obj.replace("_", " ")).strip()
        if cfg["split_relations"]:
            relation = _CAMEL.sub(" ", relation).replace("_", " ").lower()
        out.append(_join([subject or parts[0], relation or parts[1], obj or parts[2]]))
    return out


def preprocess_records(records, config=None):
    """Return copies of records with ``preprocess_triples`` applied to the triples."""
    return [dict(record, triples=preprocess_triples(record["triples"], config)) for record in records]
