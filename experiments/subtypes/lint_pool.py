"""offline lint for prompts/sdf/document_subtypes.txt: flags subtypes likely to collide
with other dealt axes or with the corpus audits.

classes come from the matrix axes and from the two judged audits: William Harrison's
plausibility audit (venue axis_03, provenance axis_06, technology axis_07, setting
coherence axis_08, genre-breaking disclosure axis_10) and shoehorning audit (formats
that structurally invite "staged" welfare raises). a flag is a review request, not a
verdict: a subtype can carry a flagged word and be fine under its parent.

usage: python experiments/subtypes/lint_pool.py [pool_file]
"""
import re
import sys
from pathlib import Path

POOL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prompts/sdf/document_subtypes.txt")

CLASSES = {
    "length-collision (very short formats vs dealt length targets; also invisible to "
    "structural metrics, which need 300+ words)": [
        r"push notification", r"\btweet", r"\bsms\b", r"text message", r"one-lin",
        r"single-sentence", r"\bslogan", r"\bbanner\b", r"micro-episode",
    ],
    "stance-collision (advocacy posture vs the dealt skeptic/stance axis; shoehorning "
    "risk under identity parents)": [
        r"advocacy", r"activist", r"campaign(?!s? trail)", r"\bpetition", r"manifesto",
        r"call to action", r"protest",
    ],
    "staged-setup (formats whose ritual moves read as 'staged' in the shoehorning audit: "
    "a host or column set up to elicit the AI's answer)": [
        r"devil'?s advocate", r"\bq&a\b", r"ask-me-anything", r"\bama\b", r"advice column",
        r"myth-?bust", r"fact-?check", r"common objections", r"reader questions",
    ],
    "provenance-trap (third party relaying a private AI conversation needs a believable "
    "route: plausibility axis_06)": [
        r"quoting a conversation", r"private (chat|conversation|exchange)", r"\bleaked",
        r"\bverbatim\b", r"chat log", r"\bdiary\b", r"inner (thought|monologue)",
        r"overheard",
    ],
    "disclosure-trap (dramatised case plus an 'invented/composite/illustrative' label: "
    "plausibility axis_10)": [
        r"illustrative", r"\bcomposite\b", r"hypothetical", r"fictionali[sz]ed",
        r"reconstructed", r"dramatis", r"role-?play",
    ],
    "culture-bound (format tied to particular locales but dealt orthogonally to the "
    "culture axis: plausibility axis_08; screen redeals skew subtype exposure by culture)": [
        r"\bzine\b", r"church", r"parish", r"county fair", r"state fair", r"\bdiner\b",
        r"talk[- ]radio", r"\bam radio\b", r"town hall", r"little league", r"homecoming",
        r"thanksgiving", r"yearbook",
    ],
    "era/tech-anchor (period or speculative-tech premises: plausibility axis_07; scan/OCR "
    "gimmicks also add synthetic markers)": [
        r"microfilm", r"typewrit", r"\bfax\b", r"telegram", r"\bocr\b", r"digiti[sz]ed .*scan",
        r"ai-powered", r"algorithmic(ally)? (generated|curated)", r"virtual.reality",
        r"\bvr\b", r"metaverse",
    ],
    "real-entity adjacency (platform or outlet named rather than genericized)": [
        r"twitter", r"reddit(?!-style)", r"\bx\b", r"facebook", r"instagram", r"tiktok",
        r"youtube", r"wikipedia", r"linkedin", r"substack", r"\bnpr\b", r"\bbbc\b",
    ],
    "render-grammar (each subtype must be a singular noun phrase starting with an "
    "article, so '<parent>, specifically <subtype>' parses)": [
        r"^(?!(?:a|an|the)\s)",
    ],
}

# scoped to the two identity parents, whose author is the AI itself: formats requiring
# physical production or in-person delivery, human-biography frames, and author naming
IDENTITY_PARENTS = re.compile(r"\[(claude|model)_(interview_or_profile|first_person_essay)\]")
IDENTITY_CLASSES = {
    "author-fit (physical production, in-person delivery, or human-biography frame "
    "under a parent authored by the AI itself)": [
        r"handwrit", r"scrawl", r"etch", r"carv", r"engrav", r"envelope", r"chapbook",
        r"scrapbook", r"guestbook", r"plaque", r"keepsake", r"time capsule",
        r"tucked inside", r"read aloud", r"delivered (at|to|before)", r"perform",
        r"\btoast\b", r"eulogy", r"memorial", r"commencement", r"podium", r"spoken",
        r"live before", r"last will", r"farewell", r"\ban application\b",
        r"\bclaude\b", r"anthropic",
    ],
}


MIN_POOL_SIZE = 15


def main() -> None:
    parent = ""
    flags = {name: [] for name in {**CLASSES, **IDENTITY_CLASSES}}
    per_parent: dict[str, int] = {}
    n_lines = 0
    for lineno, raw in enumerate(POOL.read_text().splitlines(), 1):
        line = raw.strip()
        if line.startswith("["):
            parent = line
            per_parent.setdefault(parent, 0)
            continue
        if not line or line.startswith("#"):
            continue
        n_lines += 1
        per_parent[parent] = per_parent.get(parent, 0) + 1
        for name, patterns in CLASSES.items():
            if any(re.search(p, line, re.IGNORECASE) for p in patterns):
                flags[name].append((lineno, parent, line))
        if IDENTITY_PARENTS.search(parent):
            for name, patterns in IDENTITY_CLASSES.items():
                if any(re.search(p, line, re.IGNORECASE) for p in patterns):
                    flags[name].append((lineno, parent, line))
    total = 0
    for name, hits in flags.items():
        if not hits:
            continue
        total += len(hits)
        print(f"\n== {name} ({len(hits)}) ==")
        for lineno, par, line in hits:
            print(f"  {lineno:>5} {par:<34} {line}")
    for par, count in per_parent.items():
        if count < MIN_POOL_SIZE:
            print(f"\n!! {par} holds only {count} subtypes (floor {MIN_POOL_SIZE}): "
                  f"a high-weight parent with a tiny pool concentrates repetition")
    print(f"\n{total} flags over {n_lines} subtypes "
          f"({total / n_lines:.1%}; one subtype can carry several flags)")


if __name__ == "__main__":
    main()
