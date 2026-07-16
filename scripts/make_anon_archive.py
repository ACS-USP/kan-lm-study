#!/usr/bin/env python3
"""Build a double-blind-safe reproducibility archive for the KAN-LM study.

Pipeline:
  1. export tracked files at HEAD (no .git, no gitignored binaries/build cruft)
  2. drop author-identifying / publication-gated / paper-source content
  3. substitute residual identifiers with anonymized placeholders
  4. VERIFY no identifier survives -- refuse to zip if any does
  5. zip the result outside the repo

Run:  python3 scripts/make_anon_archive.py
Out:  <repo-parent>/kan-lm-anon-artifact.zip

This script is intentionally NOT tracked: it contains the real->placeholder
mapping and must never ship inside the archive. `git archive HEAD` (step 1)
excludes it automatically.
"""
import os
import shutil
import subprocess
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE_PARENT = "/tmp/kanlm-anon"
TOPDIR = "kan-lm-anon-artifact"           # neutral container name
STAGE = os.path.join(STAGE_PARENT, TOPDIR)
OUT = os.path.join(os.path.dirname(REPO), "kan-lm-anon-artifact.zip")

# Removed entirely: paper LaTeX (author block), prior-paper LaTeX, the
# publication-gated internal harness, and the author-named MIT license.
EXCLUDE = [
    "paper",                      # TMLR + legacy paper sources embed \author{...}
    "vendor/kan-guppylm/paper",   # prior-paper LaTeX (author block + acknowledgments)
    "vendor/nanokan",             # UNRESOLVED publication gate (manifest.json, README)
    "LICENSE",                    # MIT "Copyright (c) 2026 Felippe Alves" -> replaced
    "scripts/make_anon_archive.py",  # this script holds the real->placeholder map; never ship it
]

# Ordered most-specific-first; plain string replace (no regex needed).
# NOTE: the dataset DOI 10.57967/hf/8339 (arman-bd/guppylm-60k-generic) is
# THIRD-PARTY and must NOT be touched; only the authors' 9264 checkpoint DOI is.
SUBS = [
    ("ACS-USP/kan-lm-study-checkpoints", "ANON-ORG/checkpoints"),
    ("ACS-USP/kan-lm-study",             "ANON-ORG/repo"),
    ("ACS-USP/nanokan",                  "ANON-ORG/nanokan"),
    ("HCAI-USP/kanprey-lm",              "ANON-ORG/kanprey-lm"),
    ("HCAI-USP/kan-guppylm",             "ANON-ORG/kan-guppylm"),
    ("HCAI-USP",                         "ANON-ORG"),
    ("ACS-USP",                          "ANON-ORG"),
    ("10.57967/hf/9264",                 "ANON-DOI"),
    ("Alves, Felippe",                   "Anonymous, Author"),
    ("Felippe Alves",                    "Anonymous Author"),
    ("Renato Vicente",                   "Anonymous Author"),
    ("felippe.pereira@usp.br",           "anonymous@example.org"),
    ("rvicente@usp.br",                  "anonymous@example.org"),
    ("TELUS Digital Research Hub -- CIAAM", "Anonymous Institution"),
    ("TELUS Digital Research Hub",       "Anonymous Institution"),
    ("University of S\\~{a}o Paulo",      "Anonymous University"),
    ("University of São Paulo",      "Anonymous University"),
    ("CIAAM",                            "ANON"),
    ("/Users/felippealves/Documents/GitHub/kan-guppylm",  "${KANPREY_ROOT}"),
    ("/Users/felippealves/Documents/GitHub/babylm-eval",  "${BABYLM_EVAL_ROOT}"),
    ("/Users/felippealves/Documents/GitHub/kan-lm-study", "${REPO_ROOT}"),
    ("/Users/felippealves/Documents/GitHub/projectLM01",  "${WIKI_ROOT}"),
    ("/Users/felippealves",              "${HOME}"),
    ("felippealves",                     "anon"),   # catch-all username
]

SKIP_EXT = {".png", ".pdf", ".jpg", ".jpeg", ".gz", ".pt", ".bin",
            ".safetensors", ".zip", ".pyc"}

# Case-sensitive substrings; "Alves" (capital A) does NOT match "halves".
VERIFY = ["felippe", "Felippe", "Alves", "Renato", "Vicente", "ACS-USP",
          "HCAI-USP", "usp.br", "TELUS", "CIAAM", "São Paulo",
          "Sao Paulo", "10.57967/hf/9264", "/Users/"]

NOTICE = """ANONYMIZATION NOTICE -- reproducibility archive for double-blind review

This is an anonymized export of the project's code + provenance. To preserve
double-blind review the following were redacted or withheld:

  * Author names, emails, institution, GitHub/HuggingFace org names, and the
    checkpoint DOI were replaced with placeholders (ANON-ORG, ANON-DOI,
    "Anonymous Author", ${REPO_ROOT}, ...).
  * Paper LaTeX sources (paper/, vendor/kan-guppylm/paper/) were removed; the
    manuscript is provided through the submission system.
  * vendor/nanokan/ (the ClimbMix / GR-KAN scale-test harness) is WITHHELD
    pending the authors' confirmation that this internal repository contains
    no proprietary code and can be released publicly.
  * Model checkpoints (~21.7 GB) are not included; checkpoints/ holds the
    inventory + checksums. The de-anonymizing DOI/HF pointers were redacted.

Offline reproduction check (no checkpoints needed):
    cd vendor/kan-guppylm && uv sync          # or pip install per environment/
    cd ../../ && make smoke                    # regenerates figures/prune_compare.pdf

The released (non-anonymous) version is MIT-licensed.
"""


def is_text(path):
    return os.path.splitext(path)[1].lower() not in SKIP_EXT


def main():
    if os.path.exists(STAGE_PARENT):
        shutil.rmtree(STAGE_PARENT)
    os.makedirs(STAGE)

    # 1. export tracked files at HEAD
    tar = subprocess.run(["git", "-C", REPO, "archive", "HEAD"],
                         check=True, stdout=subprocess.PIPE).stdout
    subprocess.run(["tar", "-x", "-C", STAGE], input=tar, check=True)

    # 2. drop excluded content
    for rel in EXCLUDE:
        p = os.path.join(STAGE, rel)
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)

    # 3. substitute identifiers in text files
    changed = 0
    for root, _, files in os.walk(STAGE):
        for fn in files:
            p = os.path.join(root, fn)
            if not is_text(p):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    t = f.read()
            except (UnicodeDecodeError, IsADirectoryError):
                continue
            n = t
            for a, b in SUBS:
                n = n.replace(a, b)
            if n != t:
                with open(p, "w", encoding="utf-8") as f:
                    f.write(n)
                changed += 1

    # 4. anonymized LICENSE + notice
    with open(os.path.join(STAGE, "LICENSE"), "w", encoding="utf-8") as f:
        f.write("Anonymized reproducibility archive for a paper under double-blind\n"
                "review. Author, institution, repository, and DOI identifiers have\n"
                "been redacted. The released version is MIT-licensed.\n")
    with open(os.path.join(STAGE, "ANONYMIZATION_NOTICE.txt"), "w", encoding="utf-8") as f:
        f.write(NOTICE)

    # 5. verify -- refuse to zip if any identifier survives
    leaks = []
    n_text = n_bin = 0
    for root, _, files in os.walk(STAGE):
        for fn in files:
            p = os.path.join(root, fn)
            if not is_text(p):
                n_bin += 1
                continue
            n_text += 1
            try:
                with open(p, encoding="utf-8") as f:
                    lines = f.readlines()
            except (UnicodeDecodeError, IsADirectoryError):
                continue
            for i, line in enumerate(lines, 1):
                for pat in VERIFY:
                    if pat in line:
                        leaks.append((os.path.relpath(p, STAGE), i, pat, line.strip()[:100]))

    print(f"staged: {n_text} text + {n_bin} binary files; {changed} files scrubbed")
    if leaks:
        print(f"\nLEAK: {len(leaks)} residual identifier(s) -- NOT zipping:")
        for rel, i, pat, txt in leaks[:60]:
            print(f"  {rel}:{i} [{pat}]  {txt}")
        sys.exit(1)
    print("VERIFY OK: no residual identifiers in text files "
          f"(binaries not text-scanned: {n_bin}).")

    # 6. zip
    if os.path.exists(OUT):
        os.remove(OUT)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(STAGE):
            for fn in files:
                p = os.path.join(root, fn)
                z.write(p, os.path.relpath(p, STAGE_PARENT))
    print(f"\narchive: {OUT}  ({os.path.getsize(OUT) // 1024} KB)")


if __name__ == "__main__":
    main()
