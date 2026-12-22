"""Ask the match from the command line.

    python scripts/run.py clip.mp4 out/board.mp4          # also writes out/board_index.json
    python scripts/ask.py out/board_index.json "When did Green's press break?" --video out/board.mp4

Prints the answer and the moments it used. With --video, also cuts a short
clip and a still of the first moment into --out-dir. Uses Claude when
credentials are set (`ant auth login` or ANTHROPIC_API_KEY), rules otherwise.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pitchsight.ask import ask, cut_moment, still_at  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", help="*_index.json written by scripts/run.py")
    ap.add_argument("questions", nargs="+")
    ap.add_argument("--video", default=None, help="rendered board (or the input clip) to cut moments from")
    ap.add_argument("--out-dir", default="moments")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    index = json.load(open(a.index))
    for i, q in enumerate(a.questions):
        r = ask(q, index, use_llm=not a.no_llm, log=lambda m: print(m, file=sys.stderr))
        print(f"Q: {q}\nA: {r['answer']}  [{r['source']}]")
        for m in r["moments"]:
            print(f"   {m['t']:5.1f} s  {m['label']}")
        if a.video and r["moments"]:
            os.makedirs(a.out_dir, exist_ok=True)
            t = r["moments"][0]["t"]
            clip = cut_moment(a.video, t, os.path.join(a.out_dir, f"q{i + 1}_{t:.1f}s.mp4"))
            still = still_at(a.video, t, os.path.join(a.out_dir, f"q{i + 1}_{t:.1f}s.jpg"))
            print(f"   moment: {clip}, {still}")
        print()


if __name__ == "__main__":
    main()
