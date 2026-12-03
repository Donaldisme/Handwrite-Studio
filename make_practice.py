#!/usr/bin/env python3
"""Build the practice sheets the writer copies out, and the key that goes with them.

Every line is printed in small grey type with an empty ruled line under it. The
writer copies the line in their own hand; because the sheets record what each
line says, labelling their ink afterwards is an alignment job, not a reading job
-- which is the difference between five minutes and an evening.

    python3 make_practice.py            # -> practice_sheets.pdf + practice_prompts.json

The content is chosen for coverage, not for meaning: every letter in both cases,
every digit, the operators and relations homework actually uses, and sentences
of the kind that get written under a worked answer.
"""
import json
import os

import fitz

HERE = os.path.dirname(os.path.abspath(__file__))
PT = 72.0 / 25.4
A4 = (595.276, 841.890)
MARGIN = 48.0
PROMPT_SIZE = 8.5
WRITE_H = 26.0                   # room left to write under each prompt
BLOCK = WRITE_H + 15.0           # prompt + writing line

SECTIONS = [
    ("Letters and numbers — write them the way you normally do", [
        "a b c d e f g h i j k l m",
        "n o p q r s t u v w x y z",
        "A B C D E F G H I J K L M",
        "N O P Q R S T U V W X Y Z",
        "0 1 2 3 4 5 6 7 8 9",
        "0 1 2 3 4 5 6 7 8 9",
        "the and for that with this from have been were",
        "one two three four five six seven eight nine ten",
    ]),
    ("Sentences", [
        "The quick brown fox jumps over the lazy dog.",
        "Pack my box with five dozen liquor jugs.",
        "Therefore the answer is 3.0 cm to two significant figures.",
        "The total uncertainty is small, so the result is reliable.",
        "Hence the required velocity is 7.75 m/s, correct to 3 s.f.",
        "Since the function is continuous at x = 2, both limits are equal.",
        "By the quotient rule, differentiate the top and the bottom.",
        "Note that the derivative gives the slope of the tangent line.",
        "We solve the equation by substitution and check the value.",
        "Assume the experiment was repeated five times with the same setup.",
        "The graph has a maximum at x = 2/3 and zero at x = 0.",
        "Multiply both sides by the conjugate and simplify.",
        "From first principles, take the limit as h approaches zero.",
        "The domain of f is every real number except zero.",
        "Substituting x = 1 gives y = 1, which satisfies the equation.",
        "Energy is conserved, so the kinetic energy equals the work done.",
        "Check the units: metres per second squared, as expected.",
        "Both answers agree, which suggests the method is correct.",
        "The value of b must be negative for the two parts to join.",
        "Round only at the end, otherwise the error builds up.",
        "Jack quickly explained why five dozen boxes must be weighed.",
        "This question asks for an equation, not just a number.",
    ]),
    ("Working, the way you write it in homework", [
        "2 + 3 = 5    7 - 4 = 3    6 x 8 = 48    9 / 3 = 3",
        "v = 24.8 / 3.2 = 7.75 m/s",
        "f(x) = 3x^2 + 5x - 7",
        "f'(x) = 6x + 5",
        "dy/dx = 2x + 1",
        "y - 8 = 3(x - 4),  so  y = 3x - 4",
        "(a + b)^2 = a^2 + 2ab + b^2",
        "A = pi r^2,   C = 2 pi r",
        "E = 1/2 m v^2 = 60.1 J",
        "1/2   3/4   5/8   2.5 x 10^3   1.6 x 10^-19",
        "x = 4,  y = 8,  m = 4,  b = -4",
        "R = 4.7 ohm,  I = 2.55 A,  P = 30.6 W",
    ]),
    ("Symbols — one of each, with a gap between them", [
        "= + - x / < > ( ) [ ] . , : ;",
        "sqrt(9 - x)    |x|    x^2    x_1",
        "alpha beta gamma delta theta lambda",
        "mu pi sigma phi omega Delta Sigma",
        "infinity  integral  sum  therefore  in",
    ]),
    ("Free writing — anything you like, in your usual hand", [
        "Write one line about what you did today.",
        "Write one line about anything at all.",
        "",
        "",
    ]),
]

# A second sheet, for training a model rather than collecting letterforms: the
# same letters and words seen several times in different company. One sample of a
# letter is a shape; six are a distribution, which is what a model can learn.
SECTIONS_2 = [
    ("Each letter, a few times over - write them joined as you normally would", [
        "and the for was his that with from have been were this",
        "much time made same both then them here over work well",
        "quick brown jump lazy fox vex zeal myth wharf buzz",
        "judge pixel quartz vodka nymph flock bright swing",
        "explain because before during without between",
        "always number simple double triple square cube",
    ]),
    ("Words you write in homework", [
        "answer result value total error method reason",
        "therefore hence because since thus finally",
        "velocity distance time speed mass force energy",
        "equation formula function graph curve slope line",
        "derivative integral limit domain range tangent",
        "uncertainty significant figures round estimate",
        "calculate substitute simplify differentiate solve",
        "constant variable gradient maximum minimum",
        "measure reading average sample repeated experiment",
        "assume given required shown below above",
    ]),
    ("Short sentences", [
        "The answer is 3.0 cm to two significant figures.",
        "Therefore the speed is 7.75 m/s at that moment.",
        "We differentiate both sides and solve for x.",
        "The graph has a maximum where the slope is zero.",
        "Since the limits are equal, the function is continuous.",
        "By the product rule, the derivative is 2x plus one.",
        "The reading was repeated five times and averaged.",
        "Hence the total energy of the system is conserved.",
        "Substituting gives a value close to the estimate.",
        "The uncertainty in the measurement is about two percent.",
        "This result agrees with the value given in the question.",
        "Note that the units must be metres per second squared.",
    ]),
    ("The alphabet again, in a different order", [
        "z y x w v u t s r q p o n m",
        "l k j i h g f e d c b a",
        "Z Y X W V U T S R Q P O N M",
        "L K J I H G F E D C B A",
        "9 8 7 6 5 4 3 2 1 0",
        "a e i o u  b d g p q  m n h r  s c z x  t l f k  v w y j",
    ]),
    ("Free writing - two or three lines about anything", [
        "", "", "",
    ]),
]

HOW_TO = [
    "How to use these sheets",
    "1. Open this PDF in your notes app on the iPad and write with the Apple Pencil.",
    "2. Copy each grey line onto the ruled line under it, in your normal handwriting.",
    "   Normal, not neat: this is meant to look like you, mistakes and all.",
    "3. Stay on the line and leave a small gap between characters where you can.",
    "4. Skip any line you do not want. An empty line is fine.",
    "5. Export as PDF (not as an image) and send the file back.",
]

HOW_TO_2 = [
    "Second set - this one is for training the model",
    "1. Same as before: copy each grey line onto the ruled line under it.",
    "2. Write joined up, at your normal speed. Speed matters more than neatness here:",
    "   the model learns the rhythm of the hand, not a drawing of it.",
    "3. Do not try to match the first set. Two sittings on different days is better",
    "   than one careful one - the model needs to see how much your hand varies.",
    "4. Skip any line you like. Export as PDF (not an image) and send it back.",
]


def build(sections=None, out_name: str = "practice_sheets", how_to=None):
    sections = sections or SECTIONS
    doc = fitz.open()
    prompts = {}
    n = 0
    page = None
    y = 0.0

    def new_page():
        nonlocal page, y
        page = doc.new_page(width=A4[0], height=A4[1])
        y = MARGIN
        page.insert_text((A4[0] - MARGIN - 90, A4[1] - 28), f"sheet {len(doc)}",
                         fontsize=7, color=(0.6, 0.6, 0.6))

    new_page()
    for i, line in enumerate(how_to or HOW_TO):
        page.insert_text((MARGIN, y + 10), line, fontsize=11 if i == 0 else 9,
                         fontname="hebo" if i == 0 else "helv",
                         color=(0.1, 0.1, 0.1))
        y += 16 if i == 0 else 13
    y += 10

    for title, lines in sections:
        if y + BLOCK * 3 > A4[1] - MARGIN:
            new_page()
        page.insert_text((MARGIN, y + 9), title, fontsize=9.5, fontname="hebo",
                         color=(0.25, 0.25, 0.3))
        y += 20
        for text in lines:
            if y + BLOCK > A4[1] - MARGIN:
                new_page()
            n += 1
            tag = f"L{n:02d}"
            page.insert_text((MARGIN - 26, y + 8), tag, fontsize=7,
                             color=(0.62, 0.62, 0.62))
            page.insert_text((MARGIN, y + 8), text, fontsize=PROMPT_SIZE,
                             color=(0.55, 0.55, 0.58))
            rule = y + WRITE_H
            shape = page.new_shape()
            shape.draw_line((MARGIN, rule), (A4[0] - MARGIN, rule))
            shape.finish(color=(0.78, 0.83, 0.9), width=0.6)
            shape.commit()
            prompts[tag] = {"text": text, "page": len(doc) - 1,
                            "rule_y": round(rule, 1), "x0": MARGIN,
                            "x1": A4[0] - MARGIN}
            y += BLOCK
        y += 8

    out_pdf = os.path.join(HERE, out_name + ".pdf")
    out_key = os.path.join(HERE, out_name.replace("sheets", "prompts") + ".json")
    doc.save(out_pdf)
    with open(out_key, "w", encoding="utf-8") as f:
        json.dump(prompts, f, indent=1, ensure_ascii=False)
    print(f"{out_pdf}: {len(doc)} pages, {n} lines to copy")
    print(f"{out_key}: the key for labelling what comes back")


if __name__ == "__main__":
    import sys
    if "--set2" in sys.argv:
        build(SECTIONS_2, "practice_sheets_2", HOW_TO_2)
    else:
        build()
