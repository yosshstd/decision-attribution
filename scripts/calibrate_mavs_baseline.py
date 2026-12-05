#!/usr/bin/env python3
"""Build the one-sided token baseline used by Forward MAVS."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from decision_attribution.gguf_runtime import GGUFDeciderRuntime
from decision_attribution.paths import get_paths


def noul(instruction: str, false: str, true: str) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": instruction,
        "criteria": {"false": false, "true": true},
    }


def choice(instruction: str, criteria: list[str]) -> dict[str, Any]:
    return {"type": "choice", "instructions": instruction, "criteria": criteria}


def score(instruction: str, criteria: list[str]) -> dict[str, Any]:
    return {"type": "score", "instructions": instruction, "criteria": criteria}


CALIBRATION_CASES = (
    (
        "ja_weather",
        "今日はよく晴れています。午後に散歩へ行きました。",
        noul("外出に適した日ですか？", "いいえ", "はい"),
    ),
    (
        "ja_meeting",
        "会議は10時から始まります。\n資料を確認してください。",
        noul("会議の準備が必要ですか？", "いいえ", "はい"),
    ),
    (
        "ja_recipe",
        "材料をそろえ、鍋で弱火にして混ぜた。",
        score("調理の進み具合は？", ["低", "中", "高"]),
    ),
    (
        "ja_route",
        "駅から公園まで歩き、途中で交差点を右へ曲がった。",
        choice("目的地はどこですか？", ["駅", "公園", "空港"]),
    ),
    (
        "ja_email",
        "昨日、田中さんへメールを送りました。返事はまだ来ていません。",
        noul("返信待ちですか？", "いいえ", "はい"),
    ),
    (
        "ja_document",
        "文章を読み、誤りを二か所修正した。\n最後に保存した。",
        noul("文書編集の作業ですか？", "いいえ", "はい"),
    ),
    (
        "ja_purchase",
        "ノートを三冊とペンを二本購入した。合計は千円だった。",
        choice("購入した物は？", ["本", "文房具", "食品"]),
    ),
    (
        "ja_schedule",
        "次の予定は月曜日の午後です。場所は第二会議室です。",
        noul("予定日は月曜日ですか？", "いいえ", "はい"),
    ),
    (
        "ja_support",
        "利用者から問い合わせが届いたので、手順を案内した。",
        noul("回答が必要ですか？", "いいえ", "はい"),
    ),
    (
        "ja_multiline",
        "項目一：確認済み。\n項目二：保留。\n項目三：未着手。",
        score("全体の進み具合は？", ["低", "中", "高"]),
    ),
    (
        "en_weather",
        "Today is sunny. We took a walk after lunch.",
        noul("Is it suitable for outdoor activity?", "No", "Yes"),
    ),
    (
        "en_meeting",
        "The meeting starts at ten.\nPlease review the notes.",
        noul("Is preparation needed?", "No", "Yes"),
    ),
    (
        "en_recipe",
        "Add the ingredients and stir over low heat.",
        choice("What activity is this?", ["Cooking", "Driving", "Reading"]),
    ),
    (
        "en_route",
        "Walk from the station to the park, then turn right at the intersection.",
        choice("Where is the destination?", ["Station", "Park", "Airport"]),
    ),
    (
        "en_email",
        "I sent an email to Alex yesterday. There is no reply yet.",
        noul("Are we waiting for a response?", "No", "Yes"),
    ),
    (
        "en_document",
        "Read the text and correct two mistakes.\nSave the result.",
        noul("Is this document editing?", "No", "Yes"),
    ),
    (
        "en_purchase",
        "I bought three notebooks and two pens for ten dollars.",
        choice("What was purchased?", ["Stationery", "Food", "Clothing"]),
    ),
    (
        "en_schedule",
        "The next appointment is Monday afternoon in room two.",
        noul("Is the appointment on Monday?", "No", "Yes"),
    ),
    (
        "en_support",
        "A user sent a question, so I explained the procedure.",
        noul("Does the user need an answer?", "No", "Yes"),
    ),
    (
        "en_multiline",
        "Item one: complete.\nItem two: pending.\nItem three: not started.",
        score("How much is complete?", ["Low", "Medium", "High"]),
    ),
    (
        "ja_list",
        "りんご、みかん、バナナを買った。\n冷蔵庫に入れておいた。",
        choice("購入した分類は？", ["果物", "野菜", "飲料"]),
    ),
    (
        "en_list",
        "We bought apples, oranges, and bananas.\nThey are in the refrigerator.",
        choice("What category was purchased?", ["Furniture", "Fruit", "Fuel"]),
    ),
    (
        "ja_request",
        "新しい手順を共有し、担当者に確認を依頼した。",
        noul("確認作業がありますか？", "いいえ", "はい"),
    ),
    (
        "en_request",
        "Share the new procedure and ask the owner to review it.",
        noul("Is a review requested?", "No", "Yes"),
    ),
    (
        "ja_numbers",
        "部品は12個あり、うち3個を交換した。残りは9個です。",
        noul("交換は完了しましたか？", "いいえ", "はい"),
    ),
    (
        "en_numbers",
        "There are 12 parts. We replaced 3, leaving 9.",
        noul("Was every part replaced?", "No", "Yes"),
    ),
    (
        "ja_negation",
        "この操作は許可されていません。指示があるまで実行しないでください。",
        noul("今すぐ実行してよいですか？", "いいえ", "はい"),
    ),
    (
        "en_negation",
        "This operation is not approved. Do not proceed until instructed.",
        noul("Should we proceed now?", "No", "Yes"),
    ),
    (
        "ja_punct",
        "確認してください！本当に？「重要」：\n以上。",
        noul("注意が必要ですか？", "いいえ", "はい"),
    ),
    (
        "en_punct",
        'Please confirm! Really? "Important":\nDone.',
        noul("Does this require attention?", "No", "Yes"),
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--prior", type=float, default=5.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "src"
            / "decision_attribution"
            / "data"
            / "mavs_token_baseline.json"
        ),
    )
    args = parser.parse_args()

    paths = get_paths()
    runtime = GGUFDeciderRuntime(
        model=paths.model,
        tokenizer=paths.tokenizer,
        decision_config=paths.decision_config,
        executable=paths.native_binary,
        mmproj=paths.mmproj,
        max_length=args.max_length,
        n_gpu_layers=args.n_gpu_layers,
        grad_layer=None,
        forward_proxy=True,
        mavs_baseline_correction=False,
    )
    occurrences: dict[int, list[float]] = defaultdict(list)
    try:
        for case_id, state, question in CALIBRATION_CASES:
            result = runtime.explain(
                state=state,
                question=question,
                question_id=case_id,
            )
            state_scores = [
                importance
                for segment, importance in zip(
                    result.segments,
                    result.importances,
                    strict=True,
                )
                if segment == "state"
            ]
            mean = statistics.fmean(state_scores) or 1.0
            for token_id, segment, importance in zip(
                result.token_ids,
                result.segments,
                result.importances,
                strict=True,
            ):
                if segment == "state":
                    occurrences[token_id].append(importance / mean)
    finally:
        runtime.close()

    tokens = {
        str(token_id): {
            "count": len(values),
            "relative_mean": round(statistics.fmean(values), 8),
        }
        for token_id, values in sorted(occurrences.items())
    }
    payload = {
        "schema_version": 1,
        "method": "one_sided_state_relative_token_baseline",
        "correction_alpha": args.alpha,
        "prior_count": args.prior,
        "calibration": {
            "cases": len(CALIBRATION_CASES),
            "token_types": len(tokens),
            "corpus": (
                "generic Japanese/English Noul, Choice, Score, "
                "punctuation, and multiline prompts"
            ),
        },
        "definition": (
            "For each State token, divide MAVS by the mean State MAVS. "
            "Aggregate this relative score by token ID. At runtime, clamp "
            "the smoothed baseline to at least 1 so below-average tokens "
            "are never boosted. No token text, Unicode category, punctuation "
            "list, or stopword list is used."
        ),
        "tokens": tokens,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"saved {args.output} ({len(tokens)} token types)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
