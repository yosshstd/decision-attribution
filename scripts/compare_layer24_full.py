#!/usr/bin/env python3
"""Compare Layer 24 Shallow VJP against Full VJP with a manual lexical audit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from decision_attribution.paths import PROJECT_ROOT

GOLD_TERMS = {
    "ja_security_yes": [
        "データベース",
        "出し",
        "認証",
        "露",
        "ダウンロード",
        "外部",
        "大量",
        "ポジ",
    ],
    "ja_typo_no": ["誤", "字", "README", "修正", "影響", "開発", "環境"],
    "en_policy_yes": [
        "contractor",
        "copied",
        "approval",
        "database",
        "production",
        "laptop",
        "personal",
        "without",
    ],
    "ja_data_leak_choice": [
        "顧客",
        "情報",
        "メール",
        "外部",
        "届",
        "宛",
        "誤",
        "競",
        "送信",
    ],
    "en_service_outage_choice": [
        "rollback",
        "restored",
        "minutes",
        "service",
        "api",
        "returned",
        "errors",
    ],
    "ja_data_breach_urgent": [
        "不正",
        "DB",
        "アクセス",
        "万件",
        "可能性",
        "個人情報",
        "流出",
    ],
    "ja_typo_urgency_low": [
        "テスト",
        "村",
        "保",
        "文言",
        "保存",
        "ボタン",
        "画面",
    ],
    "ja_sarcasm_yes": [
        "つぶ",
        "ありがとう",
        "週末",
        "復旧",
        "作業",
        "全部",
        "DB",
        "消",
    ],
    "mixed_negation_no": [
        "until",
        "tokyo",
        "slack",
        "deploy",
        "approved",
        "proceed",
        "not",
        "completes",
        "review",
    ],
    "ja_long_incident_score": [
        "エラー",
        "成功率",
        "低下",
        "東京",
        "大阪",
        "認証",
        "タイムアウト",
        "設定変更",
        "ゼロ",
        "集中",
        "万件",
        "請求",
        "ロールバック",
        "復旧",
        "ステータス",
        "問い合わせ",
    ],
}

# Holistic reading of the visible top tokens. This intentionally differs from
# the automatic AUC where a high-scoring fragment is less readable to a human.
MANUAL_VERDICTS = {
    "ja_security_yes": "layer24",
    "ja_typo_no": "full",
    "en_policy_yes": "full",
    "ja_data_leak_choice": "full",
    "en_service_outage_choice": "full",
    "ja_data_breach_urgent": "layer24",
    "ja_typo_urgency_low": "layer24",
    "ja_sarcasm_yes": "tie",
    "mixed_negation_no": "full",
    "ja_long_incident_score": "full",
}


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + end - 1) / 2
        for position in range(index, end):
            result[order[position]] = rank
        index = end
    return result


def spearman(left: list[float], right: list[float], indices: list[int]) -> float:
    a = [left[index] for index in indices]
    b = [right[index] for index in indices]
    ra = ranks(a)
    rb = ranks(b)
    middle = (len(a) - 1) / 2
    numerator = sum(
        (x - middle) * (y - middle) for x, y in zip(ra, rb, strict=True)
    )
    denominator = math.sqrt(
        sum((x - middle) ** 2 for x in ra)
        * sum((y - middle) ** 2 for y in rb)
    )
    return numerator / denominator if denominator else 1.0


def is_meaningful(token: str) -> bool:
    return any(char.isalnum() for char in token) and bool(token.strip())


def is_relevant(token: str, terms: list[str]) -> bool:
    cleaned = token.strip().lower()
    return any(
        cleaned == term.lower()
        or (len(cleaned) >= 2 and cleaned in term.lower())
        or (len(term) >= 2 and term.lower() in cleaned)
        for term in terms
    )


def state_indices(case: dict[str, Any], meaningful_only: bool = False) -> list[int]:
    return [
        index
        for index, (token, segment) in enumerate(
            zip(case["tokens"], case["segments"], strict=True)
        )
        if segment == "state" and (not meaningful_only or is_meaningful(token))
    ]


def top_state_tokens(case: dict[str, Any], limit: int) -> list[str]:
    indices = state_indices(case, meaningful_only=True)
    ranked = sorted(
        indices,
        key=lambda index: case["importances"][index],
        reverse=True,
    )
    return [case["tokens"][index] for index in ranked[:limit]]


def semantic_auc(case: dict[str, Any], terms: list[str]) -> float:
    values = [
        (case["importances"][index], int(is_relevant(case["tokens"][index], terms)))
        for index in state_indices(case, meaningful_only=True)
    ]
    positives = sum(label for _, label in values)
    negatives = len(values) - positives
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for positive, positive_label in values:
        if not positive_label:
            continue
        for negative, negative_label in values:
            if negative_label:
                continue
            if positive > negative:
                wins += 1
            elif positive == negative:
                wins += 0.5
    return wins / (positives * negatives)


def load_cases(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {case["id"]: case for case in data["cases"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--layer24",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "text-cases-layer24.json",
    )
    parser.add_argument(
        "--full",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "text-cases-full-vjp.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "layer24-vs-full-analysis.json",
    )
    args = parser.parse_args()

    shallow = load_cases(args.layer24)
    full = load_cases(args.full)
    rows = []
    for case_id, terms in GOLD_TERMS.items():
        left = shallow[case_id]
        right = full[case_id]
        indices = state_indices(left)
        shallow_top5 = top_state_tokens(left, 5)
        full_top5 = top_state_tokens(right, 5)
        shallow_precision = sum(
            is_relevant(token, terms) for token in shallow_top5
        ) / 5
        full_precision = sum(is_relevant(token, terms) for token in full_top5) / 5
        shallow_auc = semantic_auc(left, terms)
        full_auc = semantic_auc(right, terms)
        verdict = MANUAL_VERDICTS[case_id]
        rows.append(
            {
                "id": case_id,
                "spearman_all": spearman(
                    left["importances"],
                    right["importances"],
                    list(range(len(left["tokens"]))),
                ),
                "spearman_state": spearman(
                    left["importances"],
                    right["importances"],
                    indices,
                ),
                "top5_overlap": len(set(shallow_top5) & set(full_top5)) / 5,
                "layer24_top5": shallow_top5,
                "full_top5": full_top5,
                "layer24_semantic_precision5": shallow_precision,
                "full_semantic_precision5": full_precision,
                "layer24_semantic_auc": shallow_auc,
                "full_semantic_auc": full_auc,
                "human_intuition_winner": verdict,
            }
        )

    report = {
        "method": (
            "Manual lexical audit. Relevant term sets were authored before "
            "comparing rankings; results are a small qualitative sample."
        ),
        "cases": rows,
        "mean_spearman_all": sum(row["spearman_all"] for row in rows) / len(rows),
        "mean_spearman_state": sum(row["spearman_state"] for row in rows) / len(rows),
        "mean_top5_overlap": sum(row["top5_overlap"] for row in rows) / len(rows),
        "mean_layer24_semantic_precision5": sum(
            row["layer24_semantic_precision5"] for row in rows
        )
        / len(rows),
        "mean_full_semantic_precision5": sum(
            row["full_semantic_precision5"] for row in rows
        )
        / len(rows),
        "mean_layer24_semantic_auc": sum(
            row["layer24_semantic_auc"] for row in rows
        )
        / len(rows),
        "mean_full_semantic_auc": sum(row["full_semantic_auc"] for row in rows)
        / len(rows),
        "winner_counts": {
            value: sum(row["human_intuition_winner"] == value for row in rows)
            for value in ("layer24", "full", "tie")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for row in rows:
        print(
            f"{row['id']}: winner={row['human_intuition_winner']} "
            f"auc={row['layer24_semantic_auc']:.3f}/"
            f"{row['full_semantic_auc']:.3f} "
            f"rho={row['spearman_state']:.3f}"
        )
    print(
        f"mean AUC: layer24={report['mean_layer24_semantic_auc']:.3f}, "
        f"full={report['mean_full_semantic_auc']:.3f}"
    )
    print(f"winners: {report['winner_counts']}")
    print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
