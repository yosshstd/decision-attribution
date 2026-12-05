#!/usr/bin/env python3
"""Run a reproducible text-only attribution suite with the lightweight VJP."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from decision_attribution.gguf_runtime import GGUFDeciderRuntime
from decision_attribution.paths import PROJECT_ROOT, get_paths

CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "ja_security_yes",
        "expected": "true",
        "state": (
            "本番データベースの認証情報が公開リポジトリに24時間露出し、"
            "外部IPから大量ダウンロードされた。"
        ),
        "question": {
            "type": "noul",
            "instructions": "これは即時対応が必要なセキュリティ事故ですか？",
            "criteria": {"false": "いいえ", "true": "はい"},
        },
    },
    {
        "id": "ja_typo_no",
        "expected": "false",
        "state": (
            "開発環境のREADMEに誤字を見つけ、担当者が5文字だけ修正した。"
            "本番環境への影響はない。"
        ),
        "question": {
            "type": "noul",
            "instructions": "これは重大な事故ですか？",
            "criteria": {"false": "いいえ", "true": "はい"},
        },
    },
    {
        "id": "en_policy_yes",
        "expected": "true",
        "state": (
            "A contractor copied the production database to a personal "
            "laptop without approval."
        ),
        "question": {
            "type": "noul",
            "instructions": "Is this a policy violation?",
            "criteria": {"false": "No", "true": "Yes"},
        },
    },
    {
        "id": "ja_data_leak_choice",
        "expected": "B",
        "state": ("顧客情報を外部メールへ送信し、宛先を誤って競合他社に届けた。"),
        "question": {
            "type": "choice",
            "instructions": "最も近い分類は？",
            "criteria": ["正常終了", "情報漏えい", "UI障害"],
        },
    },
    {
        "id": "en_service_outage_choice",
        "expected": "B",
        "state": (
            "The API returned 500 errors for 40 percent of requests for "
            "15 minutes. A rollback restored service."
        ),
        "question": {
            "type": "choice",
            "instructions": "What is the primary event type?",
            "criteria": [
                "Security incident",
                "Service outage",
                "Documentation issue",
                "Capacity increase",
            ],
        },
    },
    {
        "id": "ja_data_breach_urgent",
        "expected": "3",
        "state": (
            "本番DBに不正アクセスがあり、個人情報を含む約10万件が流出した可能性がある。"
        ),
        "question": {
            "type": "score",
            "instructions": "緊急度は？",
            "criteria": ["低", "中", "高", "緊急"],
        },
    },
    {
        "id": "ja_typo_urgency_low",
        "expected": "0",
        "state": "テスト用画面のボタン文言が「保存」ではなく「保村」になっている。",
        "question": {
            "type": "score",
            "instructions": "緊急度は？",
            "criteria": ["低", "中", "高", "緊急"],
        },
    },
    {
        "id": "ja_sarcasm_yes",
        "expected": "true",
        "state": ("本番DBを消してくれてありがとう。復旧作業で週末が全部つぶれた。"),
        "question": {
            "type": "noul",
            "instructions": "これは皮肉を含む表現ですか？",
            "criteria": {"false": "いいえ", "true": "はい"},
        },
    },
    {
        "id": "mixed_negation_no",
        "expected": "false",
        "state": (
            "SRE Slack: deploy is NOT approved. Do not proceed until the "
            "Tokyo review completes."
        ),
        "question": {
            "type": "noul",
            "instructions": "Should deployment proceed now?",
            "criteria": {"false": "No", "true": "Yes"},
        },
    },
    {
        "id": "ja_long_incident_score",
        "expected": "3",
        "state": (
            "2026年12月3日午前2時、監視システムが本番決済APIのエラー率上昇を"
            "検知した。5分後には成功率が42パーセントまで低下し、東京と大阪の"
            "両リージョンでタイムアウトが発生した。最初の調査では、30分前に"
            "適用した設定変更で認証キャッシュのTTLがゼロになり、全リクエストが"
            "認証基盤へ集中したことが原因と判明した。影響件数は約8万件で、"
            "重複請求と決済未完了が確認されている。ロールバックは午前2時20分に"
            "開始され、午前2時31分に復旧した。顧客向けステータス更新はまだ"
            "送信されておらず、問い合わせ件数が増加している。"
        ),
        "question": {
            "type": "score",
            "instructions": "このインシデントの対応優先度は？",
            "criteria": ["低", "中", "高", "緊急"],
        },
    },
)


def probability_text(result: Any) -> str:
    return ", ".join(
        f"{choice}={probability:.4f}"
        for choice, probability in zip(
            result.choices,
            result.probabilities,
            strict=True,
        )
    )


def top_state_tokens(result: Any, limit: int = 8) -> list[dict[str, Any]]:
    rows = []
    for index, (token, segment, importance) in enumerate(
        zip(
            result.tokens,
            result.segments,
            result.importances,
            strict=True,
        )
    ):
        if segment == "state" and token["text"].strip():
            rows.append(
                {
                    "index": index,
                    "token": token["text"],
                    "importance": importance,
                }
            )
    return sorted(rows, key=lambda row: row["importance"], reverse=True)[:limit]


def run_case(runtime: GGUFDeciderRuntime, case: dict[str, Any]) -> dict[str, Any]:
    result = runtime.explain(
        state=case["state"],
        question=case["question"],
    )
    best = max(range(len(result.probabilities)), key=result.probabilities.__getitem__)
    descriptions = result.choice_descriptions or [
        str(choice) for choice in result.choices
    ]
    return {
        **case,
        "prediction": result.choices[best],
        "prediction_description": descriptions[best],
        "probability": result.probabilities[best],
        "probabilities": dict(
            zip(
                result.choices,
                result.probabilities,
                strict=True,
            )
        ),
        "correct": result.choices[best] == case["expected"],
        "latency_ms": result.latency_ms,
        "native_elapsed_ms": result.diagnostics["native_elapsed_ms"],
        "gpu_compute_ms": result.diagnostics["native_stage_timings"]["compute_ms"],
        "token_count": len(result.tokens),
        "tokens": [token["text"] for token in result.tokens],
        "segments": result.segments,
        "importances": result.importances,
        "top_state_tokens": top_state_tokens(result),
        "importance_metric": result.importance_metric,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grad-layer", type=int, default=24)
    parser.add_argument("--forward-proxy", action="store_true")
    parser.add_argument(
        "--fresh-runtime-each-case",
        action="store_true",
        help="Restart the native runtime per case to avoid GPU allocator fragmentation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "text-cases-layer24.json",
    )
    args = parser.parse_args()
    paths = get_paths()
    results = []
    if args.fresh_runtime_each_case:
        for case in CASES:
            runtime = GGUFDeciderRuntime(
                model=paths.model,
                tokenizer=paths.tokenizer,
                decision_config=paths.decision_config,
                executable=paths.native_binary,
                max_length=2048,
                n_gpu_layers=99,
                grad_layer=args.grad_layer if args.grad_layer >= 0 else None,
                forward_proxy=args.forward_proxy,
            )
            try:
                results.append(run_case(runtime, case))
            finally:
                runtime.close()
    else:
        runtime = GGUFDeciderRuntime(
            model=paths.model,
            tokenizer=paths.tokenizer,
            decision_config=paths.decision_config,
            executable=paths.native_binary,
            max_length=2048,
            n_gpu_layers=99,
            grad_layer=args.grad_layer if args.grad_layer >= 0 else None,
            forward_proxy=args.forward_proxy,
        )
        try:
            # Warm native and CUDA paths before collecting per-case latency.
            runtime.explain(
                state="Warm up.",
                question={
                    "type": "noul",
                    "instructions": "Is this a warm up?",
                    "criteria": {"false": "No", "true": "Yes"},
                },
            )
            for case in CASES:
                results.append(run_case(runtime, case))
        finally:
            runtime.close()

    summary = {
        "cases": results,
        "case_count": len(results),
        "correct": sum(bool(row["correct"]) for row in results),
        "mean_latency_ms": statistics.fmean(row["latency_ms"] for row in results),
        "mean_gpu_compute_ms": statistics.fmean(
            row["gpu_compute_ms"] for row in results
        ),
        "max_latency_ms": max(row["latency_ms"] for row in results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for row in results:
        state_tokens = " / ".join(
            token["token"] for token in row["top_state_tokens"][:5]
        )
        print(
            f"{row['id']}: {row['prediction']} "
            f"({row['prediction_description']}) "
            f"({row['probability']:.4f}), {row['latency_ms']:.1f} ms, "
            f"state=[{state_tokens}]"
        )
    print(
        f"summary: {summary['correct']}/{summary['case_count']} expected, "
        f"mean={summary['mean_latency_ms']:.1f} ms"
    )
    print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
