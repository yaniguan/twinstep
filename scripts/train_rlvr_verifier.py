"""Two-stage (SFT -> GRPO) LoRA verifier training on twinstep ``sft`` / ``rlvr`` exports (#48).

Stages (``--stage``):

- ``export``: write split-isolated ``sft_train`` / ``rlvr_{train,val,test,test_k2}`` JSONL.
- ``reference``: score stdlib reference policies (rule baseline and ``learned_stdlib``, each
  with the rule repair head) on ``rlvr_test`` with the same reward used by GRPO. CPU only.
- ``sft``: LoRA SFT on ``sft_train`` (needs ``transformers``, ``peft``, ``trl``, a GPU).
- ``grpo``: GRPO on ``rlvr_train`` with ``twinstep.posttrain.verifiable_reward``; checkpoints
  are selected by mean reward on ``rlvr_val``.
- ``eval``: generate on ``rlvr_test`` for every generation seed (base model zero-shot with
  ``--adapter none``), score with ``score_policy`` and apply ``trained_verifier_verdict``.

Only ``train``-split protocols reach training; BioProBench and LAB-Bench are never loaded.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from typing import Any
import warnings

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from twinstep.baseline import predict_record  # noqa: E402
from twinstep.learned_verifier import train_learned_verifier  # noqa: E402
from twinstep.posttrain import (  # noqa: E402
    VerifierPolicy,
    build_posttrain_data,
    score_policy,
    trained_verifier_verdict,
    verifiable_reward,
)
from twinstep.schema import load_protocol  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent / "rlvr_verifier_config.json"


def load_config(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def build_data(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    protocols = [load_protocol(p) for p in sorted((REPO_ROOT / "examples").glob("*.json"))]
    d = cfg["data"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_posttrain_data(
            protocols,
            train_seeds=d["train_seeds"],
            train_n_twins=d["train_n_twins"],
            val_seeds=d["val_seeds"],
            test_seed=d["test_seed"],
            test_n_twins=d["test_n_twins"],
        )


def stage_export(cfg: dict[str, Any], out_dir: Path) -> dict[str, int]:
    data = build_data(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name, recs in data.items():
        lines = [json.dumps(r) for r in recs]
        (out_dir / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts[name] = len(recs)
    return counts


def stage_reference(cfg: dict[str, Any]) -> dict[str, Any]:
    data = build_data(cfg)
    train_raw = [
        {
            **r["ground_truth"],
            "id": r["id"],
            "protocol_id": r["protocol_id"],
            "corrupted_steps": r["corrupted_steps"],
            "task": r["task"],
        }
        for r in data["rlvr_train"]
    ]
    learned = train_learned_verifier(train_raw, backend="stdlib", seed=0)
    penalty = float(cfg["grpo"]["clean_false_positive_penalty"])
    out: dict[str, Any] = {
        "split_sizes": {k: len(v) for k, v in data.items()},
        "reward": "label + step_index + dependency-equivalent repaired_steps (max 3)",
        "policies": {},
    }
    for name, fn in (
        ("rule_baseline_rule_repair", predict_record),
        ("learned_stdlib_rule_repair", learned.predict_record),
    ):
        out["policies"][name] = {
            "rlvr_val": score_policy(
                VerifierPolicy(fn), data["rlvr_val"], clean_false_positive_penalty=penalty
            ),
            "rlvr_test": score_policy(
                VerifierPolicy(fn), data["rlvr_test"], clean_false_positive_penalty=penalty
            ),
        }
    return out


def _require(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - heavy optional deps
        raise SystemExit(
            f"stage requires {module!r}; install transformers, peft, trl, datasets and torch "
            "on a GPU node"
        ) from exc


def stage_sft(cfg: dict[str, Any], out_dir: Path) -> None:  # pragma: no cover - GPU path
    datasets = _require("datasets")
    peft = _require("peft")
    trl = _require("trl")
    data = build_data(cfg)
    ds = datasets.Dataset.from_list(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in data["sft_train"]]
    )
    lora = cfg["lora"]
    s = cfg["sft"]
    trainer = trl.SFTTrainer(
        model=cfg["base_model"],
        train_dataset=ds,
        peft_config=peft.LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
            task_type="CAUSAL_LM",
        ),
        args=trl.SFTConfig(
            output_dir=str(out_dir / "sft"),
            num_train_epochs=s["epochs"],
            learning_rate=s["learning_rate"],
            per_device_train_batch_size=s["batch_size"],
            gradient_accumulation_steps=s["grad_accum"],
            max_length=s["max_seq_len"],
            save_strategy="epoch",
            bf16=True,
        ),
    )
    trainer.train()
    trainer.save_model(str(out_dir / "sft" / "final"))


def make_grpo_reward(penalty: float) -> Any:
    """TRL-compatible reward: ``f(prompts, completions, ground_truth_json, **kw) -> list``."""

    def reward(
        prompts: list[Any], completions: list[Any], ground_truth_json: list[str], **_: Any
    ) -> list[float]:
        out: list[float] = []
        for comp, gt_json in zip(completions, ground_truth_json):
            text = comp if isinstance(comp, str) else str(comp[-1].get("content", ""))
            out.append(
                verifiable_reward(
                    json.loads(gt_json), text, clean_false_positive_penalty=penalty
                )["total"]
            )
        return out

    return reward


def stage_grpo(cfg: dict[str, Any], out_dir: Path) -> None:  # pragma: no cover - GPU path
    datasets = _require("datasets")
    peft = _require("peft")
    trl = _require("trl")
    data = build_data(cfg)
    ds = datasets.Dataset.from_list(
        [
            {"prompt": r["prompt"], "ground_truth_json": json.dumps(r["ground_truth"])}
            for r in data["rlvr_train"]
        ]
    )
    g = cfg["grpo"]
    model = peft.AutoPeftModelForCausalLM.from_pretrained(
        str(out_dir / "sft" / "final"), is_trainable=True
    )
    trainer = trl.GRPOTrainer(
        model=model,
        reward_funcs=[make_grpo_reward(float(g["clean_false_positive_penalty"]))],
        train_dataset=ds,
        args=trl.GRPOConfig(
            output_dir=str(out_dir / "grpo"),
            num_train_epochs=g["epochs"],
            learning_rate=g["learning_rate"],
            num_generations=g["num_generations"],
            max_completion_length=g["max_completion_length"],
            per_device_train_batch_size=g["batch_size"],
            beta=g["beta"],
            save_strategy="steps",
            save_steps=50,
            bf16=True,
        ),
    )
    trainer.train()
    best = select_checkpoint_by_val(cfg, sorted((out_dir / "grpo").glob("checkpoint-*")), data)
    (out_dir / "grpo" / "best_checkpoint.txt").write_text(str(best) + "\n", encoding="utf-8")


class HFGenerationPolicy:  # pragma: no cover - GPU path
    """``CompletionPolicy`` backed by a Hugging Face causal LM (optionally with LoRA)."""

    def __init__(self, base_model: str, adapter: str | None, seed: int, ecfg: dict[str, Any]):
        torch = _require("torch")
        transformers = _require("transformers")
        self._torch = torch
        self.tok = transformers.AutoTokenizer.from_pretrained(base_model)
        if adapter:
            peft = _require("peft")
            self.model = peft.AutoPeftModelForCausalLM.from_pretrained(adapter)
        else:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(base_model)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.seed = seed
        self.ecfg = ecfg

    def __call__(self, prompt: str, record: dict[str, Any]) -> str:
        self._torch.manual_seed(self.seed)
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(self.model.device)
        out = self.model.generate(
            ids,
            do_sample=True,
            temperature=self.ecfg["temperature"],
            max_new_tokens=self.ecfg["max_new_tokens"],
        )
        return str(self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True))


def select_checkpoint_by_val(
    cfg: dict[str, Any], checkpoints: list[Path], data: dict[str, list[dict[str, Any]]]
) -> Path | None:  # pragma: no cover - GPU path
    best: tuple[float, Path] | None = None
    for ckpt in checkpoints:
        pol = HFGenerationPolicy(cfg["base_model"], str(ckpt), 0, cfg["eval"])
        score = score_policy(pol, data["rlvr_val"])["mean_reward"]
        if best is None or score > best[0]:
            best = (score, ckpt)
    return best[1] if best else None


def stage_eval(cfg: dict[str, Any], adapter: str | None) -> dict[str, Any]:  # pragma: no cover
    data = build_data(cfg)
    per_seed = []
    for seed in cfg["eval"]["generation_seeds"]:
        pol = HFGenerationPolicy(cfg["base_model"], adapter, seed, cfg["eval"])
        per_seed.append(
            {
                "seed": seed,
                "rlvr_test": score_policy(pol, data["rlvr_test"]),
            }
        )
    return {
        "adapter": adapter,
        "per_seed": per_seed,
        "verdict": trained_verifier_verdict([s["rlvr_test"] for s in per_seed]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("export", "reference", "sft", "grpo", "eval"), required=True
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=None, help="output dir or JSON path")
    parser.add_argument("--adapter", default="none", help="LoRA adapter path or 'none'")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = REPO_ROOT / cfg["output_dir"]

    if args.stage == "export":
        counts = stage_export(cfg, args.output or out_dir / "data")
        print(json.dumps(counts, indent=2))
        return 0
    if args.stage == "reference":
        result = stage_reference(cfg)
        target = args.output or (
            REPO_ROOT / "benchmarks" / "results" / "rlvr_reference_policies.json"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for name, res in result["policies"].items():
            t = res["rlvr_test"]
            print(
                f"{name:28s} test ED {t['ed_correct']}/{t['ed_total']} "
                f"bal {t['balanced_accuracy']:.1%} step {t['step_index_correct']}/"
                f"{t['step_index_total']} repair {t['repair_equivalent']}/{t['repair_total']} "
                f"mean_reward {t['mean_reward']:.3f}"
            )
        return 0
    if args.stage == "sft":  # pragma: no cover
        stage_sft(cfg, out_dir)
        return 0
    if args.stage == "grpo":  # pragma: no cover
        stage_grpo(cfg, out_dir)
        return 0
    adapter = None if args.adapter == "none" else args.adapter  # pragma: no cover
    result = stage_eval(cfg, adapter)  # pragma: no cover
    target = args.output or out_dir / "eval.json"  # pragma: no cover
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")  # pragma: no cover
    print(json.dumps(result["verdict"], indent=2))  # pragma: no cover
    return 0  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
