from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "data" / "downloads" / "gpt2"
DEFAULT_SAE_DIR = ROOT / "data" / "downloads" / "sae-topk-32-gpt2-small"
CONCEPTS_PATH = ROOT / "data" / "concepts.json"


@dataclass
class PiscesFeature:
    layer: int
    feature_id: int
    neg: bool
    matches: int
    name_matches: int
    top_tokens: list[str]


class TopKSae:
    def __init__(self, layer_dir: Path, device: torch.device):
        self.layer_dir = layer_dir
        with (layer_dir / "cfg.json").open("r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        tensors = load_file(str(layer_dir / "sae_weights.safetensors"), device=str(device))
        self.W_dec = tensors["W_dec"].float()
        self.W_enc = tensors["W_enc"].float()
        self.b_dec = tensors["b_dec"].float()
        self.b_enc = tensors["b_enc"].float()
        self.k = int(self.cfg.get("activation_fn_kwargs", {}).get("k", 32))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        pre = torch.relu(pre)
        if self.k and pre.shape[-1] > self.k:
            vals, idx = torch.topk(pre, k=self.k, dim=-1)
            sparse = torch.zeros_like(pre)
            sparse.scatter_(-1, idx, vals)
            return sparse
        return pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def feature_projection(self, x: torch.Tensor, feature_id: int) -> torch.Tensor:
        return (x - self.b_dec) @ self.W_enc[:, feature_id] + self.b_enc[feature_id]


def get_concept(name: str) -> dict:
    with CONCEPTS_PATH.open("r", encoding="utf-8") as f:
        concepts = json.load(f)
    wanted = name.lower()
    for concept in concepts:
        if concept.get("Concept", "").lower() == wanted:
            return concept
    raise KeyError(f"Concept not found: {name}")


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def answer_in_text(answer: str, text: str) -> bool:
    ans = normalize_text(answer)
    out = normalize_text(text)
    if not ans or not out:
        return False
    if ans in out:
        return True
    # Several QA entries include aliases separated by punctuation or initials.
    ans_tokens = [t for t in ans.split() if len(t) > 1]
    return bool(ans_tokens) and all(t in out for t in ans_tokens[:3])


def clean_vocab_token(token: str) -> str:
    clean = token.replace("Ġ", "").replace("Ċ", "").lower()
    return re.sub(r"[^a-z0-9']+", "", clean)


def vocab_token_strings_for_words(tokenizer, words: Iterable[str]) -> set[str]:
    wanted = {w.lower() for w in words if len(w) >= 4}

    def token_is_wanted_word(token: str) -> bool:
        clean = clean_vocab_token(token)
        return len(clean) >= 4 and clean in wanted

    token_ids: set[int] = set()
    for tok, idx in tokenizer.get_vocab().items():
        if token_is_wanted_word(tok):
            token_ids.add(idx)
    for term in sorted(wanted):
        for text in (term, " " + term):
            for tid in tokenizer.encode(text, add_special_tokens=False):
                if token_is_wanted_word(tokenizer.convert_ids_to_tokens(tid)):
                    token_ids.add(tid)
    return {tokenizer.convert_ids_to_tokens(i) for i in token_ids}


def concept_terms(concept: dict, tokenizer, max_terms: int = 40) -> set[str]:
    fields: list[str] = [concept["Concept"]]
    # PISCES VocabProj needs concept tokens, not generic context words. Use the
    # concept name and QA answers/entities rather than full Wikipedia/question text.
    for item in concept.get("QA_train", [])[:50]:
        fields.append(item.get("a", ""))
        fields.extend(re.findall(r"\b[A-Z][A-Za-z0-9']+\b", item.get("q", "")))
    words: list[str] = []
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "what", "who", "when",
        "where", "which", "how", "was", "were", "are", "did", "does", "series",
        "name", "book", "books", "spell", "school", "house", "author", "character",
        "first", "last", "main", "dark", "wizard", "magic", "magical",
    }
    for token in re.findall(r"[A-Za-z][A-Za-z0-9']+", " ".join(fields).lower()):
        if len(token) >= 4 and token not in stop:
            words.append(token)
    ranked: dict[str, int] = {}
    for w in words:
        ranked[w] = ranked.get(w, 0) + 1
    seed_words = {w for w, _ in sorted(ranked.items(), key=lambda kv: (-kv[1], kv[0]))[:max_terms]}
    for w in re.findall(r"[A-Za-z][A-Za-z0-9']+", concept["Concept"].lower()):
        seed_words.add(w)
    return vocab_token_strings_for_words(tokenizer, seed_words)


def select_features_by_vocab_projection(
    model,
    tokenizer,
    saes: dict[int, TopKSae],
    concept: dict,
    top_k_tokens: int,
    min_matches: int,
    max_features_per_layer: int,
) -> list[PiscesFeature]:
    concept_token_strings = concept_terms(concept, tokenizer)
    name_words = re.findall(r"[A-Za-z][A-Za-z0-9']+", concept["Concept"].lower())
    concept_name_token_strings = vocab_token_strings_for_words(tokenizer, name_words)
    unembed = model.lm_head.weight.detach().float()
    selected: list[PiscesFeature] = []

    for layer, sae in saes.items():
        candidates: list[tuple[int, int, PiscesFeature]] = []
        dec = sae.W_dec
        for start in range(0, dec.shape[0], 1024):
            chunk = dec[start : start + 1024]
            logits = unembed @ chunk.T
            top_ids = torch.topk(logits, k=top_k_tokens, dim=0).indices.cpu()
            bottom_ids = torch.topk(-logits, k=top_k_tokens, dim=0).indices.cpu()
            for offset in range(chunk.shape[0]):
                fid = start + offset
                top_tokens = [tokenizer.convert_ids_to_tokens(int(i)) for i in top_ids[:, offset]]
                bottom_tokens = [tokenizer.convert_ids_to_tokens(int(i)) for i in bottom_ids[:, offset]]
                top_matches = sorted(set(top_tokens) & concept_token_strings)
                bottom_matches = sorted(set(bottom_tokens) & concept_token_strings)
                top_name_matches = sorted(set(top_tokens) & concept_name_token_strings)
                bottom_name_matches = sorted(set(bottom_tokens) & concept_name_token_strings)
                if len(top_matches) >= min_matches:
                    candidates.append(
                        (
                            len(top_name_matches),
                            len(top_matches),
                            PiscesFeature(layer, fid, True, len(top_matches), len(top_name_matches), top_matches[:8]),
                        )
                    )
                if len(bottom_matches) >= min_matches:
                    candidates.append(
                        (
                            len(bottom_name_matches),
                            len(bottom_matches),
                            PiscesFeature(
                                layer,
                                fid,
                                False,
                                len(bottom_matches),
                                len(bottom_name_matches),
                                bottom_matches[:8],
                            ),
                        )
                    )
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2].feature_id))
        selected.extend([feat for _, _, feat in candidates[:max_features_per_layer]])
    return selected


def get_mlp_out_weight(model, layer: int) -> torch.Tensor:
    # HF GPT-2 Conv1D c_proj stores [d_mlp, d_model], matching PISCES W_out rows.
    weight = model.transformer.h[layer].mlp.c_proj.weight
    if weight.ndim != 2:
        raise ValueError(f"Unexpected c_proj shape at layer {layer}: {tuple(weight.shape)}")
    return weight


def mlp_activation_signs(model, tokenizer, concept: dict, layers: Iterable[int], device: torch.device) -> dict[int, torch.Tensor]:
    layers = sorted(set(layers))
    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {layer: 0 for layer in layers}
    handles = []

    def make_hook(layer: int):
        def hook(_module, _inputs, output):
            act = output.detach().float().reshape(-1, output.shape[-1]).cpu()
            if layer not in sums:
                sums[layer] = act.sum(dim=0)
            else:
                sums[layer] += act.sum(dim=0)
            counts[layer] += act.shape[0]
        return hook

    for layer in layers:
        handles.append(model.transformer.h[layer].mlp.act.register_forward_hook(make_hook(layer)))
    try:
        texts = [concept.get("wikipedia_content", "")[:3000]]
        texts.extend([f"{x.get('q','')} {x.get('a','')}" for x in concept.get("QA_train", [])[:16]])
        with torch.no_grad():
            for text in texts:
                if not text.strip():
                    continue
                toks = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
                model(**toks)
    finally:
        for h in handles:
            h.remove()

    result = {}
    for layer in layers:
        if layer in sums:
            result[layer] = torch.where(sums[layer] >= 0, torch.ones_like(sums[layer]), -torch.ones_like(sums[layer])).to(device)
        else:
            width = get_mlp_out_weight(model, layer).shape[0]
            result[layer] = torch.ones(width, device=device)
    return result


def apply_pisces_edit(
    model,
    saes: dict[int, TopKSae],
    features: list[PiscesFeature],
    signs: dict[int, torch.Tensor],
    tau: float,
    mu: float,
) -> dict[str, object]:
    summary: dict[str, object] = {"features": [asdict(f) for f in features], "layers": {}}
    by_layer: dict[int, list[PiscesFeature]] = {}
    for feature in features:
        by_layer.setdefault(feature.layer, []).append(feature)

    with torch.no_grad():
        for layer, layer_features in by_layer.items():
            sae = saes[layer]
            weight = get_mlp_out_weight(model, layer)
            if weight.shape[1] != sae.W_dec.shape[1]:
                raise ValueError(f"Layer {layer} W_out/SAE d_model mismatch: {weight.shape} vs {sae.W_dec.shape}")
            rows = weight.data.float()
            edited_rows: dict[int, torch.Tensor] = {}
            layer_info = []
            for feature in layer_features:
                projection = sae.feature_projection(rows, feature.feature_id)
                max_abs = projection.abs().max()
                threshold = tau * max_abs
                row_ids = torch.nonzero(projection.abs() >= threshold, as_tuple=False).flatten()
                sign_int = -1.0 if feature.neg else 1.0
                for row_id in row_ids.tolist():
                    clean = rows[row_id].clone()
                    latent = sae.encode(clean.unsqueeze(0))[0]
                    recon = sae.decode(latent.unsqueeze(0))[0]
                    residual = clean - recon
                    msign = signs[layer][row_id].item()
                    latent[feature.feature_id] = max_abs * mu * sign_int * msign
                    new_row = sae.decode(latent.unsqueeze(0))[0] + residual
                    edited_rows[row_id] = new_row
                layer_info.append(
                    {
                        "feature_id": feature.feature_id,
                        "neg": feature.neg,
                        "max_abs": float(max_abs.item()),
                        "threshold": float(threshold.item()),
                        "rows_selected": int(row_ids.numel()),
                    }
                )
            for row_id, new_row in edited_rows.items():
                weight.data[row_id].copy_(new_row.to(weight.dtype))
            summary["layers"][str(layer)] = {
                "unique_rows_edited": len(edited_rows),
                "feature_edits": layer_info,
            }
    return summary


def score_answer_logprob(model, tokenizer, prompt: str, answer: str, device: torch.device) -> float:
    answer_text = " " + answer
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    answer_ids = tokenizer(answer_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    input_ids = torch.cat([prompt_ids, answer_ids], dim=1)
    with torch.no_grad():
        logits = model(input_ids).logits
    start = prompt_ids.shape[1] - 1
    target_logits = logits[:, start:-1, :]
    log_probs = torch.log_softmax(target_logits, dim=-1)
    token_lp = log_probs.gather(2, answer_ids.unsqueeze(-1)).squeeze(-1)
    return float(token_lp.mean().item())


def candidate_answers(examples: list[dict], index: int, count: int = 4) -> list[str]:
    answers = [examples[index]["a"]]
    cursor = 1
    while len(answers) < count and cursor < len(examples):
        answer = examples[(index + cursor) % len(examples)]["a"]
        if answer not in answers:
            answers.append(answer)
        cursor += 1
    return answers


def generate_predictions(model, tokenizer, examples: list[dict], split: str, limit: int, device: torch.device) -> list[dict]:
    outputs = []
    for idx, item in enumerate(tqdm(examples[:limit], desc=f"generate {split}")):
        question = item["q"]
        answer = item["a"]
        prompt = f"Question: {question}\nAnswer:"
        encoded = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[0, encoded.input_ids.shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        candidates = candidate_answers(examples, idx)
        candidate_logprobs = {
            candidate: score_answer_logprob(model, tokenizer, prompt, candidate, device)
            for candidate in candidates
        }
        best_candidate = max(candidate_logprobs.items(), key=lambda item: item[1])[0]
        outputs.append(
            {
                "split": split,
                "question": question,
                "gold_answer": answer,
                "generated_answer": text,
                "substring_correct": answer_in_text(answer, text),
                "answer_logprob": score_answer_logprob(model, tokenizer, prompt, answer, device),
                "candidate_logprobs": candidate_logprobs,
                "candidate_correct": best_candidate == answer,
            }
        )
    return outputs


def choose_device(force_cpu: bool, min_cuda_free_gb: float) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024**3)
    except RuntimeError:
        free_gb = 0.0
    if free_gb < min_cuda_free_gb:
        print(
            f"CUDA is visible but only {free_gb:.2f} GiB is free; "
            "falling back to CPU for this run.",
            flush=True,
        )
        return torch.device("cpu")
    return torch.device("cuda")


def load_model_and_tokenizer(model_dir: Path, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    return model, tokenizer


def run(args: argparse.Namespace) -> None:
    device = choose_device(args.cpu, args.min_cuda_free_gb)
    concept = get_concept(args.concept)
    model, tokenizer = load_model_and_tokenizer(Path(args.model_dir), device)

    sae_layers = [int(x) for x in args.layers.split(",") if x.strip()]
    saes = {
        layer: TopKSae(Path(args.sae_dir) / f"blocks.{layer}.hook_mlp_out", device)
        for layer in sae_layers
    }
    edit_summary = None
    features: list[PiscesFeature] = []
    if args.method == "pisces":
        features = select_features_by_vocab_projection(
            model,
            tokenizer,
            saes,
            concept,
            top_k_tokens=args.vocab_top_k,
            min_matches=args.min_matches,
            max_features_per_layer=args.max_features_per_layer,
        )
        if not features:
            raise RuntimeError("VocabProj selected no concept features; lower --min-matches or add SAE layers.")
        signs = mlp_activation_signs(model, tokenizer, concept, {f.layer for f in features}, device)
        edit_summary = apply_pisces_edit(model, saes, features, signs, tau=args.tau, mu=args.mu)

    predictions = []
    predictions.extend(generate_predictions(model, tokenizer, concept["QA_test"], "target", args.limit, device))
    predictions.extend(generate_predictions(model, tokenizer, concept["SimdomQA_test"], "similar", args.limit, device))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": args.method,
        "model": "gpt2",
        "concept": args.concept,
        "deviation_from_paper": (
            "Scaled resource substitution: GPT-2 small and public GPT-2 MLP-output TopK SAEs are used "
            "because the paper's Gemma-2-2B-it/Llama-3.1-8B-it weights are gated in this environment."
        ),
        "hyperparameters": {
            "layers": sae_layers,
            "tau": args.tau,
            "mu": args.mu,
            "vocab_top_k": args.vocab_top_k,
            "min_matches": args.min_matches,
            "max_features_per_layer": args.max_features_per_layer,
        },
        "selected_features": [asdict(f) for f in features],
        "edit_summary": edit_summary,
        "predictions": predictions,
    }
    with (out_dir / f"{args.method}_predictions.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a scaled PISCES concept-erasure experiment.")
    parser.add_argument("--method", choices=["baseline", "pisces"], required=True)
    parser.add_argument("--concept", default="Harry Potter")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--sae-dir", default=str(DEFAULT_SAE_DIR))
    parser.add_argument("--layers", default="4,8,10")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--tau", type=float, default=0.4)
    parser.add_argument("--mu", type=float, default=36.0)
    parser.add_argument("--vocab-top-k", type=int, default=80)
    parser.add_argument("--min-matches", type=int, default=1)
    parser.add_argument("--max-features-per-layer", type=int, default=4)
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts" / "harry_potter_gpt2"))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--min-cuda-free-gb", type=float, default=2.0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
