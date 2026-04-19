import os
import copy
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.func import functional_call, vmap

from common import get_model, get_dataloader, evaluate, save_log


# -----------------------------
# Utilities: gather weights/scores
# -----------------------------
@dataclass
class MaskMeta:
    mask_key: str          # e.g. "convs.0"
    param_name: str        # e.g. "convs.0.weight"
    shape: torch.Size
    numel: int
    start: int
    end: int


def _resolve_score_key_to_param_name(score_key: str, model_state: Dict[str, torch.Tensor]) -> str:
    # 1) exact match
    if score_key in model_state:
        return score_key
    # 2) add .weight
    if (score_key + ".weight") in model_state:
        return score_key + ".weight"
    # 3) remove trailing ".scores" / ".score" (if any)
    for suf in [".scores", ".score"]:
        if score_key.endswith(suf):
            cand = score_key[: -len(suf)]
            if cand in model_state:
                return cand
            if (cand + ".weight") in model_state:
                return cand + ".weight"
    # 4) fallback: try removing ".weight" then adding again
    if score_key.endswith(".weight"):
        base = score_key[:-7]
        if base in model_state:
            return base
    raise KeyError(f"Cannot resolve score key '{score_key}' to a parameter name in model_state.")


def build_mask_metas_from_scores(
    scores: Dict[str, torch.Tensor],
    model_state: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[List[MaskMeta], torch.Tensor]:
    """
    Returns:
      metas: list describing how to unflatten masks
      flat_scores: concatenated scores aligned with metas
    """
    # Decide order deterministically (sorted by resolved param name)
    resolved = []
    for sk, st in scores.items():
        pn = _resolve_score_key_to_param_name(sk, model_state)
        w = model_state[pn]
        if not (isinstance(w, torch.Tensor) and w.ndim >= 2):  # ignore biases / scalars
            continue
        resolved.append((pn, sk))

    resolved.sort(key=lambda x: x[0])  # stable order

    metas: List[MaskMeta] = []
    flat_scores_parts = []

    offset = 0
    for param_name, score_key in resolved:
        w = model_state[param_name]
        s = scores[score_key]
        if s.shape != w.shape:
            raise ValueError(
                f"Shape mismatch: score '{score_key}' has {tuple(s.shape)} but param '{param_name}' has {tuple(w.shape)}"
            )
        mask_key = param_name.replace(".weight", "")
        numel = w.numel()
        metas.append(
            MaskMeta(
                mask_key=mask_key,
                param_name=param_name,
                shape=w.shape,
                numel=numel,
                start=offset,
                end=offset + numel,
            )
        )
        flat_scores_parts.append(s.to(device).reshape(-1))
        offset += numel

    if not metas:
        raise RuntimeError("No weight tensors found to mask (check scores/model_state keys).")

    flat_scores = torch.cat(flat_scores_parts, dim=0)
    return metas, flat_scores


def unflatten_mask_batch(flat_mask_batch: torch.Tensor, metas: List[MaskMeta]) -> Dict[str, torch.Tensor]:
    """
    flat_mask_batch: [C, P]
    returns dict: mask_key -> [C, *shape]
    """
    C, P = flat_mask_batch.shape
    out: Dict[str, torch.Tensor] = {}
    for m in metas:
        part = flat_mask_batch[:, m.start : m.end].view(C, *m.shape)
        out[m.mask_key] = part
    return out


def flatten_mask_dict(mask_dict: Dict[str, torch.Tensor], metas: List[MaskMeta]) -> torch.Tensor:
    """
    mask_dict: mask_key -> tensor[*shape]
    returns flat [P]
    """
    parts = []
    for m in metas:
        parts.append(mask_dict[m.mask_key].reshape(-1))
    return torch.cat(parts, dim=0)


# -----------------------------
# Freeze / init mask from scores
# -----------------------------
def make_freeze_constraints(
    flat_scores: torch.Tensor,
    init_placeholder_mask: torch.Tensor,
    freeze_rate: float,
    freeze_mode: str,
    score_abs: bool,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      freeze_mask: bool [P]
      forced_value: float [P] (meaningful only where freeze_mask==True)
    """
    P = flat_scores.numel()
    freeze_mask = torch.zeros(P, dtype=torch.bool, device=flat_scores.device)
    forced_value = torch.zeros(P, dtype=torch.float32, device=flat_scores.device)

    if freeze_rate <= 0.0 or freeze_mode == "none":
        return freeze_mask, forced_value

    n_freeze = int(P * freeze_rate)
    if n_freeze <= 0:
        return freeze_mask, forced_value

    g = torch.Generator(device=flat_scores.device)
    g.manual_seed(seed)

    if score_abs:
        rank_scores = flat_scores.abs()
    else:
        rank_scores = flat_scores

    if freeze_mode == "random_init":
        # freeze random positions to initial mask value (placeholder holds init later)
        idx = torch.randperm(P, generator=g, device=flat_scores.device)[:n_freeze]
        freeze_mask[idx] = True
        forced_value[idx] = init_placeholder_mask[idx].float()

    elif freeze_mode == "score_extreme":
        # high -> 1, low -> 0
        # split roughly half/half
        n_on = n_freeze // 2
        n_off = n_freeze - n_on

        # top n_on
        if n_on > 0:
            top_idx = torch.topk(rank_scores, k=n_on, largest=True).indices
            freeze_mask[top_idx] = True
            forced_value[top_idx] = 1.0

        # bottom n_off (avoid overlap)
        if n_off > 0:
            # mask out already used indices by setting score to +inf for bottom selection
            masked = rank_scores.clone()
            masked[freeze_mask] = float("inf")
            bot_idx = torch.topk(masked, k=n_off, largest=False).indices
            freeze_mask[bot_idx] = True
            forced_value[bot_idx] = 0.0
    else:
        raise ValueError(f"Unknown freeze_mode: {freeze_mode}")

    return freeze_mask, forced_value


def build_initial_mask_from_scores(
    flat_scores: torch.Tensor,
    sparsity: float,
    freeze_mask: torch.Tensor,
    forced_value: torch.Tensor,
    score_abs: bool,
) -> torch.Tensor:
    """
    Build initial mask [P] with target global sparsity, respecting frozen forced bits if present.
    """
    P = flat_scores.numel()
    target_ones = int(P * sparsity)

    if score_abs:
        rank_scores = flat_scores.abs()
    else:
        rank_scores = flat_scores

    init_mask = torch.zeros(P, dtype=torch.float32, device=flat_scores.device)

    # Apply forced bits first
    if freeze_mask.any():
        init_mask[freeze_mask] = forced_value[freeze_mask].float()

    forced_ones = int(init_mask[freeze_mask].sum().item()) if freeze_mask.any() else 0
    free_idx = (~freeze_mask).nonzero(as_tuple=False).reshape(-1)
    n_free = free_idx.numel()

    remain_ones = target_ones - forced_ones
    if remain_ones < 0:
        # Too many forced ones; clip
        remain_ones = 0
    if remain_ones > n_free:
        remain_ones = n_free

    if remain_ones > 0:
        free_scores = rank_scores[free_idx]
        pick = torch.topk(free_scores, k=remain_ones, largest=True).indices
        chosen = free_idx[pick]
        init_mask[chosen] = 1.0

    return init_mask


# -----------------------------
# Candidate generation: global bit swap
# -----------------------------
def perturb_masks_global_bitswap(
    current_flat: torch.Tensor,
    num_candidates: int,
    flip_bits: int,
    freeze_mask: torch.Tensor,
    forced_value: torch.Tensor,
    odd_toggle: bool,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, bool]:
    """
    current_flat: [P] float {0,1}
    returns:
      cand_flat: [C, P]
      new_odd_toggle: bool
    """
    device = current_flat.device
    P = current_flat.numel()
    C = num_candidates

    expanded = current_flat.unsqueeze(0).expand(C, P).clone()

    if C <= 1 or flip_bits <= 0:
        # Keep frozen forced bits consistent
        if freeze_mask.any():
            expanded[:, freeze_mask] = forced_value[freeze_mask].float()
        return expanded, odd_toggle

    # operate only on free positions
    free_idx = (~freeze_mask).nonzero(as_tuple=False).reshape(-1)
    if free_idx.numel() == 0:
        if freeze_mask.any():
            expanded[:, freeze_mask] = forced_value[freeze_mask].float()
        return expanded, odd_toggle

    free_bits = current_flat[free_idx]
    ones_pos = free_idx[(free_bits == 1).nonzero(as_tuple=False).reshape(-1)]
    zeros_pos = free_idx[(free_bits == 0).nonzero(as_tuple=False).reshape(-1)]

    n1 = ones_pos.numel()
    n0 = zeros_pos.numel()

    # Decide remove/add counts
    if flip_bits % 2 == 0:
        k_remove = flip_bits // 2
        k_add = flip_bits // 2
    else:
        base = flip_bits // 2
        # odd_toggle=False -> +1 add (0->1), odd_toggle=True -> +1 remove (1->0)
        if odd_toggle:
            k_remove = base + 1
            k_add = base
        else:
            k_remove = base
            k_add = base + 1
        odd_toggle = not odd_toggle  # alternate each step

    # Clamp if insufficient bits
    k_remove = min(k_remove, n1)
    k_add = min(k_add, n0)

    # Generate random ranks for selection (vectorized across candidates)
    # candidates_part = expanded[1:]
    cand_n = C - 1

    # Remove: choose k_remove indices among ones_pos for each candidate
    if k_remove > 0 and n1 > 0:
        r1 = torch.rand((cand_n, n1), device=device, generator=generator)
        remove_sel = torch.topk(r1, k=k_remove, largest=True).indices  # [cand_n, k_remove]
        remove_idx = ones_pos[remove_sel]  # [cand_n, k_remove]
    else:
        remove_idx = None

    # Add: choose k_add indices among zeros_pos for each candidate
    if k_add > 0 and n0 > 0:
        r0 = torch.rand((cand_n, n0), device=device, generator=generator)
        add_sel = torch.topk(r0, k=k_add, largest=True).indices  # [cand_n, k_add]
        add_idx = zeros_pos[add_sel]  # [cand_n, k_add]
    else:
        add_idx = None

    # Apply flips
    if remove_idx is not None:
        # set selected ones -> 0
        expanded[1:].scatter_(1, remove_idx, 0.0)
    if add_idx is not None:
        # set selected zeros -> 1
        expanded[1:].scatter_(1, add_idx, 1.0)

    # Re-apply forced bits for safety
    if freeze_mask.any():
        expanded[:, freeze_mask] = forced_value[freeze_mask].float()

    return expanded, odd_toggle


# -----------------------------
# Stable judge set
# -----------------------------
def make_fixed_judge_batches(train_loader, device: torch.device, judge_batches: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    it = iter(train_loader)
    batches = []
    for _ in range(judge_batches):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(train_loader)
            x, y = next(it)
        batches.append((x.to(device), y.to(device)))
    return batches

# -----------------------------
# Metrics
# -----------------------------
def hamming_distance(a: torch.Tensor, b: torch.Tensor) -> int:
    # a,b: [P] with {0,1}
    return int((a != b).sum().item())

def jaccard_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    # a,b: [P] with {0,1}
    # intersection = sum(a & b) = sum(a*b) for {0,1}
    inter = (a * b).sum()
    union = (a + b - a * b).sum()
    if union.item() == 0:
        return 1.0
    return float((inter / union).item())


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Stable Hill Climbing (bit-swap, fixed sparsity, freeze modes)")

    parser.add_argument("--input", type=str, required=True, help="path to .pt file containing model_state and scores")
    parser.add_argument("--sparsity", type=float, required=True, help="target global sparsity (ratio of 1s), e.g. 0.5")

    parser.add_argument("--total_steps", type=int, default=5000, help="total optimization steps")
    parser.add_argument("--candidates", type=int, default=64, help="number of neighbors (including current as idx0)")

    parser.add_argument("--flip_bits", type=int, default=128, help="number of bits to flip in total per candidate (global)")
    parser.add_argument("--freeze_rate", type=float, default=0.0, help="ratio of parameters to freeze")
    parser.add_argument("--freeze_mode", type=str, default="none", choices=["none", "random_init", "score_extreme"])

    parser.add_argument("--score_abs", action="store_true", help="rank by abs(score) (recommended)")
    parser.add_argument("--score_signed", action="store_true", help="rank by signed score (overrides --score_abs)")

    # stability
    parser.add_argument("--judge_batches", type=int, default=64, help="fixed batches for accept/reject comparison")
    parser.add_argument("--min_delta", type=float, default=1e-4, help="minimum loss improvement to accept move")

    # eval / logging
    parser.add_argument("--log_every", type=int, default=10, help="evaluate test acc every N steps")
    parser.add_argument("--eval_chunk", type=int, default=0, help="chunk candidates for vmap eval (0=disable)")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./outputs")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.score_signed:
        score_abs = False
    else:
        score_abs = True if args.score_abs or (not args.score_signed) else False

    # 1) Load
    print(f"Loading input: {args.input}")
    checkpoint = torch.load(args.input, map_location="cpu")

    if "model_name" not in checkpoint or "model_state" not in checkpoint:
        raise KeyError("Input checkpoint must contain 'model_name' and 'model_state'.")

    if "scores" not in checkpoint or not isinstance(checkpoint["scores"], dict):
        raise KeyError("Input checkpoint must contain 'scores' as a dict.")

    model_name = checkpoint["model_name"]
    initial_state = checkpoint["model_state"]
    scores_dict = checkpoint["scores"]

    # 2) Build metas + flat scores
    metas, flat_scores = build_mask_metas_from_scores(scores_dict, initial_state, device=device)

    P = flat_scores.numel()
    print(f"Masked parameter count (total bits): {P}")

    # Placeholder init mask (all zeros) for random_init freeze; actual init computed after freeze constraints too.
    placeholder_init = torch.zeros(P, dtype=torch.float32, device=device)

    # 3) Freeze constraints (may depend on init for random_init; we handle by two-pass)
    # First pass (random_init needs init; we approximate with placeholder then rebuild properly)
    freeze_mask, forced_value = make_freeze_constraints(
        flat_scores=flat_scores,
        init_placeholder_mask=placeholder_init,
        freeze_rate=args.freeze_rate,
        freeze_mode=args.freeze_mode,
        score_abs=score_abs,
        seed=args.seed + 123,
    )

    # 4) Build initial mask respecting freeze (score_extreme forced bits are already set in forced_value)
    init_flat = build_initial_mask_from_scores(
        flat_scores=flat_scores,
        sparsity=args.sparsity,
        freeze_mask=freeze_mask,
        forced_value=forced_value,
        score_abs=score_abs,
    )

    # If random_init freeze, we must freeze to the true init mask values (not placeholder)
    # if args.freeze_rate > 0.0 and args.freeze_mode == "random_init":
    #     freeze_mask, forced_value = make_freeze_constraints(
    #         flat_scores=flat_scores,
    #         init_placeholder_mask=init_flat,
    #         freeze_rate=args.freeze_rate,
    #         freeze_mode=args.freeze_mode,
    #         score_abs=score_abs,
    #         seed=args.seed + 123,
    #     )
    #     # Rebuild init again (now consistent)
    #     init_flat = build_initial_mask_from_scores(
    #         flat_scores=flat_scores,
    #         sparsity=args.sparsity,
    #         freeze_mask=freeze_mask,
    #         forced_value=forced_value,
    #         score_abs=score_abs,
    #     )

    current_flat = init_flat.clone()

    # Stats
    init_ones = int(current_flat.sum().item())
    print(f"Initial ones: {init_ones}/{P} (sparsity={init_ones/P:.6f})")
    if args.flip_bits % 2 == 1:
        print("NOTE: flip_bits is odd -> sparsity will oscillate by +/-1 bit (pseudo-constant)")

    # 5) Prepare model (stateless eval)
    model = get_model(model_name).to(device)
    model.eval()

    params = {k: v.to(device) for k, v in initial_state.items()}
    buffers = {k: v.to(device) for k, v in model.named_buffers()}

    def compute_loss_stateless(masks_dict, x, t):
        effective_params = {}
        for k, v in params.items():
            if k.endswith(".weight"):
                mask_key = k.replace(".weight", "")
                if mask_key in masks_dict:
                    effective_params[k] = v * masks_dict[mask_key]
                else:
                    effective_params[k] = v
            else:
                effective_params[k] = v
        out = functional_call(model, (effective_params, buffers), x)
        loss = nn.functional.cross_entropy(out, t)
        return loss

    compute_loss_vmap = vmap(compute_loss_stateless, in_dims=(0, None, None))

    # 6) Data + fixed judge subset
    train_loader, test_loader = get_dataloader(model_name)
    judge_batches = make_fixed_judge_batches(train_loader, device, args.judge_batches)
    print(f"Judge set: {len(judge_batches)} fixed batches")

    # 7) Initial evaluation
    with torch.no_grad():
        model_eval = get_model(model_name).to(device)
        model_eval.load_state_dict(initial_state)
        init_masks_dict = unflatten_mask_batch(current_flat.unsqueeze(0), metas)
        # apply masks
        for n, m in init_masks_dict.items():
            sub = model_eval
            for p in n.split("."):
                sub = getattr(sub, p)
            sub.weight.data.mul_(m[0])
        init_loss, init_acc = evaluate(model_eval, test_loader, device)
        print(f"Initial Test Acc: {init_acc:.2f}%")

    # 8) Search loop
    history = []
    accepted_moves = 0

    init_flat_ref = current_flat.clone()
    prev_flat_ref = current_flat.clone()
    accepted_saves = 0

    g = torch.Generator(device=device)
    g.manual_seed(args.seed)

    odd_toggle = False  # for odd flip_bits pseudo behavior

    print(
        f"Start HC: steps={args.total_steps}, candidates={args.candidates}, "
        f"flip_bits={args.flip_bits}, freeze={args.freeze_rate}({args.freeze_mode}), "
        f"judge_batches={args.judge_batches}"
    )

    def eval_candidates(candidate_masks: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Returns avg loss per candidate: [C]
        Supports optional chunking over candidates to reduce peak VRAM.
        """
        C = next(iter(candidate_masks.values())).shape[0]
        total = torch.zeros(C, device=device)

        if args.eval_chunk and args.eval_chunk > 0 and args.eval_chunk < C:
            # chunk over candidate dimension
            for x, t in judge_batches:
                losses = torch.zeros(C, device=device)
                for st in range(0, C, args.eval_chunk):
                    ed = min(C, st + args.eval_chunk)
                    chunk = {k: v[st:ed] for k, v in candidate_masks.items()}
                    losses[st:ed] = compute_loss_vmap(chunk, x, t)
                total += losses
        else:
            for x, t in judge_batches:
                total += compute_loss_vmap(candidate_masks, x, t)

        return total / len(judge_batches)
    
    def eval_single_mask(flat_mask: torch.Tensor) -> float:
        cand = unflatten_mask_batch(flat_mask.unsqueeze(0), metas)
        with torch.no_grad():
            avg = eval_candidates(cand)  # shape [1]
        return float(avg[0].item())

    
   # ---- step=0 record ----
    with torch.no_grad():
        init_judge_loss = eval_single_mask(current_flat)

    history.append(
        {
            "step": 0,
            "judge_loss": init_judge_loss,
            "best_judge_loss": init_judge_loss,
            "accepted": 0,
            "test_acc": init_acc,
            "update_rate": 0.0,
            "ones": init_ones,
            "sparsity": init_ones / P,
            # 距離系は 0
            "hamming_from_init": 0,
            "jaccard_from_init": 1.0,
            "hamming_from_prev": 0,
            "jaccard_from_prev": 1.0,
        }
    )


    for step in range(1, args.total_steps + 1):
        # Generate candidates (global bit-swap)
        cand_flat, odd_toggle = perturb_masks_global_bitswap(
            current_flat=current_flat,
            num_candidates=args.candidates,
            flip_bits=args.flip_bits,
            freeze_mask=freeze_mask,
            forced_value=forced_value,
            odd_toggle=odd_toggle,
            generator=g,
        )

        candidate_masks = unflatten_mask_batch(cand_flat, metas)

        with torch.no_grad():
            avg_losses = eval_candidates(candidate_masks)

        best_idx = torch.argmin(avg_losses).item()
        best_loss = avg_losses[best_idx].item()
        cur_loss = avg_losses[0].item()

        improved = (best_idx != 0) and (best_loss < cur_loss - args.min_delta)

        if improved:
            accepted_moves += 1

            new_flat = cand_flat[best_idx].clone()
            prev_flat_ref = current_flat
            current_flat = new_flat

        # Logging
        if step % args.log_every == 0 or step == args.total_steps:
            # Evaluate test acc with current mask
            with torch.no_grad():
                model_eval = get_model(model_name).to(device)
                model_eval.load_state_dict(initial_state)

                cur_masks_dict = unflatten_mask_batch(current_flat.unsqueeze(0), metas)
                for n, m in cur_masks_dict.items():
                    sub = model_eval
                    for p in n.split("."):
                        sub = getattr(sub, p)
                    sub.weight.data.mul_(m[0])

                _, test_acc = evaluate(model_eval, test_loader, device)

            cur_ones = int(current_flat.sum().item())
            ham_init = hamming_distance(current_flat, init_flat_ref)
            jac_init = jaccard_similarity(current_flat, init_flat_ref)
            ham_prev = hamming_distance(current_flat, prev_flat_ref)
            jac_prev = jaccard_similarity(current_flat, prev_flat_ref)

            print(
                f"Step {step}/{args.total_steps}: "
                f"JudgeLoss cur={cur_loss:.6f} best={best_loss:.6f} "
                f"{'(ACCEPT)' if improved else '(REJECT)'} | "
                f"TestAcc {test_acc:.2f}% | "
                f"UpdateRate {accepted_moves/step:.2%} | "
                f"ones {cur_ones}/{P} ({cur_ones/P:.6f})"
            )

            history.append(
                {
                    "step": step,
                    "judge_loss": cur_loss,
                    "best_judge_loss": best_loss,
                    "accepted": int(improved),
                    "test_acc": test_acc,
                    "update_rate": accepted_moves / step,
                    "ones": cur_ones,
                    "sparsity": cur_ones / P,
                    "hamming_from_init": ham_init,
                    "jaccard_from_init": jac_init,
                    "hamming_from_prev": ham_prev,
                    "jaccard_from_prev": jac_prev,
                }
            )

    # Save
    base_name = os.path.splitext(os.path.basename(args.input))[0]
    tag = f"hc_bits{args.flip_bits}_sp{args.sparsity}_fr{args.freeze_rate}_{args.freeze_mode}"
    save_path = os.path.join(args.output_dir, f"{base_name}_{tag}.pt")
    csv_path = os.path.join(args.output_dir, f"{base_name}_{tag}.csv")

    final_masks_dict = unflatten_mask_batch(current_flat.unsqueeze(0), metas)
    # store as non-batched dict (same format as your original: mask_key -> tensor[*shape])
    final_masks = {k: v[0].detach().cpu() for k, v in final_masks_dict.items()}

    torch.save(
        {
            "model_name": model_name,
            "model_state": initial_state,
            "scores": {k: v.detach().cpu() for k, v in scores_dict.items()},
            "masks": final_masks,
            "history": history,
            "method": "hill_climb_bitswap_stable",
            "config": vars(args),
            "meta": {
                "total_bits": P,
                "init_ones": init_ones,
                "final_ones": int(current_flat.sum().item()),
                "score_abs": score_abs,
            },
        },
        save_path,
    )
    save_log(history, csv_path)
    print(f"Saved: {save_path}")
    print(f"Saved: {csv_path}")
    print("Done.")


if __name__ == "__main__":
    main()
