"""Helper functions for the AI-Native Genomics workshop.

Participants do not need to read this file. The lab notebook downloads it and calls these
functions, so the notebook itself only shows the few lines that matter for each idea.
Instructors: everything here mirrors the original lab code, just moved out of sight.
"""
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
DATA_URL = None              # set by setup()
DEVICE = "cpu"               # set by setup()
USE_PRECOMPUTED = False      # True = never run the model; use the instructor's precomputed files
DATA_DIR = Path("ws_data")
_tok = _model = None
_sketches = None


# ----------------------------------------------------------------------------- setup and data
def setup(repo_url):
    """Remember where the data lives and report the hardware."""
    global DATA_URL, DEVICE
    import torch
    DATA_URL = os.environ.get("WS_DATA_URL", repo_url.rstrip("/") + "/data")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DATA_DIR.mkdir(exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    if DEVICE == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU ✔  {p.name}, {p.total_memory / 1e9:.0f} GB")
    else:
        print("No GPU: the labs use smaller subsamples (fine, just slower).\n"
              "To get a GPU: Runtime → Change runtime type → T4 GPU, then run this cell again.")


def fetch(name):
    """Download a workshop data file once and return its local path."""
    dest = DATA_DIR / name
    if not dest.exists():
        url = f"{DATA_URL}/{name}"
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Could not download {url}. Ask the instructor.") from e
    return dest


def load_promoters(full=False):
    """Promoter benchmark (251 bp windows). On CPU, a subsample unless full=True.
    `row` = position in the full file; it links each sequence to its precomputed embedding
    (the benchmark's own `id` column is only unique within one split and label)."""
    df = pd.read_csv(fetch("promoters.csv.gz"))
    df["row"] = np.arange(len(df))
    if DEVICE == "cpu" and not full:
        n = {"train": 3000, "test": 1000}
        df = pd.concat([g.sample(n=min(len(g), n[s]), random_state=0)
                        for s, g in df.groupby("split")]).sort_values("row")
    return df.reset_index(drop=True)


def load_variants():
    """~1,000 ClinVar SNVs with 2,004 bp windows. On CPU, a random subsample of 300."""
    vdf = pd.read_csv(fetch("variants.csv.gz"))
    if DEVICE == "cpu" and len(vdf) > 300:
        vdf = vdf.sample(300, random_state=0)
    return vdf.reset_index(drop=True)


# ----------------------------------------------------------------------------- model
def load_model():
    """Load the Nucleotide Transformer once; later calls return the same objects."""
    global _tok, _model
    if _model is None:
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        _tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        _model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
        _model.eval().to(DEVICE)
        n = sum(p.numel() for p in _model.parameters()) / 1e6
        print(f"Model loaded ✔  {n:.0f}M parameters, vocabulary of {len(_tok)} tokens")
    return _tok, _model


def _autocast():
    import torch, contextlib
    if DEVICE == "cuda":       # half precision on GPU: ~2x faster; layer norm/softmax stay float32
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def embed(seqs, layer=-1, batch_size=128):
    """One vector per sequence: the mean of the token vectors from one layer,
    ignoring padding tokens. Returns an array of shape [n_sequences, 512]."""
    import torch
    tok, model = load_model()
    seqs, out = list(seqs), []
    with torch.inference_mode():
        for i in range(0, len(seqs), batch_size):
            ids = tok(seqs[i:i + batch_size], return_tensors="pt", padding="longest")["input_ids"].to(DEVICE)
            mask = (ids != tok.pad_token_id).long()
            with _autocast():
                o = model(input_ids=ids, attention_mask=mask, encoder_attention_mask=mask,
                          output_hidden_states=True)
            h, m = o.hidden_states[layer].float(), mask.unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
    return np.concatenate(out)


def promoter_embeddings(df, compute=True):
    """Embeddings for every row of df. Order of preference:
    1) this session's saved embeddings, 2) compute them now (if allowed),
    3) the instructor's precomputed file. Safe to call again after a disconnect."""
    cache = DATA_DIR / "my_embeddings.npz"
    if cache.exists():
        z = np.load(cache)
        lut = dict(zip(z["rows"], range(len(z["rows"]))))
        if all(r in lut for r in df.row):
            print("Using the embeddings you computed earlier ✔")
            return z["X"][[lut[r] for r in df.row]].astype(np.float32)
    if compute and not USE_PRECOMPUTED:
        X = embed(df.seq)
        np.savez_compressed(cache, rows=df.row.values, X=X.astype(np.float16))
        print(f"Embedded {len(X):,} sequences ✔")
        return X
    print("Using the instructor's precomputed embeddings ✔")
    return np.load(fetch("nt_embeddings.npz"), allow_pickle=True)["X"][df.row.values].astype(np.float32)


# ----------------------------------------------------------------------------- variant scoring
def _masked_logprobs(list_of_ids, positions, batch_size=32):
    """Mask positions[i] in each token list; return log-probabilities over the vocabulary there."""
    import torch
    tok, model = load_model()
    out = []
    with torch.inference_mode():
        for i in range(0, len(list_of_ids), batch_size):
            ids = tok.pad({"input_ids": list_of_ids[i:i + batch_size]}, return_tensors="pt")["input_ids"].clone().to(DEVICE)
            pos = torch.tensor(positions[i:i + batch_size], device=DEVICE)
            rows = torch.arange(len(pos), device=DEVICE)
            ids[rows, pos] = tok.mask_token_id
            mask = (ids != tok.pad_token_id).long()
            with _autocast():
                logits = model(input_ids=ids, attention_mask=mask, encoder_attention_mask=mask).logits
            out.append(torch.log_softmax(logits[rows, pos].float(), dim=-1).cpu())
    return torch.cat(out)


def show_variant_token(v):
    """Print the 6-mer token that contains a variant, before and after the change."""
    tok, _ = load_model()
    alt_seq = v.window[:v.offset] + v.alt + v.window[v.offset + 1:]
    r, a = tok.tokenize(v.window), tok.tokenize(alt_seq)
    t = next(i for i, (x, y) in enumerate(zip(r, a)) if x != y)
    print(f"{v.variant_id} ({v.gene}, {v.category}, {v.clnsig})")
    print(f"{len(v.window)} bp -> {len(r)} tokens; the variant sits in token {t}: {r[t]} -> {a[t]}")


def score_variants(vdf):
    """Mask the variant's 6-mer and return log P(ref 6-mer) and log P(alt 6-mer) per variant."""
    if USE_PRECOMPUTED:
        pre = pd.read_csv(fetch("variant_scores.csv.gz"))
        s = vdf[["variant_id"]].merge(pre, on="variant_id", how="left")
        print("Precomputed file stores only the difference: logp_ref is set to 0.")
        return pd.DataFrame({"logp_ref": 0.0, "logp_alt": s.llr.values}, index=vdf.index)
    import torch
    tok, _ = load_model()
    ref_ids, pos, rt, at, keep = [], [], [], [], []
    for k, v in enumerate(vdf.itertuples()):
        r = tok(v.window)["input_ids"]
        a = tok(v.window[:v.offset] + v.alt + v.window[v.offset + 1:])["input_ids"]
        d = [i for i, (x, y) in enumerate(zip(r, a)) if x != y] if len(r) == len(a) else []
        if len(d) == 1:                       # skip the rare case where an N shifts the 6-mer grid
            ref_ids.append(r); pos.append(d[0]); rt.append(r[d[0]]); at.append(a[d[0]]); keep.append(k)
    logp = _masked_logprobs(ref_ids, pos)
    rows = torch.arange(len(keep))
    out = pd.DataFrame({"logp_ref": np.nan, "logp_alt": np.nan}, index=vdf.index)
    out.iloc[keep, 0] = logp[rows, torch.tensor(rt)].numpy()
    out.iloc[keep, 1] = logp[rows, torch.tensor(at)].numpy()
    print(f"Scored {len(keep)} / {len(vdf)} variants ✔")
    return out


def score_one(seq, pos, alt):
    """Masked-marginal score for ONE substitution in any sequence.
    pos is 1-based (position 8 = the 8th base). Prints the tokens and returns
    (logp_ref, logp_alt, llr) using the same method as score_variants()."""
    import torch
    tok, _ = load_model()
    i = pos - 1
    ref = seq[i]
    alt_seq = seq[:i] + alt + seq[i + 1:]
    r, a = tok(seq)["input_ids"], tok(alt_seq)["input_ids"]
    d = [k for k, (x, y) in enumerate(zip(r, a)) if x != y]
    assert len(r) == len(a) and len(d) == 1, "the change must alter exactly one token"
    t = d[0]
    logp = _masked_logprobs([r], [t])[0]
    lr, la = logp[r[t]].item(), logp[a[t]].item()
    print(f"{ref}{pos}{alt}: token {tok.convert_ids_to_tokens(r[t])} -> {tok.convert_ids_to_tokens(a[t])}")
    print(f"log P(ref) = {lr:.2f}   log P(alt) = {la:.2f}   LLR = {la - lr:+.2f}")
    return lr, la, la - lr


def plot_ism(v, n_tok_each_side=5):
    """In silico mutagenesis: score every possible substitution around one variant and plot it."""
    import matplotlib.pyplot as plt, matplotlib.colors as mcolors
    tok, _ = load_model()
    ids = tok(v.window)["input_ids"]
    toks = tok.convert_ids_to_tokens(ids)
    lens = [0 if i in tok.all_special_ids else len(t) for i, t in zip(ids, toks)]
    starts = np.cumsum([0] + lens[:-1])
    t_c = int(np.searchsorted(starts, v.offset, side="right") - 1)
    tok_idx = [t for t in range(t_c - n_tok_each_side, t_c + n_tok_each_side + 1)
               if 0 <= t < len(ids) and lens[t] == 6]
    logp = _masked_logprobs([ids] * len(tok_idx), tok_idx)
    M, pos = np.full((4, 6 * len(tok_idx)), np.nan), []
    for k, t in enumerate(tok_idx):
        for j in range(6):
            pos.append(starts[t] + j)
            for b, base in enumerate("ACGT"):
                mut = toks[t][:j] + base + toks[t][j + 1:]
                M[b, 6 * k + j] = (logp[k, tok.convert_tokens_to_ids(mut)] - logp[k, ids[t]]).item()
    pos = np.array(pos)
    lim = np.nanmax(np.abs(M))
    fig, ax = plt.subplots(figsize=(12, 2.4))
    im = ax.imshow(M, aspect="auto", cmap="RdBu", norm=mcolors.TwoSlopeNorm(0, -lim, lim))
    ax.set_yticks(range(4), list("ACGT"))
    ax.set_xticks(range(len(pos)), [v.window[p] for p in pos], fontsize=7)
    ax.axvline(int(np.where(pos == v.offset)[0][0]), c="k", lw=1.2)
    ax.set_title(f"{v.variant_id} ({v.gene}, {v.category}, {v.clnsig}) · x-axis = reference base, "
                 "black line = the variant")
    plt.colorbar(im, ax=ax, label="Δ log P"); plt.tight_layout(); plt.show()


# ----------------------------------------------------------------------------- near-duplicates
_COMP = str.maketrans("ACGTN", "TGCAN")


def _sketch(seq, k=12, num_perm=64):
    from datasketch import MinHash
    kmers = {seq[i:i + k] for i in range(len(seq) - k + 1)}
    canon = {min(s, s.translate(_COMP)[::-1]) for s in kmers}   # a k-mer = its reverse complement
    m = MinHash(num_perm=num_perm, seed=1)
    m.update_batch([s.encode() for s in canon])
    return m


def near_duplicates(df, train_mask, test_mask, threshold=0.5):
    """True for test rows with a near-duplicate in train (estimated Jaccard similarity of
    canonical 12-mer sets >= threshold), using MinHash + locality-sensitive hashing."""
    global _sketches
    from datasketch import MinHashLSH
    if _sketches is None or len(_sketches) != len(df):
        _sketches = [_sketch(s) for s in df.seq]
    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    for i in np.where(train_mask)[0]:
        lsh.insert(i, _sketches[i])
    flagged = np.zeros(len(df), dtype=bool)
    for j in np.where(test_mask)[0]:
        flagged[j] = any(_sketches[j].jaccard(_sketches[i]) >= threshold
                         for i in lsh.query(_sketches[j]))
    return flagged
