import os, random, math
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ---------------------------
# Config (edit these freely)
# ---------------------------
SEED = 42
MODEL = os.environ.get("BERT_MODEL", "bert-base-uncased")  # tiny & fast (attentions on)
USE_GPU = torch.cuda.is_available()
DEVICE = "cuda" if USE_GPU else "cpu"

SENTENCES: List[str] = [
    "Transformers are powerful models for language.",
    "Tokenization splits words into subwords using WordPiece.",
    "Embeddings map tokens to vectors; similar words are close."
]

WORDS: List[str] = [
    "king","queen","man","woman","prince","princess",
    "dog","cat","car","automobile",
    "nlp","language","transformer","attention","token","embedding",
    "internationalization"  # demonstrates WordPiece split
]

# Polysemy demos
APPLE_SENTS = (
    "I like the apple company.", # Simplified sentence for 'apple' (company)
    "He went to the market to buy a fresh apple."
)
BANK_SENTS = (
    "He sat on the river bank and watched the boats.",
    "She opened a new bank account yesterday."
)

# ---------------------------
# Reproducibility & device
# ---------------------------
def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)
print(f"[Info] Device: {DEVICE} | Model: {MODEL}")

# ---------------------------
# Load tokenizer & model
# ---------------------------
# We want attentions by default; set hidden states when layer probing is used
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(
    MODEL,
    output_attentions=True,
    output_hidden_states=False  # flip to True when layer probing
).to(DEVICE).eval()
torch.set_grad_enabled(False)

# ---------------------------
# Helpers
# ---------------------------
def cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float((a * b).sum())

def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()

def show_tokens_and_ids(text_ids: torch.Tensor):
    # text_ids: [T]
    tokens = tok.convert_ids_to_tokens(text_ids.tolist())
    print("Tokens:", tokens)
    print("IDs   :", text_ids.tolist())
    return tokens

# ---------------------------
# Static embedding functions
# ---------------------------
_emb_matrix: Optional[np.ndarray] = None
_unk_id: Optional[int] = tok.unk_token_id

def _ensure_emb_matrix():
    global _emb_matrix
    if _emb_matrix is None:
        _emb_matrix = to_numpy(model.get_input_embeddings().weight)

def token_vector_static(token_str: str) -> np.ndarray:
    """Return static embedding for a *token* (single WordPiece)."""
    _ensure_emb_matrix()
    tid = tok.convert_tokens_to_ids(token_str)
    if tid is None or tid < 0:
        tid = _unk_id
    return _emb_matrix[tid]

def word_to_token_embedding(word: str) -> np.ndarray:
    """Map a raw word to its first wordpiece embedding (static)."""
    ids = tok.convert_tokens_to_ids(word)
    if ids is None or ids < 0:
        pieces = tok.tokenize(word)
        if not pieces:  # empty
            return token_vector_static(tok.unk_token)
        return token_vector_static(pieces[0])
    return token_vector_static(word)

def nearest_neighbors_static(raw_word: str, k: int = 10):
    """Top-k nearest *tokens* to the given raw word using cosine on static embeddings."""
    _ensure_emb_matrix()
    pieces = tok.tokenize(raw_word)
    if not pieces:
        print("[NN] No tokenization.")
        return
    qtok = pieces[0]
    qv = token_vector_static(qtok)
    W = _emb_matrix  # [vocab, dim]
    norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
    qn = qv / (np.linalg.norm(qv) + 1e-9)
    cos_all = (W / norms).dot(qn)

    top_idx = np.argsort(-cos_all)[:k+30]
    results = []
    for idx in top_idx:
        t = tok.convert_ids_to_tokens(int(idx))
        if t in {qtok, "[PAD]","[CLS]","[SEP]","[MASK]"}:
            continue
        results.append((t, float(cos_all[idx])))
        if len(results) >= k:
            break

    print(f"[NN] Raw word: {raw_word} | first piece: {qtok}")
    for t, c in results:
        print(f"  {t:15s} cos={c:.3f}")

def compare_static_pairs(pairs: List[Tuple[str, str]]):
    """Print cosine & dot for token pairs (static embeddings)."""
    _ensure_emb_matrix()
    def dot(a, b): return float((a*b).sum())
    for a, b in pairs:
        va = word_to_token_embedding(a)
        vb = word_to_token_embedding(b)
        print(f"[STATIC] {a:12s} vs {b:12s} | cos={cosine_np(va,vb): .3f}  dot={dot(va,vb): .1f}")

# ---------------------------
# Contextual embedding & plots
# ---------------------------
def contextual_similarity_matrix(sentences: List[str], sent_index: int = 0):
    """Cosine similarity between contextual token vectors within one sentence."""
    enc = tok(sentences, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model(**enc)
    last_hidden = out.last_hidden_state  # [B, T, H]

    mask = enc["attention_mask"][sent_index]
    valid_len = int(mask.sum().item())
    ids = enc["input_ids"][sent_index, :valid_len]
    toks = tok.convert_ids_to_tokens(ids.tolist())
    vecs = last_hidden[sent_index, :valid_len, :]  # [T, H]

    # cosine matrix
    V = vecs / (vecs.norm(dim=1, keepdim=True) + 1e-9)
    sim = to_numpy(V @ V.T)  # [T,T]

    plt.figure(figsize=(6,5))
    plt.imshow(sim, interpolation="nearest")
    plt.colorbar(); plt.title("Contextual cosine similarity")
    plt.xticks(range(valid_len), toks, rotation=80)
    plt.yticks(range(valid_len), toks)
    plt.tight_layout(); plt.show()

def attention_heatmap(sentences: List[str], sent_index: int = 0, layer: int = -1, head: int = 0):
    """Visualize a self-attention head (queries x keys)."""
    enc = tok(sentences, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model(**enc)
    mask = enc["attention_mask"][sent_index]
    valid_len = int(mask.sum().item())
    ids = enc["input_ids"][sent_index, :valid_len]
    toks = tok.convert_ids_to_tokens(ids.tolist())

    A = out.attentions[layer][sent_index, head, :valid_len, :valid_len].detach().cpu().numpy()
    plt.figure(figsize=(6,5))
    plt.imshow(A, vmin=0, vmax=A.max())
    plt.colorbar(); plt.title(f"Self-Attention (layer {layer}, head {head})")
    plt.xticks(range(valid_len), toks, rotation=80)
    plt.yticks(range(valid_len), toks)
    plt.tight_layout(); plt.show()

def plot_pca_tsne(words: List[str]):
    """2D visualization of static embeddings with PCA and t-SNE."""
    X = np.stack([word_to_token_embedding(w) for w in words])
    pca = PCA(n_components=2, random_state=SEED).fit_transform(X)
    tsne = TSNE(n_components=2, init="pca", perplexity=8, learning_rate=200.0, random_state=SEED).fit_transform(X)

    def scatter(Z, title):
        plt.figure(figsize=(5,4))
        plt.scatter(Z[:,0], Z[:,1])
        for i, w in enumerate(words):
            plt.annotate(w, (Z[i,0], Z[i,1]))
        plt.title(title); plt.tight_layout(); plt.show()

    scatter(pca, "PCA (static embeddings)")
    scatter(tsne, "t-SNE (static embeddings)")

# ---------------------------
# Contextual similarity across two sentences (polysemy)
# ---------------------------
def contextual_similarity(word: str, sent_a: str, sent_b: str):
    """Cosine between contextual vectors for `word` in two different sentences."""
    batch = tok([sent_a, sent_b], return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        out = model(**batch)
    ids = batch["input_ids"]
    mask = batch["attention_mask"]

    def token_vec_for_word(b: int):
        toks = tok.convert_ids_to_tokens(ids[b][mask[b]==1].tolist())
        vecs = out.last_hidden_state[b, mask[b]==1, :]
        wp = tok.tokenize(word)
        if not wp: return None
        target = wp[0]
        for i, t in enumerate(toks):
            if t == target:
                return vecs[i]
        return None

    v1 = token_vec_for_word(0)
    v2 = token_vec_for_word(1)
    if v1 is None or v2 is None:
        print("[Contextual] Token not found in one of the sentences.")
        return
    v1 = v1 / (v1.norm() + 1e-9); v2 = v2 / (v2.norm() + 1e-9)
    cos = float((v1 * v2).sum().item())
    print(f"[Contextual] cosine('{word}' in A vs B) = {cos:.3f}")

# ---------------------------
# Layer probing (turn on hidden states)
# ---------------------------
def layer_probing_same_text(word: str, text: str):
    """Compare early vs last layer vectors for two occurrences of `word` in the same text."""
    # reload model with hidden states
    lp_model = AutoModel.from_pretrained(MODEL, output_hidden_states=True).to(DEVICE).eval()
    enc = tok(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = lp_model(**enc)
    tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])

    # find two occurrences of first wordpiece
    wp = tok.tokenize(word)
    if not wp:
        print("[LayerProbe] Word has no tokens."); return
    target = wp[0]

    idxs = [i for i,t in enumerate(tokens) if t == target]
    if len(idxs) < 2:
        print("[LayerProbe] Need two occurrences of the word in the text.")
        print("Tokens:", tokens)
        return

    hs = out.hidden_states  # tuple: [emb, layer1, ..., layerN]
    early = hs[1][0]  # after first layer
    last  = hs[-1][0]

    def cos_t(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a / (a.norm()+1e-9); b = b / (b.norm()+1e-9)
        return float((a*b).sum().item())

    c_early = cos_t(early[idxs[0]], early[idxs[1]])
    c_last  = cos_t(last[idxs[0]],  last[idxs[1]])
    print(f"[LayerProbe] tokens: {tokens}")
    print(f"[LayerProbe] early-layer cosine: {c_early:.3f}")
    print(f"[LayerProbe] last-layer  cosine: {c_last:.3f}")

# ---------------------------
# Demo run (safe defaults)
# ---------------------------
if __name__ == "__main__":
    # 1) Show tokens/ids for the first sentence
    enc = tok(SENTENCES, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
    show_tokens_and_ids(enc["input_ids"][0])

    # 2) Static similarity pairs
    pairs = [("king","queen"), ("dog","cat"), ("car","automobile"), ("apple","banana"), ("transformer","attention")]
    compare_static_pairs(pairs)

    # 3) Contextual cosine matrix + attention heatmap (sentence 0)
    contextual_similarity_matrix(SENTENCES, sent_index=0)
    attention_heatmap(SENTENCES, sent_index=0, layer=-1, head=0)

    # 4) PCA & t-SNE on static embeddings (includes 'internationalization')
    plot_pca_tsne(WORDS)

    # 5) Nearest neighbors (static)
    nearest_neighbors_static("internationalization", k=10)
    nearest_neighbors_static("queen", k=10)

    # 6) Context matters: apple/company vs apple/fruit
    contextual_similarity("apple", APPLE_SENTS[0], APPLE_SENTS[1])
    contextual_similarity("bank",  BANK_SENTS[0],  BANK_SENTS[1])

    # 7) Layer probing on 'bank' (needs two occurrences in the same text)
    text = "The bank by the river is quiet. She opened a bank account today."
    layer_probing_same_text("bank", text)
