import numpy as np
import torch
import torch.nn.functional as F
from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer
from tokenizers.pre_tokenizers import ByteLevel

from bayespath.data import l2_normalize

# Prompt templates of CONCH.
TEMPLATES = [
    "CLASSNAME.", "a photomicrograph showing CLASSNAME.", "a photomicrograph of CLASSNAME.",
    "an image of CLASSNAME.", "an image showing CLASSNAME.", "an example of CLASSNAME.", "CLASSNAME is shown.",
    "this is CLASSNAME.", "there is CLASSNAME.", "a histopathological image showing CLASSNAME.",
    "a histopathological image of CLASSNAME.", "a histopathological photograph of CLASSNAME.",
    "a histopathological photograph showing CLASSNAME.", "shows CLASSNAME.", "presence of CLASSNAME.",
    "CLASSNAME is present.", "an H&E stained image of CLASSNAME.", "an H&E stained image showing CLASSNAME.",
    "an H&E image showing CLASSNAME.", "an H&E image of CLASSNAME.", "CLASSNAME, H&E stain.", "CLASSNAME, H&E.",
]


class Encoder:
    def __init__(self, checkpoint, device):
        self.device = device
        self.model, self.preprocess = create_model_from_pretrained("conch_ViT-B-16", checkpoint, device=device)
        self.model.eval()
        self.tokenizer = get_tokenizer()
        # transformers 5 would otherwise prepend a space to every prompt, unlike transformers 4.
        self.tokenizer.backend_tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        self.logit_scale = self.model.logit_scale.exp().item()

    @torch.inference_mode()
    def encode_image(self, pixels):
        return self.model.encode_image(pixels.to(self.device), proj_contrast=True, normalize=True).cpu().numpy()

    @torch.inference_mode()
    def encode_text(self, texts):
        tokens = self.tokenizer(texts, max_length=127, padding="max_length", truncation=True,
                                return_token_type_ids=False, return_tensors="pt")["input_ids"]
        tokens = F.pad(tokens, (0, 1), value=self.tokenizer.pad_token_id)   # placeholder of the <cls> token
        return self.model.encode_text(tokens.to(self.device), normalize=True).cpu().numpy()

    def encode_candidates(self, choices):
        emb = self.encode_text([t.replace("CLASSNAME", c) for c in choices for t in TEMPLATES])
        return l2_normalize(l2_normalize(emb).reshape(len(choices), len(TEMPLATES), -1).mean(1))


def scan(logits):
    p = np.exp(logits - logits.max(1, keepdims=True))
    return (p / p.sum(1, keepdims=True)).mean(0)
