import zlib

import numpy as np

from bayespath import belief as B
from bayespath.encoder import scan
from bayespath.prompts import shuffle_choices


class BayesPath:
    def __init__(self, question, slide, candidate_emb, logit_scale, stats, rounds, tau, mass, seed):
        self.question, self.slide, self.stats = question, slide, stats
        self.rounds, self.tau, self.mass = rounds, tau, mass
        self.rng = np.random.default_rng(seed + zlib.crc32(question.id.encode()))
        self.logits = logit_scale * (np.concatenate([slide.field_emb, slide.sub_emb]) @ candidate_emb.T)
        self.visited, self.ratios, self.trail = set(), [], []
        self.scan, self.log_scan = None, np.zeros(len(question.choices))
        if question.is_classification:
            self.scan = scan(self.logits[:slide.num_fields])
            ratio = B.likelihood_ratio(self.scan, self.stats.get("encoder_bias"))
            self.log_scan = np.log(np.maximum(ratio, 1e-12))
        self.belief = B.normalize(self.log_scan)
        self.done = self.belief.max() >= tau

    def look(self):
        if not self.trail:
            return {"view": "thumbnail", "tests": None}
        view, target = self.explore()
        if view is None:
            self.done = True
            return None
        self.visited.add(view)
        return {"view": view, "tests": None if target is None else self.question.choices[target]}

    def explore(self):
        F, parent = self.slide.num_fields, self.slide.parent
        unread = [f for f in range(F) if f not in self.visited]
        zoom = {}
        for j, f in enumerate(parent):
            if f in self.visited and F + j not in self.visited:
                zoom.setdefault(int(f), []).append(F + j)
        if not unread and not zoom:
            return None, None

        k = int(self.rng.choice(len(self.belief), p=self.belief))
        entropy = -(self.belief * np.log(np.maximum(self.belief, 1e-12))).sum() / np.log(len(self.belief))
        if self.rng.random() < entropy:                                          # survey
            return int(self.rng.choice(unread or [v for vs in zoom.values() for v in vs])), None
        fields = np.array(unread + sorted(zoom))                                 # test candidate k
        best = int(fields[np.argmax(self.contrast(fields, k))])
        if best in self.visited:
            best = zoom[best][int(np.argmax(self.contrast(zoom[best], k)))]
        return best, k

    def contrast(self, views, k):
        order = np.argsort(-self.belief, kind="stable")
        n = max(2, int(np.searchsorted(np.cumsum(self.belief[order]), self.mass)) + 1)
        rivals = np.union1d(order[:n], [k])
        z = self.logits[np.ix_(views, rivals)]
        p = np.exp(z - z.max(1, keepdims=True))
        return p[:, np.searchsorted(rivals, k)] / p.sum(1)

    def observe(self, look):
        if look["view"] == "thumbnail":
            image, coords, magnification = self.slide.thumbnail(), None, None
        else:
            image, coords, magnification = self.slide.view(look["view"])
        choices = self.question.choices
        if not self.question.is_classification:
            choices = shuffle_choices(choices, f"{self.question.text}|{self.question.slide}|{len(self.trail)}")
        look.update(coords=coords, magnification=magnification)
        return image, self.question.text, choices, coords, magnification

    def weigh(self, look, observation, p_yes):
        self.ratios.append(B.likelihood_ratio(B.verdict(p_yes), self.stats.get("verifier_bias")))
        if "confusion" in self.stats:
            votes = np.argmax(self.ratios, axis=1)
            evidence = B.confusion_aware_evidence(votes, self.stats["confusion"], self.rounds + 1)
        else:
            evidence = B.bounded_evidence(self.ratios, self.rounds + 1)
        self.belief = B.normalize(self.log_scan + evidence)
        self.trail.append({**look, "observation": observation, "p_yes": np.asarray(p_yes).tolist(),
                           "belief": self.belief.tolist()})
        self.done = self.belief.max() >= self.tau or len(self.trail) > self.rounds

    def result(self):
        q = self.question
        return {"slide": q.slide, "question": q.text, "choices": q.choices, "answer": q.answer,
                "prediction": q.choices[int(np.argmax(self.belief))], "belief": self.belief.tolist(),
                "scan": None if self.scan is None else self.scan.tolist(), "trail": self.trail}
