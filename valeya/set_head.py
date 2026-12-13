"""Pool the occurrences of each option and score all subsets jointly."""

import torch
from torch import nn
from torch.nn import functional as F


def layer(a, b, p):
    return nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.GELU(), nn.Dropout(p))


class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.LayerNorm(128), nn.Dropout(0.12), nn.Linear(128, 64), nn.GELU()
        )
        self.read = layer(64 * 7, 176, 0.16)
        self.direct = nn.Linear(176, 3)
        self.detail = nn.Sequential(layer(176 * 3, 128, 0.16), nn.Linear(128, 3))
        self.support = nn.Sequential(layer(176 * 2 + 7, 96, 0.12), nn.Linear(96, 10))
        codes = torch.arange(256)
        subset = (codes[:, None] >> torch.arange(8)) & 1
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("bits", subset.float(), persistent=False)
        self.register_buffer("count", subset.sum(1), persistent=False)

    def forward(self, feats, slots):
        local = self.read(self.local(feats).flatten(1))
        x = torch.cat((torch.zeros_like(local[:1]), local), 0)[slots]
        valid = slots != 0
        width = valid.sum(1, keepdim=True)
        mask = valid[:, :, None]
        avg = x.sum(1) / width
        peak = x.masked_fill(~mask, -1e4).amax(1)
        direct = self.direct(x)
        state = direct + self.detail(
            torch.cat([x, x - avg[:, None], peak[:, None] - x], 2)
        )
        prob = state.softmax(-1) * mask
        features = torch.cat([avg, peak, prob.sum(1), prob.amax(1), width / 5.0], 1)
        prior = self.support(features)
        p = state[:, :, 1] - state[:, :, 0]
        logits = p @ self.bits.T + prior[:, :9][:, self.count]
        logits = logits.masked_fill(self.codes[None, :] >= (1 << width), -1e4)
        # A candidate's unresolved state matters only if it can affect the decision.
        uncertain = (state[:, :, 2] - state[:, :, :2].logsumexp(2)).masked_fill(
            ~valid, -1e4
        )
        pending = prior[:, 9:] + uncertain.amax(1, keepdim=True)
        joint = torch.cat(
            [logits.log_softmax(1) + F.logsigmoid(-pending), F.logsigmoid(pending)], 1
        )
        return joint, state, direct


def gather(x, indices):
    b = x.size(0)
    ix = indices.reshape(b, -1, 1).expand(-1, -1, x.size(-1))
    return x.gather(1, ix).reshape(*indices.shape, x.shape[-1])


class Membership(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU())
        self.qa = nn.Linear(dim, 2)
        self.occurrence = nn.Sequential(
            nn.Linear(128 * 2 + 4, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1)
        )
        self.salience = nn.Linear(128, 1)
        self.judge = Judge()
        self.qaevidence = nn.Linear(6, 128)

    def forward(self, x, indices, valid, context):
        b, w, m = indices.shape[:3]
        start, end = indices.unbind(-1)
        present = start > 0
        known = present.any(2)
        values = self.local(x)
        lo, hi = gather(values, start), gather(values, end)
        raw = self.qa(x)
        score = gather(raw, start)[..., 0] + gather(raw, end)[..., 1]
        best = raw.masked_fill(~context[:, :, None], -1e4).amax(1).sum(-1)
        gap = (score - best[:, None, None]).clamp(-16, 0) / 4
        matched = score.masked_fill(~present, -1e4)
        relative = (score - matched.flatten(1).amax(1)[:, None, None]).clamp(-16, 0) / 4
        info = torch.stack(
            (
                gap,
                relative,
                (score - raw[:, 0, :].sum(-1)[:, None, None]).clamp(-12, 12) / 4,
                present.float(),
            ),
            -1,
        )
        occ = self.occurrence(torch.cat([lo, hi, info], -1))
        # If an option is absent, its pooled mention fields are zero.
        sal = self.salience(occ).squeeze(-1) + 0.5 * gap
        weights = sal.masked_fill(~present, -1e4).softmax(2) * present

        def pool(v):
            return (v * weights[..., None]).sum(2)

        details = torch.cat(
            [
                pool(info),
                known.float()[..., None],
                (present.float().sum(2) / 4).clamp(0, 1)[..., None],
            ],
            -1,
        )
        peak = occ.masked_fill(~present[..., None], -1e4).amax(2) * known[..., None]
        centroid = context[:, :, None].float()
        global_ = (values * centroid).sum(1) / centroid.sum(1).clamp(min=1)
        features = torch.stack(
            [
                values[:, 0:1].expand(-1, w, -1),
                global_[:, None].expand(-1, w, -1),
                pool(lo),
                pool(hi),
                pool(occ),
                peak,
                self.qaevidence(details),
            ],
            2,
        )
        slot = (torch.arange(b * w, device=x.device) + 1).reshape(b, w) * valid
        return self.judge(features.flatten(0, 1), slot)
