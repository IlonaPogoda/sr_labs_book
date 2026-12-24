# The script is borrowed from the following repository: https://github.com/clovaai/voxceleb_trainer
# The script creates different loss functions


# Import of modules
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, pdb, numpy, math


def accuracy(output, target, topk=(1, )):
    # Computes the precision@k for the specified values of k
    
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0/batch_size))
    
    return res

class SoftmaxLoss(nn.Module):
    # Softmax loss

    def __init__(self, nOut, nClasses, **kwargs):
        super(SoftmaxLoss, self).__init__()

        self.test_normalize = True
        
        self.criterion  = torch.nn.CrossEntropyLoss()
        self.fc         = nn.Linear(nOut, nClasses)

        print('Initialised softmax loss.')

    def forward(self, x, label=None):

        x     = self.fc(x)
        nloss = self.criterion(x, label)
        prec1 = accuracy(x.detach(), label.detach(), topk=(1, ))[0]

        return nloss, prec1

class AMSoftmaxLoss(nn.Module):
    # Additive margin softmax loss

    def __init__(self, nOut, nClasses, margin=0.3, scale=15, **kwargs):
        super(AMSoftmaxLoss, self).__init__()

        self.test_normalize = True
        
        self.m = margin
        self.s = scale
        self.in_feats = nOut
        self.W = torch.nn.Parameter(torch.randn(nOut, nClasses), requires_grad=True)
        self.ce = nn.CrossEntropyLoss()
        
        nn.init.xavier_normal_(self.W, gain=1)

        print('Initialised AM softmax m=%.3f s=%.3f.'%(self.m,self.s))

    def forward(self, x, label=None):

        assert x.size()[0] == label.size()[0]
        assert x.size()[1] == self.in_feats

        x_norm = torch.norm(x, p=2, dim=1, keepdim=True).clamp(min=1e-12)
        x_norm = torch.div(x, x_norm)
        w_norm = torch.norm(self.W, p=2, dim=0, keepdim=True).clamp(min=1e-12)
        w_norm = torch.div(self.W, w_norm)
        costh = torch.mm(x_norm, w_norm)
        label_view = label.view(-1, 1)
        
        if label_view.is_cuda: label_view = label_view.cpu()
        
        delt_costh = torch.zeros(costh.size()).scatter_(1, label_view, self.m)
        
        if x.is_cuda: delt_costh = delt_costh.cuda()
        
        costh_m = costh - delt_costh
        costh_m_s = self.s*costh_m
        loss    = self.ce(costh_m_s, label)
        prec1   = accuracy(costh.detach(), label.detach(), topk=(1, ))[0]
        
        return loss, prec1

class AAMSoftmaxLoss(nn.Module):
    # Additive angular margin softmax loss

    def __init__(self, nOut, nClasses, margin=0.3, scale=15, easy_margin=False, **kwargs):
        super(AAMSoftmaxLoss, self).__init__()

        self.test_normalize = True
        
        self.m = margin
        self.s = scale
        self.in_feats = nOut
        self.weight = torch.nn.Parameter(torch.FloatTensor(nClasses, nOut), requires_grad=True)
        self.ce = nn.CrossEntropyLoss()
        
        nn.init.xavier_normal_(self.weight, gain=1)

        self.easy_margin = easy_margin
        self.cos_m = math.cos(self.m)
        self.sin_m = math.sin(self.m)

        # Make the function cos(theta+m) monotonic decreasing while theta in [0°, 180°]
        self.th = math.cos(math.pi - self.m)
        self.mm = math.sin(math.pi - self.m)*self.m

        print('Initialised AAM softmax margin %.3f scale %.3f.'%(self.m,self.s))

    def forward(self, x, label=None):

        assert x.size()[0] == label.size()[0]
        assert x.size()[1] == self.in_feats
        
        # cos(theta)
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        
        # cos(theta + m)
        sine = torch.sqrt((1.0 - torch.mul(cosine, cosine)).clamp(0, 1))
        phi = cosine*self.cos_m - sine*self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        
        else:
            phi = torch.where((cosine - self.th) > 0, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1), 1)
        output = (one_hot*phi) + ((1.0 - one_hot)*cosine)
        output = output*self.s

        loss   = self.ce(output, label)
        prec1  = accuracy(cosine.detach(), label.detach(), topk=(1, ))[0]
        
        return loss, prec1

class QMarginLoss(nn.Module):
    """Weighted alpha-divergence Fenchel-Young loss (Q-Margin).

    Mosner et al., Odyssey 2026, equations (2)-(4).
    Independent implementation; no extra dependencies.
    """
    def __init__(self, nOut, nClasses, margin=0.1, scale=20., alpha=1.25,
                 n_iter=32, **kwargs):
        super(QMarginLoss, self).__init__()
        if not 1 <= alpha <= 2 or margin < 0 or scale <= 0 or n_iter < 1:
            raise ValueError('Invalid Q-Margin parameters')
        self.test_normalize = True
        self.m, self.s, self.alpha = float(margin), float(scale), float(alpha)
        self.in_feats, self.n_iter = nOut, int(n_iter)
        self.weight = nn.Parameter(torch.empty(nClasses, nOut))
        nn.init.xavier_normal_(self.weight, gain=1)
        print('Initialised Q-Margin alpha %.3f margin %.3f scale %.3f' %
              (self.alpha, self.m, self.s))

    @torch.no_grad()
    def probabilities(self, logits, label):
        # q_y = exp(-s*m), q_j = 1 otherwise.
        q = torch.ones_like(logits)
        q.scatter_(1, label.view(-1, 1), math.exp(-self.s*self.m))
        if self.alpha == 1.0:
            return torch.softmax(logits + q.log(), dim=1), q
        a = self.alpha - 1.0
        z = a * (logits - logits.max(dim=1, keepdim=True)[0])
        # p = q * [z - tau]_+ ** (1/a), sum(p) = 1.
        # Bounds valid even when the largest logit is the target class.
        lo = -q.min(dim=1, keepdim=True)[0].pow(-a)
        hi = torch.zeros_like(lo)
        for _ in range(self.n_iter):
            mid = (lo + hi) * 0.5
            prob = q * (z-mid).clamp_min(0).pow(1.0/a)
            mask = prob.sum(dim=1, keepdim=True) > 1
            lo = torch.where(mask, mid, lo)
            hi = torch.where(mask, hi, mid)
        prob = q * (z-(lo+hi)*0.5).clamp_min(0).pow(1.0/a)
        prob = prob / prob.sum(dim=1, keepdim=True)
        return prob, q

    def forward(self, x, label=None):
        assert x.size(0) == label.size(0) and x.size(1) == self.in_feats
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        logits = cosine * self.s
        if self.alpha == 1.0:
            penalty = torch.zeros_like(logits).scatter_(1, label.view(-1,1), self.s*self.m)
            loss = F.cross_entropy(logits-penalty, label)
        else:
            prob, q = self.probabilities(logits.detach(), label)
            a = self.alpha - 1.0
            # D_alpha(y,q)-D_alpha(p,q): affine terms cancel on simplex.
            # Detaching the maximizer gives the FY gradient p-y (Danskin).
            diff = torch.sum(prob * (logits-logits.gather(1,label.view(-1,1))), dim=1)
            entropy_diff = (q.gather(1,label.view(-1,1)).squeeze(1).pow(-a)
                            - (prob.pow(self.alpha)*q.pow(-a)).sum(dim=1)) / (self.alpha*a)
            loss = (diff + entropy_diff).mean()
        prec1 = accuracy(cosine.detach(), label.detach(), topk=(1,))[0]
        return loss, prec1
