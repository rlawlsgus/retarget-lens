r"""단계 점수(방출) 모델: 다항 로지스틱 회귀 + 사전확률 나누기 (하이브리드 HSMM).

- 학습: 조정용 분할의 프레임 특징(features.frame_features)과 정답 단계. 클래스 균형 가중, L2 규제, L-BFGS
- 점수: log p(단계 | 프레임) − log p(단계). 판별 모델의 사후확률을 사전확률로 나눠 생성 모델의 방출처럼 쓰는 방식
  (Bourlard & Morgan 1994 하이브리드 HMM, 동작 분할에서는 Richard et al. 2018 NeuralNetwork-Viterbi와 같은 꼴)
- 구간 길이·순서는 phases.decode의 문법·최소 길이가 맡는다
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class Emission:
    def __init__(self, classes, W, b, mu, sd, log_prior):
        self.classes = list(classes)
        self.W, self.b, self.mu, self.sd, self.log_prior = W, b, mu, sd, log_prior

    @classmethod
    def fit(cls, X, y, classes, l2=1.0, max_iter=400):
        from scipy.optimize import minimize   # 학습 때만 (라벨 붙이기에는 필요 없음)

        classes = list(classes)
        yi = np.array([classes.index(v) for v in y])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        N, F = Z.shape
        K = len(classes)
        cnt = np.bincount(yi, minlength=K).astype(float)
        sw = (N / (K * np.maximum(cnt, 1)))[yi]          # 클래스 균형 가중
        Y = np.eye(K)[yi]

        def f(theta):
            W = theta[:F * K].reshape(F, K)
            b = theta[F * K:]
            A = Z @ W + b
            lse = logsumexp(A, axis=1)
            nll = (sw * (lse - (A * Y).sum(1))).sum() / sw.sum()
            Pm = np.exp(A - lse[:, None])
            G = (Pm - Y) * sw[:, None] / sw.sum()
            gW = Z.T @ G + l2 * W / N
            return nll + 0.5 * l2 * (W ** 2).sum() / N, np.concatenate([gW.ravel(), G.sum(0)])

        r = minimize(f, np.zeros(F * K + K), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
        W, b = r.x[:F * K].reshape(F, K), r.x[F * K:]
        prior = np.log(np.full(K, 1.0 / K))    # 균형 가중으로 학습 → 사전확률은 균등
        return cls(classes, W, b, mu, sd, prior)

    def log_post(self, X):
        A = ((X - self.mu) / self.sd) @ self.W + self.b
        return A - logsumexp(A, axis=1, keepdims=True)

    def scores(self, X, scale=1.0):
        """{단계: (T,) 점수} = scale · (log p(c|x) − log p(c))."""
        lp = self.log_post(X) - self.log_prior
        return {c: scale * lp[:, i] for i, c in enumerate(self.classes)}

    def save(self, path, **meta):
        np.savez(path, classes=np.array(self.classes), W=self.W, b=self.b, mu=self.mu, sd=self.sd,
                 log_prior=self.log_prior, **{k: np.array(v) for k, v in meta.items()})

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        return cls([str(c) for c in d["classes"]], d["W"], d["b"], d["mu"], d["sd"], d["log_prior"])
