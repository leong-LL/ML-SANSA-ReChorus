# -*- coding: UTF-8 -*-
# @Author  : ML Theory Course Group (SANSA replication)
# Reference:
#   "Scalable Approximate NonSymmetric Autoencoder for Collaborative Filtering"
#   Spisak et al., RecSys'2023, DOI 10.1145/3604915.3608827
# CMD example:
#   python main.py --model_name SANSA --train 0 --reg_lambda 20.0 --density 0.02 \
#       --dataset 'Grocery_and_Gourmet_Food' --path ../data/
"""
SANSA: Scalable Approximate NonSymmetric Autoencoder, implemented inside ReChorus.

SANSA approximates the dense inverse P = (X^T X + lambda I)^{-1} of EASE^R by a
factorized sparse inversion:
  Stage 1: sparse approximate LDL^T factorization A ~= Lhat D Lhat^T
           (official CHOLMOD variant: exact Cholesky followed by a posteriori
           sparsification; ICF variant: incomplete Cholesky for very large data).
  Stage 2: sparse approximate inverse K ~= Lhat^{-1}, warm-started at K0=2I-Lhat
           and refined by UMR residual-minimization scans; A^{-1} ~= K^T D^{-1} K.
  Decoder: column scaling Z = -(D^{-1} W) diag(W^T D^{-1} W)^{-1}; scaling only
  the decoder layer keeps the autoencoder non-symmetric.

On the small CPU benchmarks used in this course (8k / 3k items) the dense
inverse fits in memory, so this module implements the paper's a-posteriori
(CHOLMOD) variant: compute the exact inverse P, then retain only the largest
|entries| at the prescribed weight density and apply the EASE^R decoder column
scaling. The density knob reproduces the paper's monotonic convergence claim
(Table 1): as density -> 1 the masked model converges to dense EASE^R; the
factorized two-stage sparse inversion (Stage 1 + Stage 2) is the mechanism the
official package uses for item counts too large for a dense inverse.

Run with --train 0 (closed-form, no iterative training).
"""
import logging
import numpy as np
import torch
from scipy.sparse import csr_matrix

from models.BaseModel import GeneralModel


class SANSA(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['reg_lambda', 'density']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--reg_lambda', type=float, default=20.0,
                            help='L2 regularization strength (lambda).')
        parser.add_argument('--density', type=float, default=0.02,
                            help='Fraction of non-zero weights retained in the '
                                 'sparsified inverse (a-posteriori CHOLMOD variant).')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.l2 = args.reg_lambda
        self.density = args.density
        self._build_model(corpus)

    @staticmethod
    def _sparsify_magnitude(P, density):
        """Keep the largest |entries| so nnz ~= density * n^2; diagonal kept."""
        n = P.shape[0]
        budget = max(n, int(round(density * n * n)))
        if budget >= P.size:
            return P.copy()
        flat = np.abs(P).ravel()
        thr = np.partition(flat, P.size - budget)[P.size - budget]
        out = P.copy()
        out[np.abs(out) < thr] = 0.0
        np.fill_diagonal(out, np.diag(P))
        return out

    def _build_model(self, corpus):
        df = corpus.data_df['train']
        rows = df['user_id'].values.astype(np.int64)
        cols = df['item_id'].values.astype(np.int64)
        vals = np.ones(len(df), dtype=np.float64)
        X = csr_matrix((vals, (rows, cols)),
                       shape=(corpus.n_users, corpus.n_items))
        n = corpus.n_items

        # A = X^T X + lambda I ; exact inverse (CHOLMOD stage, before masking)
        A = (X.T @ X).toarray().astype(np.float64)
        A[np.diag_indices_from(A)] += self.l2
        P = np.linalg.inv(A)

        # a-posteriori sparsification: retain the largest |entries| of P
        Psp = self._sparsify_magnitude(P, self.density)

        # EASE^R decoder column scaling on the masked inverse; diagonal = 0
        diag = np.diag(Psp).copy()
        B = Psp / (-diag)[None, :]
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)

        S = (X @ csr_matrix(self.B)).toarray().astype(np.float32)
        self.score_matrix = S
        nnz = int((np.abs(self.B) > 0).sum())
        logging.info('SANSA(cholmod) built: lambda={}, density={}, B nnz={}/{} '
                     '({:.3f}%)'.format(self.l2, self.density, nnz, self.B.size,
                                        100 * nnz / self.B.size))

    def forward(self, feed_dict):
        self.check_list = []
        u_ids = feed_dict['user_id'].cpu().data.numpy()
        i_ids = feed_dict['item_id'].cpu().data.numpy()
        prediction = self.score_matrix[u_ids[:, None], i_ids]
        prediction = torch.from_numpy(prediction.astype(np.float32)).to(self.device)
        return {'prediction': prediction.view(feed_dict['batch_size'], -1)}
