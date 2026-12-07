# -*- coding: UTF-8 -*-
# @Author  : ML Theory Course Group (SANSA replication)
# Reference:
#   "Embarrassingly Shallow Autoencoders for Sparse Data"
#   Steck et al., WWW'2019 (EASE^R)
# CMD example:
#   python main.py --model_name EASE --train 0 --reg_lambda 20.0 \
#       --dataset 'Grocery_and_Gourmet_Food' --path ../data/
"""
EASE^R closed-form shallow autoencoder, implemented inside ReChorus.

A = X^T X + lambda * I ; P = A^{-1} ; B = column-scaled P (diagonal = 0).
Prediction: r^T = u^T B. Run with --train 0 (no iterative training).
"""
import logging
import numpy as np
import torch
from scipy.sparse import csr_matrix

from models.BaseModel import GeneralModel


class EASE(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['reg_lambda']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--reg_lambda', type=float, default=20.0,
                            help='L2 regularization strength (lambda) of EASE^R.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.l2 = args.reg_lambda
        self._build_model(corpus)

    def _build_model(self, corpus):
        # Build the binary user-item training matrix X (users x items)
        df = corpus.data_df['train']
        rows = df['user_id'].values.astype(np.int64)
        cols = df['item_id'].values.astype(np.int64)
        vals = np.ones(len(df), dtype=np.float64)
        X = csr_matrix((vals, (rows, cols)),
                       shape=(corpus.n_users, corpus.n_items))

        # A = X^T X + lambda I (dense, small benchmark datasets)
        A = (X.T @ X).toarray().astype(np.float64)
        A[np.diag_indices_from(A)] += self.l2

        # P = A^{-1}
        P = np.linalg.inv(A)

        # EASE^R column scaling: B[:, j] = P[:, j] / (-P[j, j]), diagonal = 0
        diag = np.diag(P).copy()
        B = P / (-diag)[None, :]
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)

        # Precompute user scores S = X @ B for fast candidate scoring
        S = (X @ csr_matrix(self.B)).toarray().astype(np.float32)
        self.score_matrix = S
        logging.info('EASE^R built: lambda={}, B nnz={}/{}'.format(
            self.l2, int((np.abs(self.B) > 0).sum()), self.B.size))

    def forward(self, feed_dict):
        self.check_list = []
        u_ids = feed_dict['user_id'].cpu().data.numpy()
        i_ids = feed_dict['item_id'].cpu().data.numpy()
        prediction = self.score_matrix[u_ids[:, None], i_ids]
        prediction = torch.from_numpy(prediction.astype(np.float32)).to(self.device)
        return {'prediction': prediction.view(feed_dict['batch_size'], -1)}
