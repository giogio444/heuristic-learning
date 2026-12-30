"""A sparse observation index. Only small pose windows need dense arrays."""
import numpy as np
from scipy.sparse import csr_matrix


class Tracks:
    def __init__(self, index, values):
        self.index = index
        self.shape = index.shape
        self.xy = values

    @classmethod
    def from_edges(cls, times, ids, xy, shape):
        order = np.lexsort((ids, times))
        index = csr_matrix((np.arange(1, len(order)+1),
                            (times[order], ids[order])), shape=shape)
        return cls(index, np.vstack(([np.nan, np.nan], xy[order])))

    def __len__(self):
        return self.shape[0]

    def subset(self, rows=slice(None), cols=slice(None)):
        return Tracks(self.index[rows, cols].tocsr(), self.xy)

    def __getitem__(self, rows):
        # Used by the pair and window solvers, never for all frames.
        return self.xy[self.index[rows].toarray()]

    def edges(self):
        matrix = self.index
        t = np.repeat(np.arange(len(self)), np.diff(matrix.indptr))
        return t, matrix.indices.astype(int), self.xy[matrix.data]

    def observations(self, cols):
        return self.subset(cols=cols).edges()

    def corrected(self, xy):
        values=self.xy.copy()
        values[self.index.data]=xy
        return Tracks(self.index, values)
