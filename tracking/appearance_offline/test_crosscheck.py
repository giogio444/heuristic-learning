"""Regression tests for compressed vote tables and bounded sparse products."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from crosscheck import _mutual_votes, _common_neighbors


class CrosscheckVotes(unittest.TestCase):
    def test_singletons_holes_and_mutual_order(self):
        # Three eligible windows, a singleton, and empty windows between.
        group = np.array([0, 0, 2, 2, 3, 4, 4])
        pooled = np.eye(2)[[0, 1, 0, 1, 0, 0, 1]]
        i, j, w = _mutual_votes(group, pooled)
        np.testing.assert_array_equal(i, [0, 1, 0, 1, 2, 3])
        np.testing.assert_array_equal(j, [2, 3, 5, 6, 5, 6])
        np.testing.assert_array_equal(w, np.ones(6))
        self.assertIsNone(_mutual_votes(group, np.ones_like(pooled)))
        self.assertIsNone(_mutual_votes(np.arange(9), np.eye(9)))

    def test_sparse_star_fill_in(self):
        # A star's square contains a dense leaf-to-leaf block. Only one
        # additional leaf edge closes a triangle. This triggers bounded work.
        n = 1200
        i = np.r_[np.zeros(n-1, int), 1]
        j = np.r_[np.arange(1, n), 2]
        links = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        links = links + links.T
        expected = np.zeros(len(i))
        expected[[0, 1, -1]] = 1.
        order = np.random.default_rng(88).permutation(len(i))
        np.testing.assert_array_equal(
            _common_neighbors(links, i[order], j[order]), expected[order]
        )


if __name__ == "__main__":
    unittest.main()
