import math
import numpy as np
import scipy.sparse as sp
from phph import _sparse


class BlockUniformization:
    """
    Evaluates, by uniformization, the probability that a level-decreasing
    Markov chain has not been absorbed after t units of time. The chain moves
    between blocks of states (levels) only through the backward matrix, and the
    block structure is exploited in the matrix-vector products. The blocks are
    stored as sparse matrices (CSR), and the distribution over the blocks is kept
    as a matrix with one column per block, so each step is a product of a
    transposed block with a dense, C-contiguous matrix.
    """

    def __init__(
        self, bMat: sp.csr_array, lMat: sp.csr_array, eps: float = 1e-9
    ) -> None:
        """
        Initializes the block uniformization object.

        Args:
            bMat (sp.csr_array): The transition rates from a block to the block
                below (matrix, dense or sparse).
            lMat (sp.csr_array): The transition rates within a block (matrix, dense
                or sparse).
            eps (float, default=1e-9): The truncation tolerance.
        """
        self.eps = eps
        self.bMat = _sparse.csr(bMat)
        self.lMat = _sparse.csr(lMat)

        # set the uniformization rate
        self.uniRate = self.__uniformRate()

        # create the stochastic blocks, and their transposes for the steps
        self.p_bmat, self.p_lmat = self.__stochMat()
        self.p_bmatT = _sparse.forProducts(self.p_bmat.T)
        self.p_lmatT = _sparse.forProducts(self.p_lmat.T)

    def __uniformRate(self) -> float:
        """
        Returns the uniformization rate, i.e. the largest absolute diagonal element
        of the local matrix.

        Returns:
            float: The uniformization rate.
        """
        return np.max(np.abs(self.lMat.diagonal()))

    def __stochMat(self) -> tuple:
        """
        Returns the stochastic blocks of the uniformized chain.

        Returns:
            tuple: The backward block (sp.csr_array) and the local block
                (sp.csr_array).
        """
        return _sparse.csr(self.bMat * (1.0 / self.uniRate)), _sparse.csr(
            self.lMat * (1.0 / self.uniRate) + _sparse.identity(self.lMat.shape[0])
        )

    def __step(self, y: np.array, scale: float) -> np.array:
        """
        Returns one step of the uniformized chain, scaled: each block b of y moves
        to scale (y_b P_L + y_{b+1} P_B), where P_L and P_B are the local and
        backward stochastic blocks, and the last block has no block above it.

        Args:
            y (np.array): The distribution over the blocks, one column per block
                (matrix).
            scale (float): The scale.

        Returns:
            np.array: The distribution after the step, one column per block
                (matrix).
        """
        out = self.p_lmatT @ y
        out[:, :-1] += self.p_bmatT @ np.ascontiguousarray(y[:, 1:])
        out *= scale
        return out

    def __blockColumns(self, initDist: np.array) -> np.array:
        """
        Returns a distribution over the blocks as a matrix with one column per
        block.

        Args:
            initDist (np.array): The distribution over the blocks (row vector).

        Returns:
            np.array: The distribution, one column per block (matrix).
        """
        l = self.bMat.shape[0]
        return np.ascontiguousarray(np.reshape(initDist, (-1, l)).T)

    def __numbIter(self, t: float) -> int:
        """
        Returns the number of terms needed in the uniformization series to reach
        the truncation tolerance, or, if the tolerance is below the rounding error,
        until the remaining terms no longer change the sum.

        Args:
            t (float): The time.

        Returns:
            int: The number of terms.
        """

        sigma = 1
        si = 1
        K = 0
        unit = self.uniRate * t
        tol = (1 - self.eps) * math.exp(unit)
        while sigma < tol:
            si = si * ((unit) / (K + 1))
            if sigma + si == sigma:
                break
            sigma = sigma + si
            K += 1
        return K

    def run(self, initDist: np.array, t: float) -> float:
        """
        Returns the probability that the chain has not been absorbed after t units of
        time. Splits the time into shorter steps when exp(-rate*t) would underflow.

        Args:
            initDist (np.array): The initial distribution over the blocks (row
                vector).
            t (float): The time.

        Returns:
            float: The probability of not being absorbed by time t.
        """

        # evaluate risk that self.uniRate*t will cause underflow
        tUnderflow = 70.0 / self.uniRate
        steps = 1
        tvec = np.array([t])
        if t > tUnderflow:
            steps = math.ceil(t / tUnderflow)
            tvec = np.zeros(steps)
            if steps > 1:
                for i in range(steps - 1):
                    tvec[i] = tUnderflow
            tvec[steps - 1] = t - tUnderflow * (steps - 1)

        if steps > 1:
            return self.__evalInParts(self.__blockColumns(initDist), steps, tvec)
        else:
            return self.__evalDirect(self.__blockColumns(initDist), t)

    def __evalInParts(self, initDist: np.array, steps: int, tvec: np.array) -> float:
        """
        Returns the probability that the chain has not been absorbed, evaluating the
        uniformization series over several shorter time steps to avoid underflow.

        Args:
            initDist (np.array): The initial distribution over the blocks, one
                column per block (matrix).
            steps (int): The number of time steps.
            tvec (np.array): The length of each time step (vector).

        Returns:
            float: The probability of not being absorbed by the end of the steps.
        """

        # initialize
        newDist = np.copy(initDist)
        y = np.copy(initDist)

        for stp in range(steps):
            # get number of iterations
            unit = self.uniRate * tvec[stp]
            K = self.__numbIter(tvec[stp])

            # iterate
            for k in range(1, K + 1):
                y = self.__step(y, unit / k)
                newDist = newDist + y
            # finalize
            newDist *= math.exp(-unit)

            if stp < (steps - 1):
                y = np.copy(newDist)

        return np.sum(newDist)

    def __evalDirect(self, initDist: np.array, t: float) -> float:
        """
        Returns the probability that the chain has not been absorbed after t units of
        time, evaluating the uniformization series in one step.

        Args:
            initDist (np.array): The initial distribution over the blocks, one
                column per block (matrix).
            t (float): The time.

        Returns:
            float: The probability of not being absorbed by time t.
        """

        # initialize
        cmp = np.sum(initDist)  # cumulated probability
        y = initDist

        # get number of iterations
        unit = self.uniRate * t
        K = self.__numbIter(t)
        # iterate
        for k in range(1, K + 1):
            y = self.__step(y, unit / k)
            cmp += np.sum(y)

        # finalize
        cmp *= math.exp(-unit)
        return cmp
