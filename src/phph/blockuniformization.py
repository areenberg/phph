import math
import numpy as np
import scipy.sparse as sp
from phph import _sparse


class _blockuniformization:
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
        self, bmat: sp.csr_array, lmat: sp.csr_array, eps: float = 1e-9
    ) -> None:
        """
        Initializes the block uniformization object.

        Args:
            bmat (sp.csr_array): The transition rates from a block to the block
                below (matrix, dense or sparse).
            lmat (sp.csr_array): The transition rates within a block (matrix, dense
                or sparse).
            eps (float, default=1e-9): The truncation tolerance.
        """
        self.eps = eps
        self.bmat = _sparse.csr(bmat)
        self.lmat = _sparse.csr(lmat)

        # set the uniformization rate
        self.unirate = self.__uniformrate()

        # create the stochastic blocks, and their transposes for the steps
        self.__pbmat, self.__plmat = self.__stochmat()
        self.__pbmatt = _sparse.forproducts(self.__pbmat.T)
        self.__plmatt = _sparse.forproducts(self.__plmat.T)

    def run(self, initdist: np.array, t: float) -> float:
        """
        Returns the probability that the chain has not been absorbed after t units of
        time. Splits the time into shorter steps when exp(-rate*t) would underflow.

        Args:
            initdist (np.array): The initial distribution over the blocks (row
                vector).
            t (float): The time.

        Returns:
            float: The probability of not being absorbed by time t.
        """

        # evaluate risk that self.unirate*t will cause underflow
        tUnderflow = 70.0 / self.unirate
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
            return self.__evalinparts(self.__blockcolumns(initdist), steps, tvec)
        else:
            return self.__evaldirect(self.__blockcolumns(initdist), t)

    def __uniformrate(self) -> float:
        """
        Returns the uniformization rate, i.e. the largest absolute diagonal element
        of the local matrix.

        Returns:
            float: The uniformization rate.
        """
        return np.max(np.abs(self.lmat.diagonal()))

    def __stochmat(self) -> tuple:
        """
        Returns the stochastic blocks of the uniformized chain.

        Returns:
            tuple: The backward block (sp.csr_array) and the local block
                (sp.csr_array).
        """
        return _sparse.csr(self.bmat * (1.0 / self.unirate)), _sparse.csr(
            self.lmat * (1.0 / self.unirate) + _sparse.identity(self.lmat.shape[0])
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
        out = self.__plmatt @ y
        out[:, :-1] += self.__pbmatt @ np.ascontiguousarray(y[:, 1:])
        out *= scale
        return out

    def __blockcolumns(self, initdist: np.array) -> np.array:
        """
        Returns a distribution over the blocks as a matrix with one column per
        block.

        Args:
            initdist (np.array): The distribution over the blocks (row vector).

        Returns:
            np.array: The distribution, one column per block (matrix).
        """
        l = self.bmat.shape[0]
        return np.ascontiguousarray(np.reshape(initdist, (-1, l)).T)

    def __numbiter(self, t: float) -> int:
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
        unit = self.unirate * t
        tol = (1 - self.eps) * math.exp(unit)
        while sigma < tol:
            si = si * ((unit) / (K + 1))
            if sigma + si == sigma:
                break
            sigma = sigma + si
            K += 1
        return K

    def __evalinparts(self, initdist: np.array, steps: int, tvec: np.array) -> float:
        """
        Returns the probability that the chain has not been absorbed, evaluating the
        uniformization series over several shorter time steps to avoid underflow.

        Args:
            initdist (np.array): The initial distribution over the blocks, one
                column per block (matrix).
            steps (int): The number of time steps.
            tvec (np.array): The length of each time step (vector).

        Returns:
            float: The probability of not being absorbed by the end of the steps.
        """

        # initialize
        newDist = np.copy(initdist)
        y = np.copy(initdist)

        for stp in range(steps):
            # get number of iterations
            unit = self.unirate * tvec[stp]
            K = self.__numbiter(tvec[stp])

            # iterate
            for k in range(1, K + 1):
                y = self.__step(y, unit / k)
                newDist = newDist + y
            # finalize
            newDist *= math.exp(-unit)

            if stp < (steps - 1):
                y = np.copy(newDist)

        return np.sum(newDist)

    def __evaldirect(self, initdist: np.array, t: float) -> float:
        """
        Returns the probability that the chain has not been absorbed after t units of
        time, evaluating the uniformization series in one step.

        Args:
            initdist (np.array): The initial distribution over the blocks, one
                column per block (matrix).
            t (float): The time.

        Returns:
            float: The probability of not being absorbed by time t.
        """

        # initialize
        cmp = np.sum(initdist)  # cumulated probability
        y = initdist

        # get number of iterations
        unit = self.unirate * t
        K = self.__numbiter(t)
        # iterate
        for k in range(1, K + 1):
            y = self.__step(y, unit / k)
            cmp += np.sum(y)

        # finalize
        cmp *= math.exp(-unit)
        return cmp
