import math
import numpy as np


class BlockUniformization:
    """
    Evaluates, by uniformization, the probability that a level-decreasing
    Markov chain has not been absorbed after t units of time. The chain moves
    between blocks of states (levels) only through the backward matrix, and the
    block structure is exploited in the matrix-vector products.
    """

    def __init__(self, bMat: np.array, lMat: np.array, eps: float = 1e-9) -> None:
        """
        Initializes the block uniformization object.

        Args:
            bMat (np.array): The transition rates from a block to the block below
                (matrix).
            lMat (np.array): The transition rates within a block (matrix).
            eps (float, default=1e-9): The truncation tolerance.
        """
        self.eps = eps
        self.bMat = bMat
        self.lMat = lMat

        # set the uniformization rate
        self.uniRate = self.__uniformRate()

        # create the stochastic blocks
        self.p_bmat, self.p_lmat = self.__stochMat()

    def __uniformRate(self) -> float:
        """
        Returns the uniformization rate, i.e. the largest absolute diagonal element
        of the local matrix.

        Returns:
            float: The uniformization rate.
        """
        return np.max(np.abs(np.diag(self.lMat)))

    def __stochMat(self) -> tuple:
        """
        Returns the stochastic blocks of the uniformized chain.

        Returns:
            tuple: The backward block (np.array) and the local block (np.array).
        """
        return self.bMat * (1.0 / self.uniRate), np.add(
            self.lMat * (1.0 / self.uniRate), np.identity(self.lMat.shape[0])
        )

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
                vector). May be modified in place.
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
            return self.__evalInParts(initDist, steps, tvec)
        else:
            return self.__evalDirect(initDist, t)

    def __evalInParts(self, initDist: np.array, steps: int, tvec: np.array) -> float:
        """
        Returns the probability that the chain has not been absorbed, evaluating the
        uniformization series over several shorter time steps to avoid underflow.

        Args:
            initDist (np.array): The initial distribution over the blocks (row
                vector).
            steps (int): The number of time steps.
            tvec (np.array): The length of each time step (vector).

        Returns:
            float: The probability of not being absorbed by the end of the steps.
        """

        # initialize
        newDist = np.copy(initDist)
        y = np.copy(initDist)
        l = self.bMat.shape[0]
        nb = int(initDist.shape[1] / l)

        for stp in range(steps):
            # get number of iterations
            unit = self.uniRate * tvec[stp]
            K = self.__numbIter(tvec[stp])

            # iterate
            for k in range(1, K + 1):

                s_p_mat = np.block(
                    [[self.p_lmat * (unit / k)], [self.p_bmat * (unit / k)]]
                )

                for b in range(nb):
                    if b == (nb - 1):
                        y[0, -l:] = np.matmul(y[0, -l:], s_p_mat[:l, :])
                    else:
                        y[0, (l * b) : (l * (b + 1))] = np.matmul(
                            y[0, (l * b) : (l * (b + 2))], s_p_mat
                        )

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
            initDist (np.array): The initial distribution over the blocks (row
                vector). Modified in place.
            t (float): The time.

        Returns:
            float: The probability of not being absorbed by time t.
        """

        # initialize
        cmp = np.sum(initDist)  # cumulated probability
        l = self.bMat.shape[0]
        nb = int(initDist.shape[1] / l)

        # get number of iterations
        unit = self.uniRate * t
        K = self.__numbIter(t)
        # iterate
        for k in range(1, K + 1):

            s_p_mat = np.block([[self.p_lmat * (unit / k)], [self.p_bmat * (unit / k)]])

            for b in range(nb):
                if b == (nb - 1):
                    initDist[0, -l:] = np.matmul(initDist[0, -l:], s_p_mat[:l, :])
                else:
                    initDist[0, (l * b) : (l * (b + 1))] = np.matmul(
                        initDist[0, (l * b) : (l * (b + 2))], s_p_mat
                    )
            cmp += np.sum(initDist)

        # finalize
        cmp *= math.exp(-unit)
        return cmp
